# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch

from relax.backends.megatron import activation_offload as offload
from relax.utils.activation_transfer import TransferRequest, priority_transfers


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU for async pinned DMA")


@pytest.mark.parametrize("prefetch", [False, True])
def test_activation_offload_restores_saved_values_and_gradients_on_consumer_stream(monkeypatch, prefetch):
    # Use a small representative pressure budget; copies and allocator events are real.
    monkeypatch.setattr(offload, "_MIN_BYTES", 1 << 16)
    monkeypatch.setattr(offload, "_COPY_BYTES", 1 << 14)
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    layer = torch.nn.Module()
    x = torch.linspace(-1, 1, 65536, device=device, requires_grad=True)
    forward = offload._LayerSaves(rt, layer, 40)
    with torch.autograd.graph.saved_tensors_hooks(forward.pack, forward.unpack):
        hidden = (x * 3).reshape(256, 256).T
        other = (x * 2 + 1).reshape(256, 256).T
        out = hidden.square() + other.square()
    expected_bytes = hidden.nbytes + other.nbytes
    del hidden, other
    assert forward.spilled == 0
    with priority_transfers(device, "d2h"):
        forward.spill()
        # Both saves outlive their original Python views while the worker is
        # paused. Exercise reuse of same-sized blocks on the producer stream.
        torch.empty_like(x).fill_(123)
    assert forward.spilled == expected_bytes
    if prefetch:
        rt.limit = 1 << 50
        forward.prefetch(x.detach())
    consumer = torch.cuda.Stream(device=device)
    consumer.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(consumer):
        actual = torch.autograd.grad(out.sum(), x)[0]
    torch.cuda.current_stream(device).wait_stream(consumer)
    torch.testing.assert_close(actual, 26 * x + 4)


def test_offload_priority_allows_metadata_before_bulk_and_promotes_waiting_consumer():
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    urgent = torch.cuda.Stream(device=device)
    queue = offload.TransferQueue(stream, "d2h")
    src = torch.arange(65536, device=device)
    host = torch.empty_like(src, device="cpu", pin_memory=True)
    other = torch.empty_like(host, pin_memory=True)
    metadata = torch.empty(1, dtype=src.dtype, pin_memory=True)
    producer = torch.cuda.current_stream(device).record_event()
    # A recorded metadata event must precede any subsequently admitted bulk chunks.
    first = torch.cuda.Event(enable_timing=True)
    with priority_transfers(device, "d2h", lambda: first):
        bulk_request = TransferRequest(host, src, 4096, (producer,), "test/D2H/bulk")
        needed_request = TransferRequest(other, src, 4096, (producer,), "test/D2H/needed")
        with queue.batch() as batch:
            batch.extend((bulk_request, needed_request))
        bulk, needed = bulk_request.ticket, needed_request.ticket
        queue.promote(needed)
        with torch.cuda.stream(urgent):
            urgent.wait_event(producer)
            metadata.copy_(src[-1:], non_blocking=True)
            first.record(urgent)
        first.synchronize()
        assert not bulk.done() and not needed.done()
        order = []
        needed.add_done_callback(lambda _: order.append("needed"))
        bulk.add_done_callback(lambda _: order.append("bulk"))
    bulk.result(timeout=15).synchronize()
    needed.result(timeout=15).synchronize()
    assert order == ["needed", "bulk"]
    assert metadata.item() == 65535
    torch.testing.assert_close(other, torch.arange(65536))
    torch.testing.assert_close(host, other)


def test_native_priority_from_another_thread_only_pauses_matching_direction():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    device = torch.device("cuda", torch.cuda.current_device())
    uploads = offload.TransferQueue(torch.cuda.Stream(device=device), "h2d")
    downloads = offload.TransferQueue(torch.cuda.Stream(device=device), "d2h")
    host = torch.arange(8192, dtype=torch.int32, pin_memory=True)
    src = host.to(device)
    producer = torch.cuda.current_stream(device).record_event()
    dest = torch.empty_like(src)
    copyback = torch.empty_like(host, pin_memory=True)
    entered, release = Event(), Event()

    def urgent_input() -> None:
        with priority_transfers(device, "h2d"):
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("test did not release native input transfer")
            dest[:1].copy_(host[:1])  # synchronous small H2D on the submitting thread

    with ThreadPoolExecutor(max_workers=1) as executor:
        native = executor.submit(urgent_input)
        try:
            assert entered.wait(timeout=10)
            upload = uploads.submit(dest, host, 4096, (), "test/H2D")
            download = downloads.submit(copyback, src, 4096, (producer,), "test/D2H")
            download.result(timeout=10).synchronize()
            torch.testing.assert_close(copyback, host)
            assert not upload.done()
        finally:
            release.set()
        native.result(timeout=10)
    upload.result(timeout=10).synchronize()
    torch.testing.assert_close(dest.cpu(), host)
