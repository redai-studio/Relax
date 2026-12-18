# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch

from relax.backends.megatron import activation_offload as offload
from relax.utils.activation_transfer import priority_transfers


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU for pinned transfers")


@pytest.mark.skipif(not torch.version.cuda, reason="requires the NVIDIA Triton backend")
def test_activation_offload_sm_copies_unaligned_chunks_in_both_directions(monkeypatch):
    pytest.importorskip("triton")
    from relax.utils import activation_copy

    # A DMA fallback could also produce the correct values. Observe real SM
    # launches and compare each direction independently, including guard bytes.
    launch = activation_copy.copy_on_sm
    streams = set()

    def observe(dst, src):
        launch(dst, src)
        streams.add((dst.is_cuda, torch.cuda.current_stream().cuda_stream))

    monkeypatch.setattr(activation_copy, "copy_on_sm", observe)
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    expected = torch.arange(32789, dtype=torch.int32).to(torch.uint8)
    host = torch.full((expected.numel() + 2,), 77, dtype=torch.uint8, pin_memory=True)
    data = expected.to(device)
    target = torch.full_like(host, 88, device=device)
    gate = torch.cuda.current_stream().record_event()
    down = rt.downloads.submit(host[1:-1], data, 16387, (gate,), "test/D2H")
    down.result(timeout=30).synchronize()
    torch.testing.assert_close(host[1:-1], expected)
    assert host[0] == host[-1] == 77
    host[1:-1].bitwise_not_()
    up = rt.uploads.submit(target[1:-1], host[1:-1], 16387, (gate,), "test/H2D")
    up.result(timeout=30).synchronize()
    result = target.cpu()
    torch.testing.assert_close(result[1:-1], expected.bitwise_not())
    assert result[0] == result[-1] == 88
    assert streams == {(False, rt.downloads.stream.cuda_stream), (True, rt.uploads.stream.cuda_stream)}


@pytest.mark.parametrize("prefetch", [False, True])
def test_activation_offload_restores_saved_values_and_gradients_on_consumer_stream(monkeypatch, prefetch):
    # Use a small representative pressure budget; copies and allocator events are real.
    monkeypatch.setattr(offload, "_COPY_BYTES", 1 << 14)
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    layer = torch.nn.Module()
    x = torch.linspace(-1, 1, 65536, device=device, requires_grad=True)
    forward = offload._LayerSaves(rt, layer, 40)
    with priority_transfers(device, "d2h"):
        with torch.autograd.graph.saved_tensors_hooks(forward.pack, forward.unpack):
            hidden = (x * 3).reshape(256, 256).T
            other = (x * 2 + 1).reshape(256, 256).T
            out = hidden.square() + other.square()
        del hidden, other
        # Both saves outlive their original Python views while the worker is
        # paused. Exercise reuse of same-sized blocks on the producer stream.
        torch.empty_like(x).fill_(123)
    # Ensure this exercises the real round trip even if backward catches the worker.
    assert forward.handles
    for ref in forward.handles:
        saved = ref()
        assert saved is not None
        saved.done.result(timeout=15).synchronize()
    if prefetch:
        rt.limit = 1 << 50
        forward.prefetch(x.detach())
    consumer = torch.cuda.Stream(device=device)
    consumer.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(consumer):
        actual = torch.autograd.grad(out.sum(), x)[0]
    torch.cuda.current_stream(device).wait_stream(consumer)
    torch.testing.assert_close(actual, 26 * x + 4)


def test_activation_restore_during_priority_reuses_queued_source_without_upload():
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    layer = offload._LayerSaves(rt, torch.nn.Module(), 1)
    producer = torch.cuda.Stream(device=device)
    with rt.downloads.priority(), rt.uploads.priority():
        with torch.cuda.stream(producer):
            value = torch.arange(4096, device=device).reshape(64, 64).T
            ptr = value.data_ptr()
            saved = layer.pack(value)
            del value
        # Neither worker can run until this scope exits. No H2D or CPU wait is needed.
        ready = saved.restore(rt, "test/H2D")
        assert ready.done()
        restored = layer.unpack(saved)
        assert restored.data_ptr() == ptr
        assert restored.stride() == (1, 64)
    torch.testing.assert_close(restored.cpu(), torch.arange(4096).reshape(64, 64).T)


def test_offload_priority_allows_metadata_before_bulk_and_promotes_waiting_consumer():
    device = torch.device("cuda", torch.cuda.current_device())
    queue = offload._Runtime(device, 1).downloads
    urgent = torch.cuda.Stream(device=device)
    src = torch.arange(65536, device=device)
    host = torch.empty_like(src, device="cpu", pin_memory=True)
    other = torch.empty_like(host, pin_memory=True)
    metadata = torch.empty(1, dtype=src.dtype, pin_memory=True)
    producer = torch.cuda.current_stream(device).record_event()
    # A recorded metadata event must precede any subsequently admitted bulk chunks.
    first = torch.cuda.Event(enable_timing=True)
    with priority_transfers(device, "d2h", lambda: first):
        bulk = queue.submit(host, src, 4096, (producer,), "test/D2H/bulk")
        # A decoder created after the pause must join the same admission gate.
        peer = offload._Runtime(device, 1)
        needed = peer.downloads.submit(other, src, 4096, (producer,), "test/D2H/needed")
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
    runtime = offload._Runtime(device, 1)
    host = torch.arange(8192, dtype=torch.int32, pin_memory=True)
    src = host.to(device)
    producer = torch.cuda.current_stream(device).record_event()
    dest = torch.empty_like(src)
    copyback = torch.empty_like(host, pin_memory=True)
    entered, release = Event(), Event()

    def urgent_input() -> None:
        with torch.cuda.device(device), priority_transfers(torch.device("cuda"), "h2d"):
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("test did not release native input transfer")
            dest[:1].copy_(host[:1])  # synchronous small H2D on the submitting thread

    with ThreadPoolExecutor(max_workers=1) as executor:
        native = executor.submit(urgent_input)
        try:
            assert entered.wait(timeout=10)
            upload = runtime.uploads.submit(dest, host, 4096, (), "test/H2D")
            download = runtime.downloads.submit(copyback, src, 4096, (producer,), "test/D2H")
            download.result(timeout=10).synchronize()
            torch.testing.assert_close(copyback, host)
            assert not upload.done()
        finally:
            release.set()
        native.result(timeout=10)
    upload.result(timeout=10).synchronize()
    torch.testing.assert_close(dest.cpu(), host)


def test_offload_releases_source_and_accounts_for_prefetch_across_decoders() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    rt.limit = 1 << 50
    layer = offload._LayerSaves(rt, torch.nn.Module(), 4, "QSA")
    marker = torch.ones(1, device=device)
    target = torch.empty(1, pin_memory=True)
    initial = torch.cuda.memory_allocated(device)
    with rt.uploads.priority():
        with rt.downloads.priority():
            x = torch.arange(1 << 20, dtype=torch.float32, device=device)
            saved = layer.pack(x)
            assert layer.pack(x) is saved
            assert saved.done is not None and not saved.done.done()
            assert saved.value is None
            del x
        saved.done.result(timeout=15).synchronize()
        # Advance the same worker past its last local reference before leaving the layer.
        gate = torch.cuda.current_stream().record_event()
        rt.downloads.submit(target, marker, 4096, (gate,), "marker").result(timeout=15).synchronize()
        assert torch.cuda.memory_allocated(device) <= initial
        layer.prefetch(None)
        assert saved.ready is not None and not saved.ready.done()
        assert torch.cuda.memory_allocated(device) <= initial
        # A second decoder cannot spend the same headroom while H2D is paused.
        peer = offload._Runtime(device, 1)
        second = offload._LayerSaves(peer, torch.nn.Module(), 8)
        other = second.pack(marker)
        peer.limit = torch.cuda.memory_allocated(device) + (4 << 20)
        second.prefetch(None)
        assert other.ready is None
    restored = layer.unpack(saved)
    torch.testing.assert_close(restored, torch.arange(1 << 20, dtype=torch.float32, device=device), rtol=0, atol=0)
    torch.testing.assert_close(second.unpack(other), marker)
