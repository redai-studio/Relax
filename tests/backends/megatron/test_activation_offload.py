# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch

from relax.backends.megatron import activation_offload as offload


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
        out = hidden.square()
    expected_bytes = hidden.nbytes
    del hidden
    assert forward.spilled == 0
    forward.spill()
    assert forward.spilled == expected_bytes
    if prefetch:
        rt.limit = 1 << 50
        forward.prefetch(x.detach())
    consumer = torch.cuda.Stream(device=device)
    consumer.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(consumer):
        actual = torch.autograd.grad(out.sum(), x)[0]
    torch.cuda.current_stream(device).wait_stream(consumer)
    torch.testing.assert_close(actual, 18 * x)


def test_offload_priority_allows_metadata_before_bulk_and_promotes_waiting_consumer():
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    urgent = torch.cuda.Stream(device=device)
    queue = offload.TransferQueue(stream)
    src = torch.arange(65536, device=device)
    host = torch.empty_like(src, device="cpu", pin_memory=True)
    other = torch.empty_like(host, pin_memory=True)
    metadata = torch.empty(1, dtype=src.dtype, pin_memory=True)
    producer = torch.cuda.current_stream(device).record_event()
    # A recorded metadata event must precede any subsequently admitted bulk chunks.
    first = torch.cuda.Event(enable_timing=True)
    with queue.priority(lambda: first):
        bulk = queue.submit(host, src, 4096, (producer,), "test/D2H/bulk")
        needed = queue.submit(other, src, 4096, (producer,), "test/D2H/needed")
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
