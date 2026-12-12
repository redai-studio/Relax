# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch

from relax.backends.megatron import activation_offload as offload
from relax.utils.activation_transfer import TransferRequest, priority_transfers


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU for async pinned DMA")


@pytest.mark.parametrize("ready", [True, False])
def test_activation_replay_hit_and_late_copy_preserve_gradients(monkeypatch, ready):
    from contextlib import nullcontext
    from functools import partial

    from torch.utils.checkpoint import checkpoint

    from relax.utils.activation_replay import active_replay, replay_or_run

    monkeypatch.setattr(offload, "_COPY_BYTES", 1 << 14)
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    rt.steps, rt.peak, rt.budget = 2, 1 << 40, 1 << 24
    key = (1, "square", 0)
    x = torch.linspace(-2, 2, 65536, device=device, requires_grad=True)
    rt.plan[key] = x.nbytes * 2
    rt.slots[key] = torch.empty(x.nbytes * 2, device="cpu", pin_memory=True, dtype=torch.uint8)
    group = offload._Group(rt, 0, None)
    calls = []

    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            def build(capture):
                calls.append(capture)
                return value.square(), value * 2

            y, slope = replay_or_run("square", (value.shape,), build)
            ctx.save_for_backward(slope)
            return y

        @staticmethod
        def backward(ctx, grad):
            return grad * ctx.saved_tensors[0]

    def run(value):
        token = active_replay.set(partial(group.invoke, 1))
        try:
            return Square.apply(value)
        finally:
            active_replay.reset(token)

    y = checkpoint(partial(group.run, run), x, use_reentrant=True)
    entry = rt.leases[key]
    for copy in entry.tickets:
        copy.result(timeout=15).synchronize()
    with nullcontext() if ready else priority_transfers(device, "h2d"):
        group.prefetch()
        if ready:
            for copy in entry.tickets:
                copy.result(timeout=15).synchronize()
        y.sum().backward()
        if not ready:
            assert not any(copy.done() for copy in entry.tickets)
            assert not rt.room(rt.budget)
    for copy in entry.tickets:
        copy.result(timeout=15).synchronize()
    assert rt.room(rt.budget)
    assert key not in rt.leases
    assert calls == ([True] if ready else [True, False])
    torch.testing.assert_close(y, x.detach().square())
    torch.testing.assert_close(x.grad, 2 * x.detach())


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
