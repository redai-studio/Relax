# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch

from relax.backends.megatron import activation_offload as offload
from relax.utils.activation_transfer import priority_transfers


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU for pinned transfers")


def _offer_window(layer):
    # Force a ready producer and an open window. Real allocation, DMA and consumer
    # ordering are exercised without relying on the speed of a particular GPU.
    layer.prepare()
    if layer.producer is not None:
        layer.producer.synchronize()
        layer.choice().prepared.result(timeout=15)
    layer.offload(lambda: True)


@pytest.mark.parametrize("prefetch", [False, True])
def test_activation_offload_restores_saved_values_and_gradients_on_consumer_stream(prefetch):
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    x = torch.linspace(-1, 1, 512 * 512, device=device, requires_grad=True)
    used = set()
    # Learn the slots backward consumes. Only the larger, transposed save should move.
    for warmup in (True, False):
        forward = offload._LayerSaves(rt, torch.nn.Module(), 4, used)
        with torch.autograd.graph.saved_tensors_hooks(forward.pack, forward.unpack):
            hidden = (x * 3).repeat(2).reshape(512, 1024).T
            out = hidden.square().sum() + (x * 2 + 1).square().sum()
        del hidden
        _offer_window(forward)
        if warmup:
            assert forward.saved is None
            torch.autograd.grad(out, x)
    saved = forward.saved()
    assert saved.nbytes == 2 * x.nbytes and saved.value is None
    saved.done.result(timeout=15).synchronize()
    if prefetch:
        rt.limit = 1 << 50
        forward.prefetch()
        assert saved.ready is not None
    consumer = torch.cuda.Stream(device=device)
    consumer.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(consumer):
        actual = torch.autograd.grad(out, x)[0]
    torch.cuda.current_stream(device).wait_stream(consumer)
    torch.testing.assert_close(actual, 44 * x + 4)
    assert saved.ready is not saved.done


def test_activation_save_releases_wide_projection_and_restores_slice_for_backward() -> None:
    from torch.multiprocessing.reductions import StorageWeakRef

    device = torch.device("cuda", torch.cuda.current_device())
    saves = offload._LayerSaves(offload._Runtime(device, 1), torch.nn.Module(), 1, set())
    x = torch.randn(4096, 512, device=device, requires_grad=True)
    fused = torch.cat([x] * 5, dim=-1)
    storage = StorageWeakRef(fused.untyped_storage())
    with torch.autograd.graph.saved_tensors_hooks(saves.pack, saves.unpack):
        loss = fused[:, 512:1024].square().sum()
    del fused
    assert storage.expired()
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], 2 * x)

    # A compiled consumer may depend on the original pitch and a sibling
    # view may still bump the projection's version after the save.
    parent = torch.randn(4096, 2560, device=device)
    view = parent[:, 512:1024]
    packed = saves.pack(view)
    restored = saves.unpack(packed)
    torch.testing.assert_close(restored, view, check_stride=True)
    assert restored.storage_offset() == view.storage_offset()
    parent[:, :512].zero_()
    with pytest.raises(RuntimeError, match="modified in-place"):
        saves.unpack(packed)


def test_activation_restore_during_priority_reuses_queued_source_without_upload():
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    layer = offload._LayerSaves(rt, torch.nn.Module(), 1, {0})
    producer = torch.cuda.Stream(device=device)
    with rt.downloads.priority(), rt.uploads.priority():
        with torch.cuda.stream(producer):
            value = torch.arange(512 * 512, device=device).reshape(512, 512).T
            ptr = value.data_ptr()
            saved = layer.pack(value)
            _offer_window(layer)
            del value
        # Neither worker can run until this scope exits. No H2D or CPU wait is needed.
        ready = saved.value.restore(rt, "test/H2D")
        assert ready.done()
        restored = layer.unpack(saved)
        assert restored.data_ptr() == ptr
        assert restored.stride() == (1, 512)
    torch.testing.assert_close(restored.cpu(), torch.arange(512 * 512).reshape(512, 512).T)


def test_offload_priority_allows_metadata_before_bulk_and_promotes_waiting_consumer():
    device = torch.device("cuda", torch.cuda.current_device())
    queue = offload._Runtime(device, 1).downloads
    urgent = torch.cuda.Stream(device=device)
    src = torch.arange(65536, device=device)
    host = torch.empty_like(src, device="cpu", pin_memory=True)
    other = torch.empty_like(host, pin_memory=True)
    metadata = torch.empty(1, dtype=src.dtype, pin_memory=True)
    producer = torch.cuda.current_stream(device).record_event()
    # A recorded metadata event must precede any subsequently admitted bulk copies.
    first = torch.cuda.Event(enable_timing=True)
    with priority_transfers(device, "d2h", lambda: first):
        bulk = queue.submit(host, src, producer, "test/D2H/bulk")
        # A decoder created after the pause must join the same admission gate.
        peer = offload._Runtime(device, 1)
        needed = peer.downloads.submit(other, src, producer, "test/D2H/needed")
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
            upload = runtime.uploads.submit(dest, host, None, "test/H2D")
            download = runtime.downloads.submit(copyback, src, producer, "test/D2H")
            download.result(timeout=10).synchronize()
            torch.testing.assert_close(copyback, host)
            assert not upload.done()
        finally:
            release.set()
        native.result(timeout=10)
    upload.result(timeout=10).synchronize()
    torch.testing.assert_close(dest.cpu(), host)


def test_activation_offload_releases_discarded_graph_before_next_window() -> None:
    import weakref

    device = torch.device("cuda", torch.cuda.current_device())
    used: set[int] = set()
    layer = offload._LayerSaves(offload._Runtime(device, 1), torch.nn.Module(), 4, used=used)
    slots = []

    def pack(tensor: torch.Tensor) -> object:
        saved = layer.pack(tensor)
        slots.append(weakref.ref(saved))
        return saved

    x = torch.ones(1 << 18, device=device, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, layer.unpack):
        output = (2 * x).square()
        discarded = x.repeat(2).square()
    assert len(slots) == 2 and slots[1]() is not None
    del discarded
    # The larger branch must be collectible even if no later layer runs.
    assert slots[1]() is None and slots[0]() is not None
    assert not used
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 8))
    assert len(used) == 1


@pytest.mark.parametrize("expire", [False, True])
def test_activation_offload_rechecks_window_after_priority_copy(expire: bool) -> None:
    from threading import Event

    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    value = torch.arange(65536, dtype=torch.float32, device=device).view(256, 256).T
    buf = rt.pool.take(value.nbytes)
    assert buf is not None
    host = buf.allocate(value.nbytes, value.dtype).fill_(-1)
    allowed = Event()
    allowed.set()
    with rt.downloads.priority():
        save = offload._Save(value)
        save.submit(
            buf,
            rt,
            "test/window",
            producer=torch.cuda.current_stream().record_event(),
            window_open=allowed.is_set,
        )
        if expire:
            allowed.clear()
    save.done.result(timeout=15).synchronize()
    # An expired slot must never read stale pinned contents back into the graph.
    expected = torch.arange(65536, dtype=torch.float32)
    torch.testing.assert_close(host, torch.full_like(host, -1) if expire else expected)
    restored = save.unpack(rt, "test/restore")
    assert (restored.data_ptr() == value.data_ptr()) == expire
    torch.testing.assert_close(restored.cpu(), expected.view(256, 256).T)


def test_offload_releases_source_and_accounts_for_prefetch_across_decoders() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    rt = offload._Runtime(device, 1)
    rt.limit = 1 << 50
    layer = offload._LayerSaves(rt, torch.nn.Module(), 4, {0})
    marker = torch.ones(1, device=device)
    target = torch.empty(1, pin_memory=True)
    initial = torch.cuda.memory_allocated(device)
    with rt.uploads.priority():
        with rt.downloads.priority():
            x = torch.arange(1 << 20, dtype=torch.float32, device=device)
            packed = layer.pack(x)
            assert layer.pack(x) is packed
            _offer_window(layer)
            saved = packed.value
            assert saved.done is not None and not saved.done.done()
            assert saved.value is None
            del x
        saved.done.result(timeout=15).synchronize()
        # Advance the same worker past its last local reference before leaving the layer.
        gate = torch.cuda.current_stream().record_event()
        rt.downloads.submit(target, marker, gate, "marker").result(timeout=15).synchronize()
        assert torch.cuda.memory_allocated(device) <= initial
        layer.prefetch()
        assert saved.ready is not None and not saved.ready.done()
        assert torch.cuda.memory_allocated(device) <= initial
        # A second decoder cannot spend the same headroom while H2D is paused.
        peer = offload._Runtime(device, 1)
        second = offload._LayerSaves(peer, torch.nn.Module(), 8, {0})
        value = torch.ones(1 << 18, device=device)
        other = second.pack(value)
        _offer_window(second)
        other.value.done.result(timeout=15).synchronize()
        peer.limit = torch.cuda.memory_allocated(device) + (4 << 20)
        second.prefetch()
        assert other.value.ready is None
    restored = layer.unpack(packed)
    torch.testing.assert_close(restored, torch.arange(1 << 20, dtype=torch.float32, device=device), rtol=0, atol=0)
    torch.testing.assert_close(second.unpack(other), value)
