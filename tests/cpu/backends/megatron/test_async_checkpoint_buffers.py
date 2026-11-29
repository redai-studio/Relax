# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from functools import partial
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.async_checkpoint import (
    _PinnedBufferPool,
    _snapshot_tensors,
    _ThreadCaller,
    _write_snapshot,
)


def test_checkpoint_pool_packs_aligned_views_and_reuses_storage(monkeypatch):
    real_empty = torch.empty
    allocations = []

    def reserve(size, **options):
        assert options.pop("pin_memory")
        block = real_empty(size, **options)
        allocations.append(block)
        return block

    # Isolate physical pinning only; exercise actual typed views and storage.
    monkeypatch.setattr(torch, "empty", reserve)
    pool = _PinnedBufferPool(budget=12, warm_bytes=4, pack=True)
    sources = [torch.tensor([1, 2, 3], dtype=torch.int8), torch.tensor([4, 5], dtype=torch.int32)]
    pool.acquire()
    views = pool.allocate(sources)
    assert all(view is not None for view in views)
    for view, source in zip(views, sources, strict=True):
        view.copy_(source)
    for view, expected in zip(views, sources, strict=True):
        torch.testing.assert_close(view, expected)
    with pytest.raises(RuntimeError, match="still owns"):
        pool.acquire()
    addresses = [view.data_ptr() for view in views]
    allocation_count = len(allocations)
    pool.release()
    pool.acquire()
    assert [view.data_ptr() for view in pool.allocate(sources)] == addresses
    assert len(allocations) == allocation_count
    pool.release()
    pool.acquire()
    changed = pool.allocate([torch.arange(13, dtype=torch.uint8), sources[1]])
    assert changed[0] is None
    assert changed[1] is not None
    pool.release()


def test_async_checkpoint_freezes_cpu_values_until_background_write(tmp_path):
    entered, release = Event(), Event()
    source = torch.tensor([3.0, 7.0, 11.0])
    snapshot = _snapshot_tensors([(object(), source)], torch.device("cpu"))
    buckets = [(tmp_path / "state.pt", "state", ([], snapshot))]
    results = Queue()

    def write(transforms, unused, rank, payload, result_queue, stage_bytes):
        assert stage_bytes == 0
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test did not release the background writer")
        torch.save(payload[0][2][1][0][1], payload[0][0])

    request = SimpleNamespace(
        preload_fn=None,
        async_fn=partial(_write_snapshot, write, []),
        async_fn_args=(0, buckets, results),
        async_fn_kwargs={},
    )
    caller = _ThreadCaller(group=None)
    try:
        caller.schedule_async_call(request)
        assert entered.wait(10)
        source.fill_(99)
        assert not caller.is_current_async_call_done(no_dist=True)
        with pytest.raises(RuntimeError, match="one in-flight"):
            caller.schedule_async_call(request)
        release.set()
        assert caller.is_current_async_call_done(blocking=True, no_dist=True)
        assert results.empty()
        assert buckets == []
        restored = torch.load(tmp_path / "state.pt", weights_only=True)
        torch.testing.assert_close(restored, torch.tensor([3.0, 7.0, 11.0]))
    finally:
        release.set()
        caller.close()


def test_async_checkpoint_write_failure_releases_pool_and_reports_error():
    pool = _PinnedBufferPool(budget=0, warm_bytes=0, pack=True)
    pool.acquire()
    buckets = [object()]
    results = Queue()
    failure = OSError("checkpoint storage unavailable")

    def fail(*args):
        with pytest.raises(RuntimeError, match="still owns"):
            pool.acquire()
        raise failure

    _write_snapshot(fail, [], 0, buckets, results, pool=pool)
    assert results.get_nowait() is failure
    assert buckets == []
    pool.acquire()
    pool.release()
