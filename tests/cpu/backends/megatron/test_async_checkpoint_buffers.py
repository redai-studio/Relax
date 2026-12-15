# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import gc
import os
import weakref
from functools import partial, wraps
from inspect import signature
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.async_checkpoint import (
    _DeferredCopy,
    _PinnedBufferPool,
    _snapshot_tensors,
    _ThreadCaller,
    _write_cpu_snapshot,
    _write_snapshot,
)


@pytest.mark.parametrize(
    ("budget", "warm_bytes", "sources"),
    [
        (12, 4, [torch.tensor([1, 2, 3], dtype=torch.int8), torch.tensor([4, 5], dtype=torch.int32)]),
        (8, 8, [torch.tensor([1, 2, 3, 4, 5], dtype=torch.int8), torch.tensor([257], dtype=torch.int16)]),
    ],
)
def test_checkpoint_pool_packs_aligned_views_and_reuses_storage(monkeypatch, budget, warm_bytes, sources):
    real_empty = torch.empty
    allocations = []

    def reserve(size, **options):
        assert options.pop("pin_memory")
        block = real_empty(size, **options)
        allocations.append(block)
        return block

    # Isolate physical pinning only; exercise actual typed views and storage.
    monkeypatch.setattr(torch, "empty", reserve)
    pool = _PinnedBufferPool(budget=budget, warm_bytes=warm_bytes, pack=True)
    pool.acquire()
    views = pool.allocate(sources)
    assert all(view is not None for view in views)
    for view, source in zip(views, sources, strict=True):
        view.copy_(source)
    for view, expected in zip(views, sources, strict=True):
        torch.testing.assert_close(view, expected)
    with pytest.raises(RuntimeError, match="still owns"):
        pool.acquire()
    allocation_count = len(allocations)
    pool.release()
    pool.acquire()
    reused_views = pool.allocate(sources)
    assert all(view is not None for view in reused_views)
    for view, source in zip(reused_views, sources, strict=True):
        view.copy_(source + 1)
    for view, source in zip(reused_views, sources, strict=True):
        torch.testing.assert_close(view, source + 1)
    assert len(allocations) == allocation_count
    pool.release()
    pool.acquire()
    changed = pool.allocate([torch.arange(13, dtype=torch.uint8), sources[1]])
    assert changed[0] is None
    assert changed[1] is not None
    pool.release()


@pytest.mark.parametrize("copy_error", [None, "checkpoint transfer failed"])
def test_checkpoint_pending_copy_fences_training_optimizer_update(monkeypatch, copy_error):
    from relax.backends.megatron import async_checkpoint
    from relax.backends.megatron import model as trainer

    entered_wait, started_update = Event(), Event()

    class CopyFinished(Event):
        def wait(self, timeout=None):
            entered_wait.set()
            return super().wait(timeout)

    # Only the event/error part of the real deferred-copy object is needed:
    # this test exercises its production wait and the trainer's call site,
    # without constructing CUDA streams or pretending to test D2H kernels.
    pending = object.__new__(_DeferredCopy)
    pending._finished = CopyFinished()
    pending._error = copy_error
    pending.group = None
    parameter = torch.nn.Parameter(torch.tensor([2.0]))
    adam = torch.optim.Adam([parameter], lr=0.1)
    parameter.grad = torch.ones_like(parameter)
    adam.step()
    adam.zero_grad()
    saved_parameter = parameter.detach().clone()
    saved_state = {key: value.clone() for key, value in adam.state[parameter].items()}

    class Optimizer:
        def __init__(self):
            self._relax_checkpoint_copy = pending

        def zero_grad(self):
            adam.zero_grad()

        def step(self):
            started_update.set()
            adam.step()
            return True, 1.0, None

    args = SimpleNamespace(
        fully_async=False,
        hybrid=False,
        custom_megatron_before_train_step_hook_path=None,
        enable_mtp_training=False,
        use_dynamic_batch_size=False,
        seq_length=1,
        micro_batch_size=1,
        decoder_seq_length=None,
        ci_test=False,
        check_for_nan_in_loss_and_grad=True,
        use_rollout_indexer_replay=False,
    )
    scheduler_steps = []
    optimizer = Optimizer()
    chunk = SimpleNamespace(zero_grad_buffer=lambda: None)
    scheduler = SimpleNamespace(step=lambda **kwargs: scheduler_steps.append(kwargs))

    def forward_backward(**kwargs):
        parameter.square().sum().backward()
        return []

    # Replace external Megatron scheduling/metrics, retaining real autograd,
    # Adam, the entire production trainer function and checkpoint fence.
    monkeypatch.setattr(trainer, "get_args", lambda: args)
    monkeypatch.setattr(trainer, "get_forward_backward_func", lambda: forward_backward)
    monkeypatch.setattr(trainer, "_is_global_zero_token_step", lambda _: False)
    monkeypatch.setattr(trainer.mpu, "is_pipeline_last_stage", lambda **kwargs: False)
    monkeypatch.setattr(async_checkpoint, "_any_rank", lambda flag, group: flag)
    errors = Queue()

    def train():
        try:
            trainer.train_one_step(args, 0, 0, [iter(())], [chunk], optimizer, scheduler, 1, 1)
        except BaseException as exc:
            errors.put(exc)

    training = Thread(target=train, daemon=True)
    try:
        training.start()
        assert entered_wait.wait(10), "Training never reached the pending checkpoint fence"
        assert not started_update.is_set()
        torch.testing.assert_close(parameter, saved_parameter)
        for key, expected in saved_state.items():
            torch.testing.assert_close(adam.state[parameter][key], expected)
        assert scheduler_steps == []
        pending._finished.set()
        training.join(10)
        assert not training.is_alive()
        if copy_error is not None:
            failure = errors.get_nowait()
            assert isinstance(failure, RuntimeError)
            assert copy_error in str(failure)
            assert not started_update.is_set()
            torch.testing.assert_close(parameter, saved_parameter)
            for key, expected in saved_state.items():
                torch.testing.assert_close(adam.state[parameter][key], expected)
            assert scheduler_steps == []
        else:
            assert errors.empty()
            assert started_update.is_set()
            assert not torch.equal(parameter, saved_parameter)
            assert adam.state[parameter]["step"] == saved_state["step"] + 1
            assert scheduler_steps == [{"increment": 1}]

            # Consuming a completed copy must not repeat the rank collective;
            # either deleting or clearing the internal slot is acceptable.
            def unexpected_collective(*args):
                pytest.fail("A completed checkpoint copy was consumed twice")

            monkeypatch.setattr(async_checkpoint, "_any_rank", unexpected_collective)
            async_checkpoint.wait_for_checkpoint_copy(optimizer)
    finally:
        pending._finished.set()
        training.join(10)


def test_async_checkpoint_freezes_cpu_values_until_background_write(tmp_path):
    entered, release = Event(), Event()
    source = torch.tensor([3.0, 7.0, 11.0])
    snapshot = _snapshot_tensors([(object(), source)], torch.device("cpu"))
    buckets = [(tmp_path / "state.pt", "state", ([], snapshot))]
    results = Queue()

    def write(transforms, payload, result_queue):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test did not release the background writer")
        torch.save(payload[0][2][1][0][1], payload[0][0])

    request = SimpleNamespace(
        preload_fn=None,
        async_fn=partial(_write_snapshot, write, []),
        async_fn_args=(buckets, results),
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

    _write_snapshot(fail, [], buckets, results, pool=pool)
    assert results.get_nowait() is failure
    assert buckets == []
    pool.acquire()
    pool.release()


@pytest.mark.parametrize("gc_enabled", [True, False], ids=["gc-enabled", "gc-disabled"])
def test_async_checkpoint_cpu_writer_preserves_gc_and_compacts_views(tmp_path, monkeypatch, gc_enabled):
    filesystem_async = pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async")
    from torch.distributed.checkpoint import FileSystemWriter, load
    from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
    from torch.distributed.checkpoint.filesystem import DEFAULT_SUFFIX
    from torch.distributed.checkpoint.planner import WriteItemType

    backing = torch.arange(1_000_000, dtype=torch.float32)
    state = {
        "model": backing[10:110],
        "optimizer": {"moment": backing[200:300], "step": torch.tensor(3)},
        "extra": {"iteration": 3, "tag": "cpu-snapshot"},
    }
    expected = {"model": state["model"].clone(), "moment": state["optimizer"]["moment"].clone()}
    root = tmp_path / "checkpoint"
    writer = FileSystemWriter(root)
    planner = DefaultSavePlanner()
    planner.set_up_planner(state, is_coordinator=True)
    writer.set_up_storage_writer(True)
    local = writer.prepare_local_plan(planner.create_local_plan())
    plans, metadata = planner.create_global_plan([local])
    plan = planner.finish_plan(writer.prepare_global_plan(plans)[0])
    byte_items, tensor_items = [], []
    for item in plan.items:
        target = byte_items if item.type == WriteItemType.BYTE_IO else tensor_items
        target.append((item, planner.resolve_data(item)))
    key = f"{plan.storage_data.prefix}0{DEFAULT_SUFFIX}"
    buckets = [(root / key, key, (byte_items, tensor_items))]
    results = Queue()
    entered, release = Event(), Event()
    real_fsync = os.fsync
    transforms = [writer.transforms] if hasattr(writer, "transforms") else []

    def blocked_fsync(fd):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test did not release checkpoint fsync")
        real_fsync(fd)

    write_item = filesystem_async._write_item
    write_signature = signature(write_item)
    compact_views = []
    peak_compact_bytes = 0
    budget = max(value.nbytes for value in expected.values())

    @wraps(write_item)
    def observe_write(*args, **kwargs):
        nonlocal peak_compact_bytes
        data = write_signature.bind(*args, **kwargs).arguments["data"]
        if isinstance(data, torch.Tensor) and data.numel() == expected["model"].numel():
            compact_views.append(weakref.ref(data))
            # Measure distinct storages referenced by live staging tensors.
            # Successive writes can reuse a tensor or alias the same storage.
            storages = {}
            for view in compact_views:
                if (tensor := view()) is not None:
                    storage = tensor.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
            peak_compact_bytes = max(peak_compact_bytes, sum(storages.values()))
        return write_item(*args, **kwargs)

    monkeypatch.setattr(filesystem_async, "_write_item", observe_write)
    monkeypatch.setattr(os, "fsync", blocked_fsync)
    original_gc = gc.isenabled()
    caller = _ThreadCaller(group=None)
    try:
        (gc.enable if gc_enabled else gc.disable)()
        caller.schedule_async_call(
            SimpleNamespace(
                preload_fn=None,
                async_fn=partial(_write_snapshot, _write_cpu_snapshot, transforms),
                async_fn_args=(buckets, results),
                async_fn_kwargs={},
            )
        )
        assert entered.wait(10), results.get_nowait() if not results.empty() else "writer did not reach fsync"
        assert 0 < peak_compact_bytes <= budget
        assert gc.isenabled() is gc_enabled
        assert not caller.is_current_async_call_done(no_dist=True)
        release.set()
        assert caller.is_current_async_call_done(blocking=True, no_dist=True)
        assert gc.isenabled() is gc_enabled
        outputs = results.get_nowait()
        assert not isinstance(outputs, Exception), outputs
        writer.finish(metadata, [outputs[0]])
        assert (root / key).stat().st_size < 100_000
        restored = {
            "model": torch.zeros(100),
            "optimizer": {"moment": torch.zeros(100), "step": torch.tensor(0)},
            "extra": {"iteration": 0, "tag": ""},
        }
        load(restored, checkpoint_id=root)
        torch.testing.assert_close(restored["model"], expected["model"], rtol=0, atol=0)
        torch.testing.assert_close(restored["optimizer"]["moment"], expected["moment"], rtol=0, atol=0)
        assert restored["optimizer"]["step"] == 3
        assert restored["extra"] == state["extra"]
    finally:
        release.set()
        caller.close()
        (gc.enable if original_gc else gc.disable)()
