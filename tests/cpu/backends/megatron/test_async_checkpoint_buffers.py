# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from functools import partial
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
