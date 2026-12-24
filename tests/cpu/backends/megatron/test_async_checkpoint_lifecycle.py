# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise checkpoint rank participation and async writer ownership."""

import errno
import os
from argparse import Namespace
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.megatron import async_checkpoint as checkpoint


def _pool_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        for invalid in (False, True):
            os.environ["RELAX_CHECKPOINT_PINNED_POOL_GIB"] = "bad" if invalid and rank else str(rank)
            os.environ["RELAX_CHECKPOINT_PINNED_WARM_GIB"] = "0"
            os.environ["RELAX_CHECKPOINT_PINNED_PACK"] = "1"
            group = dist.new_group(ranks=[0, 1], backend="gloo", timeout=timedelta(seconds=15))
            barrier_completed = False
            try:
                if invalid:
                    with pytest.raises(ValueError):
                        checkpoint._create_pinned_pool(group)
                else:
                    pool = checkpoint._create_pinned_pool(group)
                    if rank == 0:
                        assert pool is None
                    else:
                        # A lazy pool accepts a lease without reserving pinned memory.
                        pool.acquire()
                        pool.release()
                        del pool
                # Detect a rank returning before its peer's configuration collective.
                dist.barrier(group=group)
                barrier_completed = True
            finally:
                if barrier_completed:
                    dist.destroy_process_group(group)
    finally:
        dist.destroy_process_group()


def test_checkpoint_pool_initialization_keeps_ranks_in_sync(tmp_path):
    mp.spawn(_pool_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


def _modelopt_rank(rank, rendezvous):
    from megatron.training import checkpointing
    from modelopt.torch.opt import ModeloptStateManager

    from relax.backends.megatron import model as trainer

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(checkpoint, "_installed", True)
            patch.setattr(checkpoint, "get_gloo_group", lambda: dist.group.WORLD)
            patch.setattr(checkpointing, "has_nvidia_modelopt", rank == 0)
            model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
            checkpoint.validate_checkpoint_model([model])

            def unexpected_save_work(*args, **kwargs):
                pytest.fail("ModelOpt must be rejected before preparing the save")

            args = Namespace(task_type="pretrain")
            patch.setattr(trainer, "get_args", lambda: args)
            patch.setattr(trainer, "clear_memory", unexpected_save_work)
            if rank == 0:
                # Use ModelOpt's public state registration and recursive
                # detection, including conversion of a child module only.
                ModeloptStateManager(model[0], init_state=True)
            with pytest.raises(ValueError, match="does not support ModelOpt"):
                trainer.save(0, [model], None, None)
            assert vars(args) == {"task_type": "pretrain"}
            dist.barrier(group=dist.group.WORLD)

            if rank == 0:
                ModeloptStateManager(model[1], init_state=True)
            error = AssertionError if rank == 0 else ValueError
            with pytest.raises(error, match="multiple modelopt states|does not support ModelOpt"):
                trainer.save(0, [model], None, None)
            assert vars(args) == {"task_type": "pretrain"}
            dist.barrier(group=dist.group.WORLD)

            # Native saves must not inspect ModelOpt or enter the new
            # collective when the optimization hook has not been installed.
            patch.setattr(checkpoint, "_installed", False)
            patch.setattr(checkpoint, "get_gloo_group", unexpected_save_work)
            checkpoint.validate_checkpoint_model([model])
    finally:
        dist.destroy_process_group()


def test_checkpoint_modelopt_is_rejected_on_all_ranks_before_staging(tmp_path):
    pytest.importorskip("megatron.training.checkpointing")
    pytest.importorskip("modelopt.torch.opt")
    mp.spawn(_modelopt_rank, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)


def _handoff_rank(rank, directory):
    from megatron.core.dist_checkpointing.strategies import torch as strategy
    from megatron.training import async_utils
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest
    from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
    from torch.distributed.checkpoint.filesystem import _StoragePrefix

    os.environ["RELAX_CHECKPOINT_PINNED_POOL_GIB"] = "1"
    os.environ["RELAX_CHECKPOINT_PINNED_WARM_GIB"] = "0"
    os.environ["RELAX_CHECKPOINT_PINNED_PACK"] = "1"
    dist.init_process_group(
        "gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    queue = None
    try:
        with pytest.MonkeyPatch.context() as patch:
            # No CUDA staging or file writes should start before every rank
            # has handed off its successfully prepared CPU snapshot.
            patch.setattr(checkpoint, "get_gloo_group", lambda: dist.group.WORLD)
            patch.setattr(torch.cuda, "current_device", lambda: 0)
            patch.setattr(torch.cuda, "Stream", lambda **kwargs: None)

            def unexpected_write(*args):
                pytest.fail("writer started before peer preparation succeeded")

            patch.setattr(checkpoint, "_write_cpu_snapshot", unexpected_write)
            checkpoint.install(
                Namespace(
                    train_backend="megatron",
                    ckpt_format="torch_dist",
                    async_save=True,
                    use_persistent_ckpt_worker=True,
                    async_strategy="nvrx",
                    offload_train=True,
                    only_load_weight=False,
                )
            )
            if hasattr(strategy, "get_async_strategy"):
                modules = strategy.get_async_strategy("nvrx")[1]
                writer_class = modules["FileSystemWriterAsync"]
                queue = modules["AsyncCallsQueue"](persistent=True)
            else:
                writer_class = strategy.TorchDistSaveShardedStrategy.async_writer_class
                queue = async_utils._async_calls_queue
            planner = DefaultSavePlanner()
            planner.set_up_planner({"model": torch.tensor([3.0, 9.0])})
            plan = replace(planner.create_local_plan(), storage_data=_StoragePrefix(f"__{rank}_"))
            for _ in range(2):
                writer = writer_class(directory, thread_count=1)
                with pytest.raises((OSError, RuntimeError), match="before writer submission"):
                    with checkpoint.checkpoint_source(SimpleNamespace()):
                        writer.prepare_write_data(plan, planner)
                        if rank == 0:
                            raise OSError("injected failure before writer submission")
                        fn, preload, args = writer.get_save_function_and_args()
                        queue.schedule_async_request(AsyncRequest(fn, tuple(args), [], preload_fn=preload))
                assert queue.get_num_unfinalized_calls() == 0
                dist.barrier(group=dist.group.WORLD)
    finally:
        if queue is not None:
            queue.close()
        dist.destroy_process_group()


def test_checkpoint_pre_submission_failure_cancels_all_ranks_before_queueing(tmp_path):
    pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    mp.spawn(_handoff_rank, args=(str(tmp_path),), nprocs=2, join=True)


def _finalization_rank(rank: int, directory: str) -> None:
    from megatron.training.checkpointing import _finalize_checkpoint_on_all_ranks
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest

    checkpoint_dir = Path(directory)
    dist.init_process_group(
        "gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:

        def fail_publish() -> None:
            raise OSError(errno.ENOSPC, "injected run_config.yaml write failure")

        def publish() -> None:
            (checkpoint_dir / "tracker").write_text("9")

        with pytest.MonkeyPatch.context() as patch:
            # Keep the real NVRx request-index collective on the CPU.
            patch.setattr(torch.cuda, "current_device", lambda: "cpu")
            finalize = partial(
                _finalize_checkpoint_on_all_ranks, fail_publish if rank == 0 else None, dist.group.WORLD
            )
            request = AsyncRequest(None, (), [finalize], call_idx=1)
            expected_error = OSError if rank == 0 else RuntimeError
            with pytest.raises(expected_error, match="injected run_config.yaml write failure"):
                request.execute_finalize_fns()
            assert (checkpoint_dir / "tracker").read_text() == "8"
            dist.barrier(group=dist.group.WORLD)

            finalize = partial(_finalize_checkpoint_on_all_ranks, publish if rank == 0 else None, dist.group.WORLD)
            request = AsyncRequest(None, (), [finalize], call_idx=2)
            assert request.execute_finalize_fns() == 2
            assert (checkpoint_dir / "tracker").read_text() == "9"
    finally:
        dist.destroy_process_group()


def test_checkpoint_finalization_propagates_owner_write_failure(tmp_path):
    global_vars = pytest.importorskip("megatron.training.global_vars")
    if not hasattr(global_vars, "get_run_config"):
        pytest.skip("run_config checkpoint finalization requires the newer Megatron Core")
    pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    (tmp_path / "tracker").write_text("8")
    mp.spawn(_finalization_rank, args=(str(tmp_path),), nprocs=2, join=True)


def test_checkpoint_submission_failure_releases_unstarted_snapshot(tmp_path, monkeypatch):
    pool = checkpoint._PinnedBufferPool(0, 0, False)
    pool.acquire()
    destination = tmp_path / "snapshot.pt"
    buckets = [torch.tensor([3.0, 9.0])]
    results = Queue()

    def write(transforms, payload, result_queue):
        torch.save(payload[0], destination)

    snapshot = checkpoint._SnapshotWrite(write, pool, None, buckets, results)
    request = SimpleNamespace(
        preload_fn=None, async_fn=snapshot, async_fn_args=([], buckets, results), async_fn_kwargs={}
    )
    caller = checkpoint._ThreadCaller(group=None)
    failure = RuntimeError("cannot start checkpoint writer thread")

    def fail_start(thread):
        raise failure

    try:
        # ThreadPoolExecutor has already queued the task when Thread.start
        # raises. A later submit must not execute that stale task.
        with monkeypatch.context() as patch:
            patch.setattr("threading.Thread.start", fail_start)
            caller.schedule_async_call(request)
        assert caller.is_current_async_call_done(no_dist=True)
        assert results.get_nowait() is failure
        assert buckets == []
        assert not destination.exists()
        snapshot.cancel(failure)
        assert results.empty()

        pool.acquire()
        retry_buckets = [torch.tensor([5.0, 11.0])]
        retry_results = Queue()
        retry = checkpoint._SnapshotWrite(write, pool, None, retry_buckets, retry_results)
        request.async_fn = retry
        request.async_fn_args = ([], retry_buckets, retry_results)
        caller.schedule_async_call(request)
        assert caller.is_current_async_call_done(blocking=True, no_dist=True)
        assert retry_results.empty()
        torch.testing.assert_close(torch.load(destination, weights_only=True), torch.tensor([5.0, 11.0]))
        pool.acquire()
        pool.release()
    finally:
        caller.close()


def test_checkpoint_save_failure_does_not_cancel_a_submitted_writer():
    from threading import Event

    pool = checkpoint._PinnedBufferPool(0, 0, False)
    buckets, results = [object()], Queue()
    entered, release = Event(), Event()

    def write(*args):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test did not release writer")

    caller = checkpoint._ThreadCaller(group=None)
    optimizer = SimpleNamespace()
    error = RuntimeError("save failed after preparing its snapshot")
    try:
        # The save scope rolls back a prepared snapshot if scheduling has not
        # started; after submission, only the writer may release its storage.
        with pytest.raises(RuntimeError, match="save failed"):
            with checkpoint.checkpoint_source(optimizer):
                pool.acquire()
                snapshot = checkpoint._SnapshotWrite(write, pool, None, buckets, results)
                checkpoint._checkpoint_source.get().snapshots.append(snapshot)
                raise error
        assert results.get_nowait() is error
        pool.acquire()
        snapshot = checkpoint._SnapshotWrite(write, pool, None, buckets, results)
        with pytest.raises(RuntimeError, match="save failed"):
            with checkpoint.checkpoint_source(optimizer):
                checkpoint._checkpoint_source.get().snapshots.append(snapshot)
                caller.schedule_async_call(
                    SimpleNamespace(
                        preload_fn=None,
                        async_fn=snapshot,
                        async_fn_args=([], buckets, results),
                        async_fn_kwargs={},
                    )
                )
                assert entered.wait(10)
                raise error
        with pytest.raises(RuntimeError, match="still owns"):
            pool.acquire()
        assert results.empty()
        release.set()
        assert caller.is_current_async_call_done(blocking=True, no_dist=True)
        pool.acquire()
        pool.release()
    finally:
        release.set()
        caller.close()
