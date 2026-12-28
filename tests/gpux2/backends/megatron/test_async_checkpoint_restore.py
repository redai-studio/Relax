# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Two-rank CUDA save/restore through the conservative checkpoint hook.

Compare restored state with independent in-memory snapshots taken before each
save, then compare the next nonzero Adam update with uninterrupted training.
Planning, deferred D2H, writing and loading all use real backends.
"""

import time
from argparse import Namespace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


def _state(parameter, optimizer, rank):
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    def shard(name, tensor):
        # The prepended rank axis also handles Adam's CPU scalar step without
        # changing its value, device or optimizer semantics.
        return ShardedTensor.from_rank_offsets(name, tensor, (0, rank, 2), prepend_axis_num=1)

    state = optimizer.state_dict()
    state["state"] = {
        key: {name: shard(f"optimizer.{key}.{name}", value) for name, value in values.items()}
        for key, values in state["state"].items()
    }
    return {"model": shard("model", parameter.detach()), "optimizer": state}


def _snapshot(parameter, optimizer):
    return {"model": parameter.detach().clone(), **{k: v.clone() for k, v in optimizer.state[parameter].items()}}


def _assert_snapshot(parameter, optimizer, expected):
    actual = _snapshot(parameter, optimizer)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0, msg=name)


def _train_step(parameter, optimizer, wrapper, update):
    from relax.backends.megatron.async_checkpoint import wait_for_checkpoint_copy

    optimizer.zero_grad(set_to_none=True)
    (parameter * update).square().mean().backward()
    # Forward/backward runs while the writer may still be reading Adam state.
    wait_for_checkpoint_copy(wrapper)
    optimizer.step()


def _worker(rank, root):
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.strategies import torch as strategy_module
    from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy
    from megatron.training import async_utils

    from relax.backends.megatron.async_checkpoint import checkpoint_source, install
    from relax.utils.distributed_utils import init_gloo_group

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=(Path(root) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    init_gloo_group(distributed_timeout_minutes=2)
    queue = None
    completed = False
    try:
        install(
            Namespace(
                train_backend="megatron",
                ckpt_format="torch_dist",
                async_save=True,
                use_persistent_ckpt_worker=True,
                async_strategy="nvrx",
                async_ckpt_use_cpu_shm=False,
                only_load_weight=False,
            )
        )
        if hasattr(strategy_module, "get_async_strategy"):
            _, modules = strategy_module.get_async_strategy("nvrx")
            queue = modules["AsyncCallsQueue"](persistent=True)
            save_kwargs = {"async_strategy": "nvrx"}
        else:
            queue = async_utils._async_calls_queue
            save_kwargs = {}
        strategy = TorchDistSaveShardedStrategy(cached_metadata=True)
        parameter = torch.nn.Parameter(torch.arange(1, 65, device="cuda", dtype=torch.float32) + rank)
        optimizer = torch.optim.Adam([parameter], lr=0.01)
        wrapper = SimpleNamespace(optimizer=optimizer)
        _train_step(parameter, optimizer, wrapper, 1)

        for save_step in (1, 2):
            reference = _snapshot(parameter, optimizer)
            destination = Path(root) / f"checkpoint-{save_step}"
            destination.mkdir(exist_ok=True)
            with checkpoint_source(wrapper):
                request = dist_checkpointing.save(
                    _state(parameter, optimizer, rank),
                    str(destination),
                    sharded_strategy=strategy,
                    async_sharded_save=True,
                    **save_kwargs,
                )
                # Establish that both CUDA moments really use the deferred
                # path before starting the writer, rather than falling back.
                pending = wrapper._relax_checkpoint_copy
                expected_sources = sorted(
                    (optimizer.state[parameter][name].data_ptr(), optimizer.state[parameter][name].nbytes)
                    for name in ("exp_avg", "exp_avg_sq")
                )
                assert sorted((source.data_ptr(), source.nbytes) for source, _ in pending._copies) == expected_sources
                queue.schedule_async_request(request)
            _train_step(parameter, optimizer, wrapper, save_step + 1)
            uninterrupted = _snapshot(parameter, optimizer)
            assert not torch.equal(uninterrupted["model"], reference["model"])
            queue.maybe_finalize_async_calls(blocking=True)
            assert queue.get_num_unfinalized_calls() == 0

            restored = torch.nn.Parameter(torch.zeros_like(parameter))
            resumed_optimizer = torch.optim.Adam([restored], lr=0.01)
            resumed_wrapper = SimpleNamespace(optimizer=resumed_optimizer)
            # Materialize Adam's native destination state before native load.
            _train_step(restored, resumed_optimizer, resumed_wrapper, 1)
            loaded = dist_checkpointing.load(_state(restored, resumed_optimizer, rank), str(destination))
            with torch.no_grad():
                restored.copy_(loaded["model"])
            resumed_optimizer.load_state_dict(loaded["optimizer"])
            _assert_snapshot(restored, resumed_optimizer, reference)
            _train_step(restored, resumed_optimizer, resumed_wrapper, save_step + 1)
            _assert_snapshot(restored, resumed_optimizer, uninterrupted)
        completed = True
    finally:
        if queue is not None:
            queue.close(abort=not completed)
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
    reason="Requires two CUDA GPUs and NCCL for actual asynchronous checkpoint save/restore",
)
def test_async_checkpoint_restores_pre_save_cuda_adam_state(tmp_path, monkeypatch):
    import torch.multiprocessing as mp

    pytest.importorskip("megatron.core.dist_checkpointing")
    pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    # Exercise packed, reusable pinned buffers without reserving a GiB up front.
    monkeypatch.setenv("RELAX_CHECKPOINT_PINNED_POOL_GIB", "1")
    monkeypatch.setenv("RELAX_CHECKPOINT_PINNED_WARM_GIB", "0")
    monkeypatch.setenv("RELAX_CHECKPOINT_PINNED_PACK", "1")
    context = mp.spawn(_worker, args=(str(tmp_path),), nprocs=2, join=False)
    deadline = time.monotonic() + 180
    try:
        while not context.join(timeout=5):
            if time.monotonic() > deadline:
                raise TimeoutError("Asynchronous checkpoint save/restore exceeded 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=10)
