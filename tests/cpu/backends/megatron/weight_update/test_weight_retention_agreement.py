# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_receiver_failure(rank, rendezvous):
    import ray

    from relax.backends.megatron.weight_update.utils import run_rank0_rpc_calls, run_with_distributed_error_check

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    try:
        group = dist.group.WORLD
        assert run_with_distributed_error_check(lambda: rank, group) == rank
        reference, drained = object(), []

        def fail_submission():
            raise RuntimeError("receiver submission failed")

        def failed_get(ref):
            drained.append(ref)
            raise RuntimeError("reader also failed")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ray, "get", failed_get)
            with pytest.raises(RuntimeError, match="receiver submission failed"):
                run_rank0_rpc_calls([lambda: reference, fail_submission], group)
        assert drained == ([reference] if rank == 0 else [])
        dist.barrier(group=group)
    finally:
        dist.destroy_process_group()


def test_receiver_failure_reaches_all_actor_ranks(tmp_path):
    mp.spawn(_check_receiver_failure, args=(str(tmp_path / "rendezvous"),), nprocs=2)
