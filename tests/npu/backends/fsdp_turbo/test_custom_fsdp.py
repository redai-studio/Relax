# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check gradient visibility across HCCL and compute streams on two NPUs."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_gradients(rank: int, rendezvous: str) -> None:
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives
    from fsdp_turbo.distributed.fine_grained_fully_shard import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        assert dist.get_world_size() == 2
        # Warm up the real cast/add/copy kernels before delaying the producer.
        warmup = torch.zeros(256, device="npu").to(torch.bfloat16)
        warmup.add_(1).clone()
        blocker = torch.zeros((16384, 16384), dtype=torch.bfloat16, device="npu")
        blocker_output = torch.empty_like(blocker)
        torch.mm(blocker, blocker, out=blocker_output)
        torch.npu.synchronize()
        model = torch.nn.Linear(256, 256, bias=False, device="npu", dtype=torch.bfloat16)
        fully_shard(
            model,
            mesh=init_device_mesh("npu", (2,)),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        )
        # Keep a known zero gradient allocation: the post-RS cast and accumulation
        # must finish before a consumer on the backward caller stream reads it.
        model.weight.grad = torch.zeros_like(model.weight)
        original_cast = collectives._to_dtype_if_needed
        delayed_casts = []

        def delayed_post_reduce_cast(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            if tensor.dtype == torch.float32 and dtype == torch.bfloat16:
                delayed_casts.append(tensor.dtype)
                # foreach_reduce records its RS event before this real cast.
                # Occupy that device stream so waiting on the RS event alone
                # exposes the old zero gradient to the caller's snapshot.
                for _ in range(16):
                    torch.mm(blocker, blocker, out=blocker_output)
            return original_cast(tensor, dtype)

        with patch.object(collectives, "_to_dtype_if_needed", delayed_post_reduce_cast):
            for _ in range(2):
                model.zero_grad(set_to_none=False)
                x = torch.full((64, 256), rank + 1, dtype=torch.bfloat16, device="npu")
                model(x).float().sum().backward()
                # Snapshot immediately on the caller stream, before any collective
                # or device-wide synchronization can hide a missing dependency.
                snapshot = model.weight.grad.to_local().clone()
                assert snapshot.dtype == torch.bfloat16
                # d(sum(Wx))/dW = sum(x); averaging ranks gives (64+128)/2=96.
                torch.testing.assert_close(
                    snapshot.cpu(), torch.full(snapshot.shape, 96, dtype=torch.bfloat16), atol=0, rtol=0
                )
        assert len(delayed_casts) == 2
    finally:
        dist.destroy_process_group()


@pytest.mark.xdist_group("npu")
@pytest.mark.skipif(not hasattr(torch, "npu") or torch.npu.device_count() < 2, reason="Requires two Ascend NPUs")
def test_custom_bf16_backward_fp32_reduction(tmp_path: Path) -> None:
    mp.spawn(_check_gradients, args=((tmp_path / "hccl").as_uri(),), nprocs=2)
