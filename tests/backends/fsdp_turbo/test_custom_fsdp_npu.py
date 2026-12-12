# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Run with torchrun --standalone --nproc_per_node=2 -m pytest <this file>."""

import os

import pytest
import torch


def test_custom_bf16_backward_fp32_reduction(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_npu")
    if "LOCAL_RANK" not in os.environ:
        pytest.skip("requires a two-rank torchrun launch")
    import torch.distributed as dist
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives
    from fsdp_turbo.distributed.fine_grained_fully_shard import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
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

        monkeypatch.setattr(collectives, "_to_dtype_if_needed", delayed_post_reduce_cast)
        for _ in range(2):
            model.zero_grad(set_to_none=False)
            x = torch.full((64, 256), dist.get_rank() + 1, dtype=torch.bfloat16, device="npu")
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
