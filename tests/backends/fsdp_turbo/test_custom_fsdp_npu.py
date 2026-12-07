# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Run with torchrun --standalone --nproc_per_node=2 -m pytest <this file>."""

import os

import pytest
import torch


def test_custom_bf16_backward_fp32_reduction():
    pytest.importorskip("torch_npu")
    if "LOCAL_RANK" not in os.environ:
        pytest.skip("requires a two-rank torchrun launch")
    import torch.distributed as dist
    from fsdp_turbo.distributed.fine_grained_fully_shard import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == 2
        torch.manual_seed(928)
        model = torch.nn.Linear(256, 256, bias=False, device="npu")
        initial = model.weight.detach().cpu().clone()
        fully_shard(
            model,
            mesh=init_device_mesh("npu", (2,)),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0001)
        for step in range(4):
            optimizer.zero_grad(set_to_none=True)
            x = torch.full((64, 256), dist.get_rank() + 1, dtype=torch.bfloat16, device="npu")
            model(x).float().sum().backward()
            optimizer.step()
            actual = model.weight.full_tensor().detach().cpu()
            # Every output's derivative is one. Average the two ranks' input
            # sums: (64*1 + 64*2)/2 = 96, independently of the model weights.
            expected = initial - (step + 1) * 0.0001 * 96
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    finally:
        dist.destroy_process_group()
