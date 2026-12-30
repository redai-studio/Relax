# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""End-to-end check of the optional FSDPTurbo MegaMoE dispatcher on two ranks."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _reference(hidden, routes, scores, gate_up, down):
    # All experts reside on CPU for this independent reference.
    rows = hidden.flatten(0, -2)
    result = torch.zeros_like(rows)
    for expert in range(len(down)):
        token, slot = torch.where(routes.flatten(0, -2) == expert)
        gate, up = F.linear(rows[token], gate_up[expert]).chunk(2, dim=-1)
        values = F.linear(F.silu(gate) * up, down[expert])
        result = result.index_add(0, token, values * scores.flatten(0, -2)[token, slot, None])
    return result.reshape_as(hidden)


def _check_dispatch(rank, rendezvous):
    from relax.backends.fsdp_turbo.performance_ops.megamoe import _EXECUTORS, megamoe_forward

    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        torch.manual_seed(42)
        # Route each token to a local and a remote expert.
        routes = torch.arange(256).remainder(4).reshape(2, 2, 64, 1)
        routes = torch.cat([routes, routes + 4], dim=-1)
        scores = torch.rand(2, 2, 64, 2).softmax(-1).requires_grad_()
        hidden = torch.randn(2, 2, 64, 512).bfloat16().float().requires_grad_()
        gate_up = (torch.randn(8, 256, 512) * 0.02).bfloat16().float().requires_grad_()
        down = (torch.randn(8, 512, 128) * 0.02).bfloat16().float().requires_grad_()
        dy = torch.randn_like(hidden).bfloat16().float()
        expected = _reference(hidden, routes, scores, gate_up, down)
        expected.backward(dy)

        def shard(tensor):
            return tensor.detach().chunk(2)[rank].bfloat16().npu().requires_grad_()

        x = hidden[rank].detach().bfloat16().npu().requires_grad_()
        weights = scores[rank].detach().npu().requires_grad_()
        layer = SimpleNamespace(num_global_experts=8, gate_up_proj=shard(gate_up), down_proj=shard(down))
        actual = megamoe_forward(layer, x, routes[rank].npu(), weights, ep_group=dist.group.WORLD)
        actual.backward(dy[rank].bfloat16().npu())
        for value, target in (
            (actual, expected[rank]),
            (x.grad, hidden.grad[rank]),
            (weights.grad, scores.grad[rank]),
            (layer.gate_up_proj.grad, gate_up.grad.chunk(2)[rank]),
            (layer.down_proj.grad, down.grad.chunk(2)[rank]),
        ):
            assert value.shape == target.shape
            # Compare BF16 device reductions with the FP32 reference.
            error = (value.detach().cpu().float() - target.detach()).norm() / target.detach().norm()
            assert error < 0.025
    finally:
        for executor in _EXECUTORS.values():
            executor.close()
        _EXECUTORS.clear()
        dist.destroy_process_group()


@pytest.mark.xdist_group("npu")
@pytest.mark.skipif(not hasattr(torch, "npu") or torch.npu.device_count() < 2, reason="Requires two Ascend NPUs")
def test_megamoe_dispatch(tmp_path: Path):
    mp.spawn(_check_dispatch, args=((tmp_path / "hccl").as_uri(),), nprocs=2)
