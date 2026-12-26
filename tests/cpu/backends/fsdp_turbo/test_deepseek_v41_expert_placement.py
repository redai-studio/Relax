# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.tensor import DeviceMesh, Shard, distribute_tensor

from relax.backends.fsdp_turbo.deepseek_v41.expert_placement import ExpertPlacement


def _placement_worker(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        mesh = DeviceMesh("cpu", torch.arange(2))
        experts = nn.Module()
        for name, size in (("gate_up_proj", 4), ("down_proj", 2)):
            weights = torch.arange(8 * size * 2, dtype=torch.float32).view(8, size, 2)
            experts.register_parameter(name, nn.Parameter(distribute_tensor(weights, mesh, [Shard(0)])))
        gate = nn.Identity()
        layer = SimpleNamespace(ffn=SimpleNamespace(gate=gate, experts=experts))
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        opt = torch.optim.AdamW(experts.parameters(), lr=0.01, foreach=False)
        placement = ExpertPlacement(model, opt, dist.group.WORLD)

        # Only the second rank sees the hot pair. They initially share an owner.
        ids = torch.arange(8).view(4, 2) if rank == 0 else torch.tensor([[0, 1]]).expand(4, 2)
        scores = torch.tensor([[0.25, 0.75]]).expand_as(ids)
        gate((scores, ids))
        for p in experts.parameters():
            p.grad = p.detach() + 1
        opt.step()
        opt.zero_grad()

        def snapshot() -> list[torch.Tensor]:
            return [
                value.full_tensor().detach().clone()
                for p in experts.parameters()
                for value in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])
            ]

        logical = snapshot()
        placement.after_update()
        values, physical = gate((scores, torch.arange(8).view(4, 2)))
        assert torch.equal(values, scores)
        assert physical[0, 0] // 4 != physical[0, 1] // 4
        placed = snapshot()
        for x, expected in zip(placed, logical, strict=True):
            assert torch.equal(x[physical.flatten()], expected)

        with pytest.raises(OSError, match="write failed"), placement.checkpoint():
            for x, expected in zip(snapshot(), logical, strict=True):
                assert torch.equal(x, expected)
            raise OSError("write failed")
        for x, expected in zip(snapshot(), placed, strict=True):
            assert torch.equal(x, expected)
    finally:
        dist.destroy_process_group()


def test_deepseek_v41_placement_preserves_adamw_and_logical_checkpoint_order(tmp_path: Path) -> None:
    mp.spawn(_placement_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
