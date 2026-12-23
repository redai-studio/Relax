# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the FSDPTurbo context-parallel loss helper on two Gloo ranks."""

import datetime
from pathlib import Path

import torch

from relax.backends.fsdp_turbo.packed_sft import DocumentLayout, document_weighted_mean


def _distributed_mtp_worker(rank: int, world_size: int, rendezvous: str) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        layout = DocumentLayout((3, 4, 2), world_size, rank)
        labels = torch.tensor([[1, -100, -100, 1, 1, -100, -100, -100, -100]])
        values = torch.tensor([[2.0, 0, 0, 6.0, 2.0, 0, 0, 0, 0]])
        weights = torch.tensor([3.0, 5.0, 2.0])
        local_labels = layout.shard(labels, fill=-100)
        local_values = layout.shard(values).requires_grad_()
        nll = local_values * local_labels.ne(-100)
        loss = document_weighted_mean(nll, local_labels, weights, layout, dist.group.WORLD)
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(2.6))
        expected = torch.tensor([[0.3, 0, 0, 0.25, 0.25, 0, 0, 0, 0]]) * world_size
        torch.testing.assert_close(local_values.grad, layout.shard(expected))
    finally:
        dist.destroy_process_group()


def test_cp2_mtp_loss_and_backward_compensation(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_distributed_mtp_worker, args=(2, (tmp_path / "store").as_uri()), nprocs=2)
