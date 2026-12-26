# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compare uneven CP shards with one uninterrupted GDN recurrence."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        from relax.models.qwen3_8.gdn_chunkwise import aligned_input
        from relax.models.qwen3_8.qsa_cp import _with_replay

        torch.manual_seed(42)
        # 160 rows per zigzag rank become contiguous shards of 192 and 128 rows.
        x = torch.randn(320, 1, 3, 2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn_like(x[:, :, 0])
        indices = torch.arange(320, device="cuda").view(4, 80)[[rank, 3 - rank]].flatten()

        def run(inputs, context=None):
            q, k, v = inputs.transpose(0, 1).unbind(dim=2)
            g = torch.full(q.shape[:-1], -0.01, device=q.device)
            y, _ = chunk_gated_delta_rule(
                q, k, v, g, torch.full_like(g, 0.5), use_qk_l2norm_in_kernel=True, cp_context=context
            )
            return y.transpose(0, 1)

        expected = run(x)
        expected.backward(grad)
        shard = x.detach()[indices].requires_grad_()

        def distributed(inputs):
            local, restore, context = aligned_input(inputs, dist.group.WORLD, 4)
            return restore(run(local, context))

        actual = checkpoint(_with_replay(distributed), shard, use_reentrant=True)
        actual.backward(grad[indices])
        torch.testing.assert_close(actual, expected[indices], rtol=0.01, atol=0.001)
        torch.testing.assert_close(shard.grad, x.grad[indices], rtol=0.01, atol=0.001)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs")
def test_chunkwise_gdn_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RELAX_QWEN38_GDN_STATE_REUSE", "1")
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
