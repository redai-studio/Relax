# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _cp_worker(rank: int, init_method: str) -> None:
    from megatron.bridge.training.utils.packed_seq_utils import get_thd_cp_partition_indices
    from megatron.core.packed_seq_params import PackedSeqParams

    from relax.models.minimax_m31.packed_layout import PackedBlockLayout
    from relax.models.minimax_m31.sparse_attention import qsa_block_sparse_attention

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=init_method, world_size=2, rank=rank, timeout=timedelta(minutes=3))
    group = dist.group.WORLD
    try:
        # The first Bridge slice must also handle a cu table just over TE's 48 KiB limit.
        cu = torch.arange(12289, dtype=torch.int32, device=device) * 4
        indices = get_thd_cp_partition_indices(cu, total_tokens=12288 * 4, cp_group=group, device=device)
        expected = torch.arange(12288 * 4, device=device).view(-1, 4)[:, [rank, 3 - rank]]
        torch.testing.assert_close(indices, expected.flatten())

        bounds = [0, 392, 664]
        cu = torch.tensor(bounds, dtype=torch.int32, device=device)
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
        shards = []
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            chunks = torch.arange(start, end, device=device).chunk(4)
            shards.extend([chunks[rank], chunks[3 - rank]])
        local_ids = torch.cat(shards)
        generator = torch.Generator(device=device).manual_seed(321)
        full = [
            torch.randn(
                bounds[-1], heads, 128, device=device, dtype=torch.bfloat16, generator=generator
            ).requires_grad_()
            for heads in (4, 1, 1)
        ]
        local = [tensor.detach()[local_ids].requires_grad_() for tensor in full]

        def attend(tensors: list[torch.Tensor], ids: torch.Tensor | None = None) -> torch.Tensor:
            layout = PackedBlockLayout(bounds, 128, device, ids)
            # Select all causal blocks so cross-rank contributions reach both dK and dV.
            flags = (
                (layout.block_first_token[None, :] >= layout.token_start[:, None])
                & (layout.block_first_token[None, :] <= layout.query_ids[:, None])
            ).to(torch.uint8)
            return qsa_block_sparse_attention(
                *tensors,
                flags,
                layout.token_start.int(),
                layout.query_ids.int(),
                layout.token_block_start.int(),
                layout.token_start.int(),
                layout.block_first_token.int(),
                layout.block_last_token.int(),
                128**-0.5,
                128,
                cp_group=group if ids is not None else None,
                packed_seq_params=packed,
            )

        reference = attend(full)
        actual = attend(local, local_ids)
        grad = torch.randn(reference.shape, device=device, dtype=reference.dtype, generator=generator)
        reference.backward(grad)
        actual.backward(grad[local_ids])
        torch.testing.assert_close(actual, reference[local_ids], rtol=0.02, atol=0.005)
        for shard, whole in zip(local, full, strict=True):
            torch.testing.assert_close(shard.grad, whole.grad[local_ids], rtol=0.02, atol=0.008)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="MiniMax CP attention needs two CUDA devices")
def test_minimax_cp2_matches_cp1_outputs_and_gradients(tmp_path: Path) -> None:
    mp.spawn(_cp_worker, args=(f"file://{tmp_path / 'cp-init'}",), nprocs=2, join=True)
