# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="QSA Triton CSR validation requires CUDA")
@pytest.mark.parametrize("tile_blocks", [8, 16])
def test_qsa_kv_masks_match_sorted_csr(tile_blocks: int) -> None:
    from relax.models.qwen3_8.ops.qsa_cute.triton_qsa import build_qsa_kv_tile_csr_torch
    from relax.models.qwen3_8.ops.qsa_cute.triton_qsa_select import qsa_build_kv_tile_csr_fused

    # Exercise bit 31 of a packed word, an empty query, and a partial word after the compaction boundary.
    ids = torch.tensor([[0, 7], [8, 16], [-1, -1], [7, 15]], dtype=torch.int32, device="cuda")
    ids = ids.repeat(2, 257, 1)[:, :1025].contiguous()
    counts = (ids >= 0).sum(-1).int()
    expected = build_qsa_kv_tile_csr_torch(ids, counts, 17, tile_blocks)
    offsets, queries, bits, tiles = qsa_build_kv_tile_csr_fused(ids, counts, 17, tile_blocks)
    assert tiles == expected.n_tiles
    torch.testing.assert_close(offsets, expected.tile_offsets, atol=0, rtol=0)
    torch.testing.assert_close(queries, expected.entry_query, atol=0, rtol=0)
    torch.testing.assert_close(bits, expected.entry_bits, atol=0, rtol=0)
