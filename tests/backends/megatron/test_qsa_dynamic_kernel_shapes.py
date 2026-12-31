# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check dynamic QSA Triton kernels against dense references on one GPU."""

import math

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="QSA Triton kernels require CUDA")


def _pack_bits(mask: torch.Tensor) -> torch.Tensor:
    padded = F.pad(mask, (0, -mask.shape[1] % 8))
    weights = 1 << torch.arange(8, device=mask.device)
    return (padded.reshape(mask.shape[0], -1, 8) * weights).sum(dim=-1).byte()


@pytest.mark.parametrize("rows, columns", [(1, 7), (7, 33), (17, 65), (33, 129), (65, 257)])
def test_qsa_dynamic_selector_matches_dense_reference(rows: int, columns: int) -> None:
    from relax.models.qwen3_8.ops import qsa_selector

    rng = torch.Generator(device="cuda").manual_seed(1234)
    scores = torch.randn(rows, 4, columns, device="cuda", dtype=torch.float32, generator=rng)
    positions = torch.arange(rows, device="cuda", dtype=torch.int32) * 31 + 7
    # Preserve the four-head FP32 addition order for an exact comparison.
    a, b, c, d = scores.clamp_min(0).unbind(dim=1)
    reference = (a + b + c + d) * (1 / math.sqrt(128))
    visible = (positions[:, None] + 1) // 4
    reference.masked_fill_(torch.arange(columns, device="cuda") >= visible, -torch.inf)
    assert torch.equal(qsa_selector.score_postprocess(scores, positions, 4, 128), reference)

    k = min(19, columns)
    top = reference.topk(k)
    selected = torch.zeros_like(reference, dtype=torch.bool)
    selected.scatter_(1, top.indices, top.values.isfinite())
    expected = _pack_bits(selected)
    packed = torch.empty_like(expected)
    qsa_selector.pack_topk(top.indices, top.values, packed)
    assert torch.equal(packed, expected)

    # Include a whole padding-only tile and make unwritten bytes visible.
    fused = torch.full((rows, expected.shape[1] + 65), 255, dtype=torch.uint8, device="cuda")
    qsa_selector.score_topk_pack(scores, positions, 4, 128, k, fused)
    assert torch.equal(fused, F.pad(expected, (0, 65)))

    all_candidates = torch.full_like(fused, 255)
    qsa_selector.pack_all_candidates(scores, positions, 4, 128, all_candidates)
    assert torch.equal(all_candidates, F.pad(_pack_bits(reference.isfinite()), (0, 65)))


def test_qsa_topk_large_padded_strides() -> None:
    from relax.models.qwen3_8.ops import qsa_selector

    # Exercise the wide specializations previously only compiled offline.
    # All 513 columns are visible and scores increase, so only column 0 is dropped.
    scores = torch.arange(513, device="cuda", dtype=torch.float32).repeat(1, 4, 1)
    positions = torch.tensor([513 * 4 - 1], device="cuda", dtype=torch.int32)
    expected = torch.zeros((1, 1025), device="cuda", dtype=torch.uint8)
    expected[0, 0] = 254
    expected[0, 1:64] = 255
    expected[0, 64] = 1

    top = scores[:, 0].topk(512)
    packed = torch.full((1, 1024), 255, device="cuda", dtype=torch.uint8)
    qsa_selector.pack_topk(top.indices, top.values, packed)
    assert torch.equal(packed, expected[:, :1024])
    fused = torch.full_like(expected, 255)
    qsa_selector.score_topk_pack(scores, positions, 4, 128, 512, fused)
    assert torch.equal(fused, expected)


def _check_packed_indices(flags: torch.Tensor) -> None:
    import triton

    from relax.models.qwen3_8.ops.qsa_block_mask import _pack_block_indices

    rows, blocks = flags.shape
    partial_counts = torch.empty(rows, device="cuda", dtype=torch.int32)
    full_counts = torch.empty_like(partial_counts)
    partial_indices = torch.full_like(flags, -1, dtype=torch.int32)
    full_indices = torch.full_like(partial_indices, -1)
    _pack_block_indices[(rows,)](
        flags, partial_counts, partial_indices, full_counts, full_indices, blocks, triton.next_power_of_2(blocks)
    )
    for kind, counts, indices in ((1, partial_counts, partial_indices), (2, full_counts, full_indices)):
        mask = flags == kind
        assert torch.equal(counts, mask.sum(dim=1))
        valid = torch.arange(blocks, device="cuda") < counts[:, None]
        assert torch.equal(indices[valid], torch.where(mask)[1])


@pytest.mark.parametrize("length", [129, 257, 384, 513])
@pytest.mark.parametrize("local", [False, True], ids=["global", "local"])
def test_qsa_dynamic_blocks_match_dense_reference(length: int, local: bool) -> None:
    from relax.models.qwen3_8.ops.qsa_block_mask import _classify_blocks

    rng = torch.Generator(device="cuda").manual_seed(1234)
    keys = torch.arange(length, device="cuda")
    queries = torch.cat((keys[:128], keys[256:])) if local else keys
    positions = keys.int()
    docs = torch.zeros_like(positions)
    width = math.ceil(length / 32)
    bits = torch.randint(256, (length, width), device="cuda", dtype=torch.uint8, generator=rng)
    # Later queries select all of the first 128 keys and none of the next 128.
    # Random bits alone would almost always yield partial blocks.
    bits[256:, :4] = 255
    bits[256:, 4:8] = 0
    rows, blocks = math.ceil(len(queries) / 128), math.ceil(length / 128)
    flags = torch.empty((rows, blocks), dtype=torch.uint8, device="cuda")
    _classify_blocks[(rows * blocks,)](
        docs,
        positions,
        bits,
        flags,
        length,
        blocks,
        width,
        128,
        4,
        queries if local else None,
        len(queries),
        local,
        num_warps=8,
    )

    # Each bit selects four keys. The current unfinished group is always visible up to the query.
    query = queries[:, None]
    selected = (bits[query, keys // 32] >> (keys // 4 % 8)) & 1
    dense = (keys <= query) & (selected.bool() | (keys >= (query + 1) // 4 * 4))
    # Padding incomplete tiles with False prevents them from being classified as full.
    padded = F.pad(dense, (0, blocks * 128 - length, 0, rows * 128 - len(queries)))
    tiles = padded.reshape(rows, 128, blocks, 128)
    expected = tiles.any(dim=(1, 3)).byte() + tiles.all(dim=(1, 3)).byte()
    assert torch.equal(flags, expected)
    _check_packed_indices(flags)


def test_qsa_pack_block_indices_across_warps() -> None:
    # A 513-block row requires a 1024-wide scan with both partial and full blocks.
    flags = (torch.arange(513, device="cuda") % 3).byte().unsqueeze(0)
    _check_packed_indices(flags)
