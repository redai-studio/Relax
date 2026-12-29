# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""BQ=2 Block-Union Coalesced QSA Forward.

For Qwen4 GQA geometry (`HQ=16, HK=2, G=8, D=256, compress_ratio=4`), the
single-query `_forward` kernel pads `G=8` to `BH=16` (50% MMA waste) and loads
each query's 2,051 K/V tokens independently from HBM/L2.

This module packs two consecutive queries into BH=16:
1. `_build_bq_block_union_kernel`: host-sync-free in-register Triton bitonic
   sort + associative segmented-OR/count scan merging `BQ` queries' 512
   four-token block IDs into `(union_blks, union_masks, union_cnt)` in `<0.25ms`
   with only `~78 MiB` temp memory (`3.2x` smaller than `token_routes`).
2. `_forward_bq_block_union_kernel`: loads each 4-token KV block ONCE across all
   `BQ` queries (`BQ * 8` heads), masking each query with its exact membership
   bit so every query attends to its exact same KV set in exact ascending block
   order, followed by its exact `0..3` causal tail tokens.
3. `_GroupedBQ` saves compact block IDs for backward. Aligned documents use
   block-native CSR, while unaligned documents expand token indices for CSR.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped_csr_bwd
from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped import _prepare_kv
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_BQ_FWD_LOGGED = False


@triton.jit
def _dedup_or_combine(b1, m1, b2, m2):
    return b2, tl.where(b1 == b2, m1 | m2, m2)


@triton.jit
def _dedup_cnt_combine(b1, c1, b2, c2):
    return b2, tl.where(b1 == b2, c1 + c2, c2)


@triton.jit
def _build_bq_block_union_kernel(
    SELECTED_IDS,  # [T_q, S_BLK] int32 (document-relative block ids, -1 invalid)
    DOC_STARTS,  # [T_q] int32 (global physical document start per query)
    UNION_BLKS,  # [n_tiles, U_CAP] int32 (global token start of each unique 4-tok block)
    UNION_MASKS,  # [n_tiles, U_CAP] uint8 (bit qq set iff query qq selected this block)
    UNION_CNT,  # [n_tiles] int32
    T_Q,
    T_KV,
    S_BLK: tl.constexpr,
    RATIO: tl.constexpr,
    BQ: tl.constexpr,
    U_CAP: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    q_idx = tl.arange(0, BQ)
    s_idx = tl.arange(0, S_BLK)
    t_rows = tile * BQ + q_idx  # [BQ]
    row_valid = t_rows < T_Q
    safe_rows = tl.minimum(t_rows, T_Q - 1)
    doc_start = tl.load(DOC_STARTS + safe_rows, mask=row_valid, other=0)  # [BQ]
    ids = tl.load(
        SELECTED_IDS + safe_rows[:, None] * S_BLK + s_idx[None, :],
        mask=row_valid[:, None],
        other=-1,
    )  # [BQ, S_BLK]
    blk_start = doc_start[:, None] + ids * RATIO
    valid = (ids >= 0) & row_valid[:, None] & (blk_start >= 0) & (blk_start < T_KV)
    Q_SHIFT: tl.constexpr = 1
    sentinel: tl.constexpr = (1 << (31 - Q_SHIFT)) - 1
    blk_start = tl.where(valid, blk_start, sentinel)
    packed = ((blk_start << Q_SHIFT) | q_idx[:, None]).to(tl.int32)
    flat = tl.reshape(packed, (U_CAP,))
    sorted_flat = tl.sort(flat)

    q_mask: tl.constexpr = (1 << Q_SHIFT) - 1
    blk = sorted_flat >> Q_SHIFT
    qq = sorted_flat & q_mask
    is_valid = blk < sentinel
    bit = tl.where(is_valid, (1 << qq).to(tl.int32), 0)

    # Forward segmented-OR produces the full union bitmask at the last slot of each block run.
    _, fwd_mask = tl.associative_scan((blk, bit), axis=0, combine_fn=_dedup_or_combine, reverse=False)
    # Reverse segmented-count == 1 iff this slot is strictly the last element of its block run
    # (works identically even if an input row ever contained duplicate block ids).
    ones = tl.full((U_CAP,), 1, tl.int32)
    _, rev_cnt = tl.associative_scan((blk, ones), axis=0, combine_fn=_dedup_cnt_combine, reverse=True)

    is_last = is_valid & (rev_cnt == 1)
    is_last_i = is_last.to(tl.int32)
    pos = tl.maximum(tl.cumsum(is_last_i, axis=0) - 1, 0)
    total = tl.sum(is_last_i, axis=0)

    out_base = tile * U_CAP
    tl.store(UNION_BLKS + out_base + pos, blk, mask=is_last)
    tl.store(UNION_MASKS + out_base + pos, fwd_mask.to(tl.uint8), mask=is_last)
    tl.store(UNION_CNT + tile, total)


@triton.jit
def _forward_bq_block_union_kernel(
    Q,
    K,
    V,
    UNION_BLKS,
    UNION_MASKS,
    UNION_CNT,
    TAIL_STARTS,
    TAIL_COUNTS,
    O,
    L,
    T_Q,
    T_KV,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BQ: tl.constexpr,
    BH: tl.constexpr,
    U_CAP: tl.constexpr,
    BK_BLKS: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    BF16_PRODUCTS: tl.constexpr,
    K_STRIDE_T: tl.constexpr,
    V_STRIDE_T: tl.constexpr,
    BF16_OUT: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    kh = tl.program_id(1).to(tl.int64)
    k_stride_t = HK * D if K_STRIDE_T == 0 else K_STRIDE_T
    v_stride_t = HK * D if V_STRIDE_T == 0 else V_STRIDE_T

    row_idx = tl.arange(0, BH)
    q_local = row_idx // G  # [BH] in 0..BQ-1
    h_local = row_idx % G  # [BH] in 0..G-1
    t_row = tile * BQ + q_local  # [BH]
    row_valid = t_row < T_Q
    safe_t_row = tl.minimum(t_row, T_Q - 1)
    row_qbit = (1 << q_local).to(tl.uint8)  # [BH]

    d = tl.arange(0, D)
    q_ptrs = (safe_t_row[:, None] * HQ + kh * G + h_local[:, None]) * D + d[None, :]
    q = tl.load(Q + q_ptrs, mask=row_valid[:, None], other=0)

    maximum = tl.full((BH,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, D), tl.float32)

    u_cnt = tl.load(UNION_CNT + tile)
    u_base = tile * U_CAP
    b_offs = tl.arange(0, BK_BLKS)
    sub_offs = tl.arange(0, 4)

    for start in range(0, u_cnt, BK_BLKS):
        idx = start + b_offs
        b_valid = idx < u_cnt
        blk_starts = tl.load(UNION_BLKS + u_base + idx, mask=b_valid, other=0).to(tl.int64)
        blk_masks = tl.load(UNION_MASKS + u_base + idx, mask=b_valid, other=0)  # uint8 [BK_BLKS]

        # Expand BK_BLKS 4-token blocks -> BK contiguous token ids & masks.
        tok_ids = tl.reshape(blk_starts[:, None] + sub_offs[None, :], (BK,))
        tok_b_valid = tl.reshape(tl.broadcast_to(b_valid[:, None], (BK_BLKS, 4)), (BK,))
        tok_b_valid = tok_b_valid & (tok_ids >= 0) & (tok_ids < T_KV)
        tok_ids = tl.where(tok_b_valid, tok_ids, 0)
        tok_masks = tl.reshape(tl.broadcast_to(blk_masks[:, None], (BK_BLKS, 4)), (BK,))

        k = tl.load(K + tok_ids[:, None] * k_stride_t + kh * D + d[None, :], mask=tok_b_valid[:, None], other=0)
        v = tl.load(V + tok_ids[:, None] * v_stride_t + kh * D + d[None, :], mask=tok_b_valid[:, None], other=0)

        scores = tl.dot(q, tl.trans(k)) * SCALE
        valid_2d = ((tok_masks[None, :] & row_qbit[:, None]) != 0) & tok_b_valid[None, :] & row_valid[:, None]
        scores = tl.where(valid_2d, scores, -float("inf"))

        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
        p = tl.exp(scores - safe_maximum[:, None])
        alpha = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - safe_maximum))
        normalizer = normalizer * alpha + tl.sum(p, 1)
        if BF16_PRODUCTS:
            product = tl.dot(p.to(v.dtype), v)
        else:
            product = tl.dot(p, v.to(tl.float32), input_precision="tf32x3")
        acc = acc * alpha[:, None] + product
        maximum = next_maximum

    # Causal incomplete tail tokens (0..3 tokens per query, packed into a single 16-token MMA tile).
    TAIL_K: tl.constexpr = 16
    tk = tl.arange(0, TAIL_K)
    tk_q = tk // 4  # 0..3
    tk_off = tk % 4  # 0..3
    tk_t = tile * BQ + tk_q
    tk_q_in_tile = (tk_q < BQ) & (tk_t < T_Q)
    safe_tk_t = tl.minimum(tk_t, T_Q - 1)
    t_start = tl.load(TAIL_STARTS + safe_tk_t, mask=tk_q_in_tile, other=0).to(tl.int64)
    t_cnt = tl.load(TAIL_COUNTS + safe_tk_t, mask=tk_q_in_tile, other=0)
    tail_tok = t_start + tk_off
    tail_tok_valid = tk_q_in_tile & (tk_off < t_cnt) & (tail_tok >= 0) & (tail_tok < T_KV)
    tail_tok_ids = tl.where(tail_tok_valid, tail_tok, 0)

    k_tail = tl.load(
        K + tail_tok_ids[:, None] * k_stride_t + kh * D + d[None, :], mask=tail_tok_valid[:, None], other=0
    )
    v_tail = tl.load(
        V + tail_tok_ids[:, None] * v_stride_t + kh * D + d[None, :], mask=tail_tok_valid[:, None], other=0
    )
    tail_scores = tl.dot(q, tl.trans(k_tail)) * SCALE
    tail_valid_2d = (q_local[:, None] == tk_q[None, :]) & tail_tok_valid[None, :] & row_valid[:, None]
    tail_scores = tl.where(tail_valid_2d, tail_scores, -float("inf"))

    next_maximum = tl.maximum(maximum, tl.max(tail_scores, 1))
    safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
    p_tail = tl.exp(tail_scores - safe_maximum[:, None])
    alpha = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - safe_maximum))
    normalizer = normalizer * alpha + tl.sum(p_tail, 1)
    if BF16_PRODUCTS:
        product_tail = tl.dot(p_tail.to(v_tail.dtype), v_tail)
    else:
        product_tail = tl.dot(p_tail, v_tail.to(tl.float32), input_precision="tf32x3")
    acc = acc * alpha[:, None] + product_tail
    maximum = next_maximum

    denom = tl.where(normalizer == 0.0, 1.0, normalizer)
    out_val = acc / denom[:, None]
    if BF16_OUT:
        out_val = out_val.to(tl.bfloat16)
    tl.store(O + q_ptrs, out_val, mask=row_valid[:, None])
    lse_ptrs = safe_t_row * HQ + kh * G + h_local
    tl.store(
        L + lse_ptrs,
        tl.where(normalizer == 0.0, -float("inf"), maximum + tl.log(denom)),
        mask=row_valid,
    )


@triton.jit
def _dq_bq_block_union_kernel(
    Q,
    K,
    V,
    UNION_BLKS,
    UNION_MASKS,
    UNION_CNT,
    TAIL_STARTS,
    TAIL_COUNTS,
    O,
    L,
    DO,
    DQ,
    DELTA,
    T_Q,
    T_KV,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BQ: tl.constexpr,
    BH: tl.constexpr,
    U_CAP: tl.constexpr,
    BK_BLKS: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    BF16_PRODUCTS: tl.constexpr,
    K_STRIDE_T: tl.constexpr,
    V_STRIDE_T: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    kh = tl.program_id(1).to(tl.int64)
    k_stride_t = HK * D if K_STRIDE_T == 0 else K_STRIDE_T
    v_stride_t = HK * D if V_STRIDE_T == 0 else V_STRIDE_T

    row_idx = tl.arange(0, BH)
    q_local = row_idx // G
    h_local = row_idx % G
    t_row = tile * BQ + q_local
    row_valid = t_row < T_Q
    safe_t_row = tl.minimum(t_row, T_Q - 1)
    row_qbit = (1 << q_local).to(tl.uint8)

    d = tl.arange(0, D)
    q_ptrs = (safe_t_row[:, None] * HQ + kh * G + h_local[:, None]) * D + d[None, :]
    lse_ptrs = safe_t_row * HQ + kh * G + h_local

    q = tl.load(Q + q_ptrs, mask=row_valid[:, None], other=0)
    do = tl.load(DO + q_ptrs, mask=row_valid[:, None], other=0)
    out = tl.load(O + q_ptrs, mask=row_valid[:, None], other=0)
    lse = tl.load(L + lse_ptrs, mask=row_valid, other=-float("inf"))
    delta = tl.sum(do.to(tl.float32) * out.to(tl.float32), 1)
    tl.store(DELTA + lse_ptrs, delta, mask=row_valid)

    safe_lse = tl.where(lse == -float("inf"), 0.0, lse)
    lse_finite = lse != -float("inf")
    dq = tl.zeros((BH, D), tl.float32)

    u_cnt = tl.load(UNION_CNT + tile)
    u_base = tile * U_CAP
    b_offs = tl.arange(0, BK_BLKS)
    sub_offs = tl.arange(0, 4)

    for start in range(0, u_cnt, BK_BLKS):
        idx = start + b_offs
        b_valid = idx < u_cnt
        blk_starts = tl.load(UNION_BLKS + u_base + idx, mask=b_valid, other=0).to(tl.int64)
        blk_masks = tl.load(UNION_MASKS + u_base + idx, mask=b_valid, other=0)

        tok_ids = tl.reshape(blk_starts[:, None] + sub_offs[None, :], (BK,))
        tok_b_valid = tl.reshape(tl.broadcast_to(b_valid[:, None], (BK_BLKS, 4)), (BK,))
        tok_b_valid = tok_b_valid & (tok_ids >= 0) & (tok_ids < T_KV)
        tok_ids = tl.where(tok_b_valid, tok_ids, 0)
        tok_masks = tl.reshape(tl.broadcast_to(blk_masks[:, None], (BK_BLKS, 4)), (BK,))

        k = tl.load(K + tok_ids[:, None] * k_stride_t + kh * D + d[None, :], mask=tok_b_valid[:, None], other=0)
        v = tl.load(V + tok_ids[:, None] * v_stride_t + kh * D + d[None, :], mask=tok_b_valid[:, None], other=0)

        scores = tl.dot(q, tl.trans(k)) * SCALE
        p = tl.exp(scores - safe_lse[:, None])
        active_2d = (
            ((tok_masks[None, :] & row_qbit[:, None]) != 0)
            & tok_b_valid[None, :]
            & row_valid[:, None]
            & lse_finite[:, None]
        )
        p = tl.where(active_2d, p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        if BF16_PRODUCTS:
            dq += tl.dot(ds.to(k.dtype), k)
        else:
            dq += tl.dot(ds, k.to(tl.float32), input_precision="tf32x3")

    # Causal incomplete tail tokens (0..3 per query, packed into a single 16-token MMA tile).
    TAIL_K: tl.constexpr = 16
    tk = tl.arange(0, TAIL_K)
    tk_q = tk // 4
    tk_off = tk % 4
    tk_t = tile * BQ + tk_q
    tk_q_in_tile = (tk_q < BQ) & (tk_t < T_Q)
    safe_tk_t = tl.minimum(tk_t, T_Q - 1)
    t_start = tl.load(TAIL_STARTS + safe_tk_t, mask=tk_q_in_tile, other=0).to(tl.int64)
    t_cnt = tl.load(TAIL_COUNTS + safe_tk_t, mask=tk_q_in_tile, other=0)
    tail_tok = t_start + tk_off
    tail_tok_valid = tk_q_in_tile & (tk_off < t_cnt) & (tail_tok >= 0) & (tail_tok < T_KV)
    tail_tok_ids = tl.where(tail_tok_valid, tail_tok, 0)

    k_tail = tl.load(
        K + tail_tok_ids[:, None] * k_stride_t + kh * D + d[None, :], mask=tail_tok_valid[:, None], other=0
    )
    v_tail = tl.load(
        V + tail_tok_ids[:, None] * v_stride_t + kh * D + d[None, :], mask=tail_tok_valid[:, None], other=0
    )
    tail_scores = tl.dot(q, tl.trans(k_tail)) * SCALE
    p_tail = tl.exp(tail_scores - safe_lse[:, None])
    tail_active_2d = (
        (q_local[:, None] == tk_q[None, :]) & tail_tok_valid[None, :] & row_valid[:, None] & lse_finite[:, None]
    )
    p_tail = tl.where(tail_active_2d, p_tail, 0.0)
    dp_tail = tl.dot(do, tl.trans(v_tail))
    ds_tail = p_tail * (dp_tail - delta[:, None]) * SCALE
    if BF16_PRODUCTS:
        dq += tl.dot(ds_tail.to(k_tail.dtype), k_tail)
    else:
        dq += tl.dot(ds_tail, k_tail.to(tl.float32), input_precision="tf32x3")

    tl.store(DQ + q_ptrs, dq, mask=row_valid[:, None])


def _expand_token_indices_from_blocks(
    selected_ids: torch.Tensor,
    doc_starts: torch.Tensor,
    tail_starts: torch.Tensor,
    tail_counts: torch.Tensor,
    compress_ratio: int,
) -> torch.Tensor:
    """Reconstruct exact canonical sorted token indices `[T_q, S_blk*4 + 3]`
    matching `routes.token_routes` for `csr_grouped_backward`."""
    ids = selected_ids.sort(dim=-1).values
    offsets = torch.arange(compress_ratio, device=ids.device, dtype=torch.int32)
    selected = doc_starts[:, None, None] + ids[:, :, None] * compress_ratio + offsets
    selected = selected.masked_fill(ids[:, :, None] < 0, -1).flatten(-2)
    tail_offsets = torch.arange(compress_ratio - 1, device=ids.device, dtype=torch.int32)
    tail = (tail_starts[:, None] + tail_offsets[None, :]).masked_fill(
        tail_offsets[None, :] >= tail_counts[:, None], -1
    )
    return torch.cat((selected, tail), dim=-1).contiguous()


@triton.jit
def _block_kv_tile_csr_pass_kernel(
    SELECTED_IDS,  # [T_q, S_BLK] int32
    DOC_STARTS,  # [T_q] int32 (all divisible by 4)
    TAIL_STARTS,  # [T_q] int32 (all divisible by 4)
    TAIL_COUNTS,  # [T_q] int32 (0..3)
    TILE_COUNTS,  # [n_tiles] int32
    WRITE_PTRS,  # [n_tiles] int64
    ENTRY_QUERY,  # [e_cap] int32
    ENTRY_MASK,  # [e_cap] int32
    T_KV,
    S_BLK: tl.constexpr,
    IS_SCATTER: tl.constexpr,
):
    """Build 32-token KV-tile inverted CSR directly from 4-aligned
    4-token blocks without expanding `[T_q, 2051]` token indices."""
    row = tl.program_id(0).to(tl.int64)
    row_i32 = row.to(tl.int32)
    s_idx = tl.arange(0, S_BLK)

    doc_start = tl.load(DOC_STARTS + row)
    ids = tl.load(SELECTED_IDS + row * S_BLK + s_idx)
    blk = doc_start + ids * 4
    valid = (ids >= 0) & (blk >= 0) & (blk < T_KV)

    TILE_SHIFT: tl.constexpr = 5
    SUB_BITS: tl.constexpr = 3
    SUB_MASK: tl.constexpr = (1 << SUB_BITS) - 1
    TILE_MASK: tl.constexpr = (1 << TILE_SHIFT) - 1
    sentinel: tl.constexpr = (1 << (31 - SUB_BITS)) - 1

    tile_raw = tl.where(valid, blk >> TILE_SHIFT, sentinel)
    sub_raw = tl.where(valid, (blk & TILE_MASK) >> 2, 0)
    packed = ((tile_raw << SUB_BITS) | sub_raw).to(tl.int32)
    sorted_p = tl.sort(packed)

    tile = sorted_p >> SUB_BITS
    sub = sorted_p & SUB_MASK
    s_valid = tile < sentinel

    t_start = tl.load(TAIL_STARTS + row)
    t_cnt = tl.load(TAIL_COUNTS + row)
    has_tail = (t_cnt > 0) & (t_start >= 0) & (t_start < T_KV)
    t_tile = t_start >> TILE_SHIFT
    matches_tail = s_valid & (tile == t_tile)
    any_match = tl.sum(matches_tail.to(tl.int32), axis=0) > 0

    zero_u = tl.full((S_BLK,), 0, tl.uint32)
    f_u = tl.full((S_BLK,), 0xF, tl.uint32)
    mask_u = tl.where(s_valid, f_u << (sub * 4).to(tl.uint32), zero_u)
    t_shift = (t_start & TILE_MASK).to(tl.uint32)
    t_mask = ((1 << t_cnt) - 1).to(tl.uint32) << t_shift
    mask_u = tl.where(has_tail & matches_tail, mask_u | t_mask, mask_u)

    _, fwd_mask = tl.associative_scan((tile, mask_u), axis=0, combine_fn=_dedup_or_combine, reverse=False)
    ones = tl.full((S_BLK,), 1, tl.int32)
    _, rev_cnt = tl.associative_scan((tile, ones), axis=0, combine_fn=_dedup_cnt_combine, reverse=True)
    is_last = s_valid & (rev_cnt == 1)

    safe_tile = tl.where(is_last, tile, 0).to(tl.int64)
    if IS_SCATTER:
        ones_i64 = tl.full((S_BLK,), 1, tl.int64)
        slot = tl.atomic_add(WRITE_PTRS + safe_tile, ones_i64, mask=is_last, sem="relaxed")
        tl.store(ENTRY_QUERY + slot, row_i32, mask=is_last)
        tl.store(ENTRY_MASK + slot, fwd_mask.to(tl.int32, bitcast=True), mask=is_last)
        if has_tail & (~any_match):
            one_i64 = tl.full((), 1, tl.int64)
            t_slot = tl.atomic_add(WRITE_PTRS + t_tile.to(tl.int64), one_i64, sem="relaxed")
            tl.store(ENTRY_QUERY + t_slot, row_i32)
            tl.store(ENTRY_MASK + t_slot, t_mask.to(tl.int32, bitcast=True))
    else:
        tl.atomic_add(TILE_COUNTS + safe_tile, 1, mask=is_last, sem="relaxed")
        if has_tail & (~any_match):
            tl.atomic_add(TILE_COUNTS + t_tile.to(tl.int64), 1, sem="relaxed")


def build_block_kv_tile_csr(
    selected_ids: torch.Tensor,
    doc_starts: torch.Tensor,
    tail_starts: torch.Tensor,
    tail_counts: torch.Tensor,
    num_kv_tokens: int,
) -> grouped_csr_bwd.TokenKVTileCSR:
    """Build 32-token KV-tile CSR directly from aligned blocks without host synchronization."""
    t_q, s_blk = selected_ids.shape
    device = selected_ids.device
    n_tiles = max(1, triton.cdiv(num_kv_tokens, grouped_csr_bwd.TILE_KV))
    if t_q == 0 or s_blk == 0:
        return grouped_csr_bwd.TokenKVTileCSR(
            torch.zeros(n_tiles + 1, dtype=torch.int64, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            n_tiles,
        )

    tile_counts = torch.zeros(n_tiles, dtype=torch.int32, device=device)
    dummy_i64 = torch.empty(1, dtype=torch.int64, device=device)
    dummy_i32 = tile_counts
    _block_kv_tile_csr_pass_kernel[(t_q,)](
        selected_ids,
        doc_starts,
        tail_starts,
        tail_counts,
        tile_counts,
        dummy_i64,
        dummy_i32,
        dummy_i32,
        num_kv_tokens,
        S_BLK=s_blk,
        IS_SCATTER=False,
        num_warps=4,
    )
    tile_offsets = torch.empty(n_tiles + 1, dtype=torch.int64, device=device)
    tile_offsets[:1].zero_()
    torch.cumsum(tile_counts.to(torch.int64), dim=0, out=tile_offsets[1:])

    write_ptrs = tile_offsets[:-1].clone()
    e_cap = t_q * (s_blk + 1)
    entry_query = torch.empty(e_cap, dtype=torch.int32, device=device)
    entry_mask = torch.empty(e_cap, dtype=torch.int32, device=device)
    _block_kv_tile_csr_pass_kernel[(t_q,)](
        selected_ids,
        doc_starts,
        tail_starts,
        tail_counts,
        tile_counts,
        write_ptrs,
        entry_query,
        entry_mask,
        num_kv_tokens,
        S_BLK=s_blk,
        IS_SCATTER=True,
        num_warps=4,
    )
    return grouped_csr_bwd.TokenKVTileCSR(tile_offsets, entry_query, entry_mask, n_tiles)


class _GroupedBQ(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        selected_ids: torch.Tensor,
        doc_starts: torch.Tensor,
        tail_starts: torch.Tensor,
        tail_counts: torch.Tensor,
        scale: float,
        bq: int,
        bf16_products: bool,
        compress_ratio: int,
        bounds_aligned_4: bool,
        replay_owner: object | None,
    ) -> torch.Tensor:
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert bq == 2 and compress_ratio == 4
        q = q.contiguous()
        selected_ids = selected_ids.contiguous()
        doc_starts = doc_starts.contiguous()
        tail_starts = tail_starts.contiguous()
        tail_counts = tail_counts.contiguous()
        k, k_stride_t = _prepare_kv(k)
        v, v_stride_t = _prepare_kv(v)

        t_q, hq, d = q.shape
        hk = k.shape[1]
        g = hq // hk
        assert hq % hk == 0 and d == 256 and bq * g in (16, 32, 64)
        s_blk = selected_ids.shape[1]
        assert s_blk > 0 and (s_blk & (s_blk - 1)) == 0, f"S_blk must be power of 2, got {s_blk}"

        backward_block_k = Envs.RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K
        if backward_block_k not in (16, 32, 64):
            raise ValueError(
                f"BQ=2 dQ only supports backward_block_k in (16, 32, 64) to fit shared memory, got {backward_block_k}"
            )
        backward_warps = Envs.RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS
        if backward_warps not in (4, 8, 16):
            raise ValueError("Grouped QSA backward warps must be 4, 8 or 16")
        backward_stages = Envs.RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES
        if backward_stages not in (1, 2, 3):
            raise ValueError("Grouped QSA backward stages must be 1, 2 or 3")

        if t_q == 0:
            out = q.new_empty(q.shape)
            lse = q.new_empty((0, hq), dtype=torch.float32)
            ctx.save_for_backward(q, k, v, selected_ids, doc_starts, tail_starts, tail_counts, out, lse)
            ctx.scale = scale
            ctx.bq = bq
            ctx.bf16_products = bf16_products
            ctx.compress_ratio = compress_ratio
            ctx.bounds_aligned_4 = bounds_aligned_4
            ctx.k_stride_t = k_stride_t
            ctx.v_stride_t = v_stride_t
            ctx.backward_block_k = backward_block_k
            ctx.backward_warps = backward_warps
            ctx.backward_stages = backward_stages
            return out

        bf16_out = bool(bf16_products)

        def _run_bq_forward() -> tuple[torch.Tensor, torch.Tensor]:
            n_tiles = (t_q + bq - 1) // bq
            u_cap = bq * s_blk

            union_blks = torch.empty((n_tiles, u_cap), device=q.device, dtype=torch.int32)
            union_masks = torch.empty((n_tiles, u_cap), device=q.device, dtype=torch.uint8)
            union_cnt = torch.empty((n_tiles,), device=q.device, dtype=torch.int32)

            _build_bq_block_union_kernel[(n_tiles,)](
                selected_ids,
                doc_starts,
                union_blks,
                union_masks,
                union_cnt,
                t_q,
                k.shape[0],
                S_BLK=s_blk,
                RATIO=compress_ratio,
                BQ=bq,
                U_CAP=u_cap,
                num_warps=4,
            )

            fwd_block_k, fwd_warps = 32, 4
            fwd_stages = 2 if grouped_csr_bwd._is_hopper_sm90(q.device) else 3
            fwd_out = torch.empty(q.shape, device=q.device, dtype=q.dtype if bf16_out else torch.float32)
            fwd_lse = torch.empty((t_q, hq), device=q.device, dtype=torch.float32)

            global _BQ_FWD_LOGGED
            if not _BQ_FWD_LOGGED:
                _BQ_FWD_LOGGED = True
                logger.info(
                    "Qwen3.8 QSA BQ=%d block-union coalesced forward active (BH=%d, BK=%d, warps=%d, stages=%d).",
                    bq,
                    bq * g,
                    fwd_block_k,
                    fwd_warps,
                    fwd_stages,
                )

            _forward_bq_block_union_kernel[(n_tiles, hk)](
                q,
                k,
                v,
                union_blks,
                union_masks,
                union_cnt,
                tail_starts,
                tail_counts,
                fwd_out,
                fwd_lse,
                t_q,
                k.shape[0],
                HQ=hq,
                HK=hk,
                D=d,
                G=g,
                BQ=bq,
                BH=bq * g,
                U_CAP=u_cap,
                BK_BLKS=fwd_block_k // 4,
                BK=fwd_block_k,
                SCALE=scale,
                BF16_PRODUCTS=bf16_products,
                K_STRIDE_T=k_stride_t,
                V_STRIDE_T=v_stride_t,
                BF16_OUT=bf16_out,
                num_warps=fwd_warps,
                num_stages=fwd_stages,
            )
            del union_blks, union_masks, union_cnt
            return fwd_out, fwd_lse

        replay_fn = None
        if Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:
            from relax.models.qwen3_8 import qsa_cp

            # Forward-compatibility guard while `qsa_cp.replay_output` is not
            # yet on main; switch to a direct call once that PR merges.
            replay_fn = getattr(qsa_cp, "replay_output", None)
        if replay_fn is not None:
            owner = replay_owner if replay_owner is not None else _GroupedBQ
            out, lse = replay_fn("grouped_attention", owner, _run_bq_forward)
        else:
            out, lse = _run_bq_forward()

        # Save compact block-level selection (63 MiB vs 252 MiB expanded token indices).
        ctx.save_for_backward(q, k, v, selected_ids, doc_starts, tail_starts, tail_counts, out, lse)
        ctx.scale = scale
        ctx.bq = bq
        ctx.bf16_products = bf16_products
        ctx.compress_ratio = compress_ratio
        ctx.bounds_aligned_4 = bounds_aligned_4
        ctx.k_stride_t = k_stride_t
        ctx.v_stride_t = v_stride_t
        ctx.backward_block_k = backward_block_k
        ctx.backward_warps = backward_warps
        ctx.backward_stages = backward_stages
        return out if bf16_out else out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        q, k, v, selected_ids, doc_starts, tail_starts, tail_counts, out, lse = ctx.saved_tensors
        t_q, hq, d = q.shape
        if t_q == 0:
            return (
                torch.zeros_like(q),
                torch.zeros_like(k),
                torch.zeros_like(v),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        hk = k.shape[1]
        g = hq // hk
        bq = ctx.bq
        s_blk = selected_ids.shape[1]
        n_tiles = (t_q + bq - 1) // bq
        u_cap = bq * s_blk

        union_blks = torch.empty((n_tiles, u_cap), device=q.device, dtype=torch.int32)
        union_masks = torch.empty((n_tiles, u_cap), device=q.device, dtype=torch.uint8)
        union_cnt = torch.empty((n_tiles,), device=q.device, dtype=torch.int32)
        _build_bq_block_union_kernel[(n_tiles,)](
            selected_ids,
            doc_starts,
            union_blks,
            union_masks,
            union_cnt,
            t_q,
            k.shape[0],
            S_BLK=s_blk,
            RATIO=ctx.compress_ratio,
            BQ=bq,
            U_CAP=u_cap,
            num_warps=4,
        )

        dq = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        delta = torch.empty((t_q, hq), dtype=torch.float32, device=q.device)
        grad_c = grad.contiguous()
        _dq_bq_block_union_kernel[(n_tiles, hk)](
            q,
            k,
            v,
            union_blks,
            union_masks,
            union_cnt,
            tail_starts,
            tail_counts,
            out,
            lse,
            grad_c,
            dq,
            delta,
            t_q,
            k.shape[0],
            HQ=hq,
            HK=hk,
            D=d,
            G=g,
            BQ=bq,
            BH=bq * g,
            U_CAP=u_cap,
            BK_BLKS=ctx.backward_block_k // 4,
            BK=ctx.backward_block_k,
            SCALE=ctx.scale,
            BF16_PRODUCTS=ctx.bf16_products,
            K_STRIDE_T=ctx.k_stride_t,
            V_STRIDE_T=ctx.v_stride_t,
            num_warps=ctx.backward_warps,
            num_stages=ctx.backward_stages,
        )
        del union_blks, union_masks, union_cnt

        if ctx.bounds_aligned_4:
            indices = selected_ids
            csr = build_block_kv_tile_csr(selected_ids, doc_starts, tail_starts, tail_counts, k.shape[0])
        else:
            indices = _expand_token_indices_from_blocks(
                selected_ids, doc_starts, tail_starts, tail_counts, ctx.compress_ratio
            )
            csr = None
        dq, dk, dv = grouped_csr_bwd.csr_grouped_backward(
            q,
            k,
            v,
            indices,
            out,
            lse,
            grad_c,
            scale=ctx.scale,
            bf16_products=ctx.bf16_products,
            split_threshold=Envs.RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD,
            num_splits=Envs.RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS,
            precomputed_dq_delta=(dq, delta),
            precomputed_csr=csr,
        )
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def attention_bq_from_selection(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selection: Any,
    query_positions: torch.Tensor,
    scale: float,
    *,
    bq: int = 2,
    bf16_products: bool = True,
    bounds_aligned_4: bool = False,
    replay_owner: object | None = None,
) -> torch.Tensor:
    """Block-union coalesced QSA attention directly from `selection` without
    expanding `[T_q, 2051]` token routes during forward."""
    t_q = q.shape[0]
    ratio = int(selection.compress_ratio)
    ids = selection.selected_ids.view(t_q, -1)
    positions = selection.positions.view(t_q).to(torch.int32)
    physical = query_positions.to(torch.int32).view(t_q)
    doc_starts = physical - positions
    tail_starts = doc_starts + (positions // ratio) * ratio
    tail_counts = (positions + 1) % ratio
    return _GroupedBQ.apply(
        q,
        k,
        v,
        ids,
        doc_starts,
        tail_starts,
        tail_counts,
        scale,
        bq,
        bf16_products,
        ratio,
        bounds_aligned_4,
        replay_owner,
    )
