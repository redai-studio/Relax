# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""HY4 frozen index scores.

Keep native BF16 operands and FP32 accumulation.
"""

from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _index(
    Q, K, W, OUT, N, M, BM: tl.constexpr, BN: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, REUSE: tl.constexpr
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, DIM)
    row = tl.program_id(0) * BM * HEADS + tl.arange(0, BM * HEADS)
    q = tl.load(Q + row[:, None] * DIM + d[None, :], row[:, None] < M * HEADS, 0.0)
    w = tl.load(W + i[:, None] * HEADS + h[None, :], i[:, None] < M, 0.0)
    # Keep the native dot and head reduction independent for each 128-column tile.
    # On odd tile counts the final second load and store are fully masked.
    for tile in tl.range(REUSE, num_stages=2):
        j = (tl.program_id(1) * REUSE + tile) * BN + tl.arange(0, BN)
        k = tl.load(K + j[:, None] * DIM + d[None, :], j[:, None] < N, 0.0)
        dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        z = tl.reshape(tl.maximum(dots, 0.0), (BM, HEADS, BN))
        s = tl.sum(z * w[:, :, None], 1)
        tl.store(OUT + i[:, None] * N + j[None, :], s, (i[:, None] < M) & (j[None, :] < N))


@triton.jit
def _mark_refine_tiles(S, LO, HI, LIMITS, QUEUE, COUNT, N, GROUP: tl.constexpr):
    row = tl.program_id(1)
    base = tl.program_id(0) * GROUP
    j = base * 128 + tl.arange(0, GROUP * 128)
    n = tl.load(LIMITS + row)
    lo = tl.load(LO + row)
    hi = tl.load(HI + row)
    val = tl.load(S + row * N + j, j < n, -float("inf"))
    near = (val >= lo) & (val <= hi) & (j < n)
    hit = tl.max(tl.reshape(near.to(tl.int32), (GROUP, 128)), 1)
    size = tl.sum(hit, 0)
    if size > 0:
        # Reserve once per nonempty group. Each 128-column strip owns at most
        # one entry. The supported width bounds the strip id to eleven bits.
        offset = tl.atomic_add(COUNT, size, sem="relaxed")
        slot = offset + tl.cumsum(hit, 0) - 1
        tile = base + tl.arange(0, GROUP)
        tl.store(QUEUE + slot, (row << 11) | tile, hit != 0)


@triton.jit
def _refine_strip(
    row, tile, Q, K, W, S, LO, HI, LIMITS, N, BLOCK: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr
):
    j = tile * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(LIMITS + row)
    lo = tl.load(LO + row)
    hi = tl.load(HI + row)
    val = tl.load(S + row * N + j, j < n, -float("inf"))
    near = (val >= lo) & (val <= hi) & (j < n)
    # One CTA scans a strip of closed groups. Only replay the subtiles
    # containing values close enough to change membership at the cutoff.
    while tl.sum(near.to(tl.int32), 0) > 0:
        start = tl.min(tl.where(near, j, N), 0)
        col = start + tl.arange(0, 8)
        h = tl.arange(0, HEADS)
        acc = tl.full((8, HEADS), 0.0, tl.float32)
        for l in tl.static_range(DIM):
            a = tl.load(Q + row * HEADS * DIM + h * DIM + l).to(tl.float32)
            b = tl.load(K + col * DIM + l, col < n, 0.0).to(tl.float32)
            acc = tl.fma(b[:, None], a[None, :], acc)
        z = tl.maximum(acc, 0.0)
        out = tl.full((8,), 0.0, tl.float32)
        for r in tl.static_range(HEADS):
            coef = tl.load(W + row * HEADS + r)
            head = tl.sum(tl.where(h[None, :] == r, z, 0.0), 1)
            out = tl.fma(coef, head, out)
        stop = (tile + 1) * BLOCK
        tl.store(S + row * N + col, out, (col < stop) & (col < n))
        near = near & (j >= start + 8)


@triton.jit
def _refine(Q, K, W, S, LO, HI, LIMITS, N, QUEUE, COUNT):
    if QUEUE is None:
        _refine_strip(tl.program_id(0), tl.program_id(1), Q, K, W, S, LO, HI, LIMITS, N, 128, 16, 128)
    else:
        for i in tl.range(tl.program_id(0), tl.load(COUNT), tl.num_programs(0), num_stages=1):
            key = tl.load(QUEUE + i)
            _refine_strip(key >> 11, key & 2047, Q, K, W, S, LO, HI, LIMITS, N, 128, 16, 128)


@triton.jit
def _lower_bound(S, FIRST, LOWER, N):
    row = tl.program_id(0)
    i = tl.arange(0, 512)
    col = tl.load(FIRST + row * 511 + i, i < 511, 0)
    values = tl.load(S + row * N + col, i < 511, float("inf"))
    tl.store(LOWER + row, tl.min(values, 0))


@triton.jit
def _count_blocks(S, VISIBLE, LOWER, COUNTS, N, BLOCK: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    j = block * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(VISIBLE + row)
    lower = tl.load(LOWER + row)
    values = tl.load(S + row * N + j, j < n, -float("inf"))
    keep = (j < n) & (values >= lower)
    # A NaN anywhere in the prefix invalidates the lower-bound argument.
    # A sentinel above BLOCK distinguishes an invalid block from a large tie.
    count = tl.sum(tl.where(values != values, BLOCK + 1, keep.to(tl.int32)), 0)
    tl.store(COUNTS + row * tl.num_programs(1) + block, count)


@triton.jit
def _prefix(COUNTS, VISIBLE, LENGTHS, COMPACT, BLOCKS, PAD: tl.constexpr, BLOCK: tl.constexpr, CAP: tl.constexpr):
    row = tl.program_id(0)
    b = tl.arange(0, PAD)
    ptr = COUNTS + row * BLOCKS + b
    counts = tl.load(ptr, b < BLOCKS, 0)
    end = tl.cumsum(counts, 0)
    total = tl.sum(counts, 0)
    tl.store(ptr, end, b < BLOCKS)
    n = tl.load(VISIBLE + row)
    invalid = tl.max(counts, 0) > BLOCK
    compact = (n >= 511) & (total >= 511) & (total <= CAP) & ~invalid
    tl.store(COMPACT + row, compact.to(tl.int32))
    tl.store(LENGTHS + row, tl.where(compact, total, tl.maximum(n, 511)))


@triton.jit
def _pack(S, LOWER, COUNTS, COMPACT, LENGTHS, PACKED, COLS, N, BLOCK: tl.constexpr, CAP: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    j = block * BLOCK + tl.arange(0, BLOCK)
    base = row * N
    if tl.load(COMPACT + row) != 0:
        ptr = COUNTS + row * tl.num_programs(1) + block
        start = tl.load(ptr - 1, block > 0, 0)
        end = tl.load(ptr)
        if start < end:
            values = tl.load(S + base + j, j < N, -float("inf"))
            lower = tl.load(LOWER + row)
            # Only the first end-start hits are visible in this block.
            keep = (j < N) & (values >= lower)
            slot = start + tl.cumsum(keep.to(tl.int32), 0) - 1
            write = keep & (slot < end)
            tl.store(COLS + row * CAP + slot, j, write)
            tl.store(PACKED + base + slot, tl.where(values == 0.0, 0.0, values), write)
    else:
        # Preserve the full native prefix on overflow and on short rows.
        valid = j < tl.load(LENGTHS + row)
        values = tl.load(S + base + j, valid, 0.0)
        tl.store(PACKED + base + j, tl.where(values == 0.0, 0.0, values), valid)


@triton.jit
def _restore_columns(IDS, COLS, COMPACT, CAP: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(COMPACT + row) != 0:
        i = tl.arange(0, 512)
        ptr = IDS + row * 511 + i
        slot = tl.load(ptr, i < 511, 0)
        tl.store(ptr, tl.load(COLS + row * CAP + slot), i < 511)


def _compact_second_topk(scores: Tensor, first: Tensor, visible: Tensor, select: Callable) -> Tensor:
    # The original 511 winners still witness 511 refined values >= lower.
    # Include every tie, preserving column order for FlashInfer's tie_break=1.
    m, n = scores.shape
    block = 1024
    blocks = triton.cdiv(n, block)
    lower = scores.new_empty(m)
    counts = visible.new_empty((m, blocks))
    lengths = torch.empty_like(visible)
    compact = torch.empty_like(visible)
    cols = visible.new_empty((m, 1024))
    # Reuse the native second signed-zero normalization budget. FlashInfer
    # reads only lengths[row] entries at the original full-width stride.
    packed = torch.empty_like(scores)
    _lower_bound[(m,)](scores, first, lower, n)
    _count_blocks[(m, blocks)](scores, visible, lower, counts, n, block)
    pad = triton.next_power_of_2(blocks)
    _prefix[(m,)](counts, visible, lengths, compact, blocks, pad, block, 1024)
    _pack[(m, blocks)](scores, lower, counts, compact, lengths, packed, cols, n, block, 1024)
    ids = select(packed, torch.zeros_like(visible), lengths, 511, deterministic=True, tie_break=1)
    _restore_columns[(m,)](ids, cols, compact, 1024)
    return ids


def _refined(
    q: Tensor, k: Tensor, w: Tensor, visible: Tensor, maxnorm: Tensor, topk: int, select: Callable
) -> tuple[Tensor, Tensor]:
    """BF16 tensor cores for scoring, FP32 ordered replay at the selection
    boundary."""
    q, k, w = q.contiguous(), k.contiguous(), w.contiguous()
    m, n = len(q), len(k)
    if q.shape[1:] != (16, 128) or k.size(-1) != 128:
        raise ValueError("Expected HY4 index geometry")
    s = torch.empty((m, n), device=q.device, dtype=torch.float32)
    tiles = triton.cdiv(n, 128)
    reuse = 2 if tiles >= 960 else 1
    _index[(triton.cdiv(m, 8), triton.cdiv(tiles, reuse))](q, k, w, s, n, m, 8, 128, 16, 128, reuse, num_warps=4)
    ids = select(s + 0.0, torch.zeros_like(visible), visible.clamp_min(topk), topk, deterministic=True, tie_break=1)
    cutoff = s.gather(1, ids.long()).amin(1)
    # Scale the threshold band by an upper bound on the absolute weighted
    # dot products. Replay the original FP32 FMA sequence inside the band.
    err = (q.float().norm(dim=-1) * w.abs()).sum(1) * maxnorm * (2.0**-13)
    lo, hi = cutoff - err, cutoff + err
    jobs, count = None, None
    grid = (m, tiles)
    if tiles <= 2048 and m * tiles >= 131072:
        jobs, count = visible.new_empty(m * tiles), visible.new_zeros(1)
        _mark_refine_tiles[(triton.cdiv(tiles, 4), m)](s, lo, hi, visible, jobs, count, n, 4, num_warps=1)
        grid = (4096,)
    _refine[grid](q, k, w, s, lo, hi, visible, n, jobs, count, num_warps=1)
    return s, ids


def corrected_scores(q, k, w, visible, maxnorm, topk, select):
    return _refined(q, k, w, visible, maxnorm, topk, select)[0]


def select_refined(q, k, w, visible, maxnorm, select):
    scores, first = _refined(q, k, w, visible, maxnorm, 511, select)
    return scores, _compact_second_topk(scores, first, visible, select)
