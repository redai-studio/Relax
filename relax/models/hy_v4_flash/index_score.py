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
def _index(Q, K, W, OUT, N, M, BM: tl.constexpr, BN: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, DIM)
    row = tl.program_id(0) * BM * HEADS + tl.arange(0, BM * HEADS)
    q = tl.load(Q + row[:, None] * DIM + d[None, :], row[:, None] < M * HEADS, 0.0)
    k = tl.load(K + j[:, None] * DIM + d[None, :], j[:, None] < N, 0.0)
    w = tl.load(W + i[:, None] * HEADS + h[None, :], i[:, None] < M, 0.0)
    dots = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    z = tl.reshape(tl.maximum(dots, 0.0), (BM, HEADS, BN))
    s = tl.sum(z * w[:, :, None], 1)
    tl.store(OUT + i[:, None] * N + j[None, :], s, (i[:, None] < M) & (j[None, :] < N))


@triton.jit
def _refine(Q, K, W, S, LO, HI, LIMITS, N, BLOCK: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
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
        stop = (tl.program_id(1) + 1) * BLOCK
        tl.store(S + row * N + col, out, (col < stop) & (col < n))
        near = near & (j >= start + 8)


def corrected_scores(
    q: Tensor, k: Tensor, w: Tensor, visible: Tensor, maxnorm: Tensor, topk: int, select: Callable
) -> Tensor:
    """BF16 tensor cores for scoring, FP32 ordered replay at the selection
    boundary."""
    q, k, w = q.contiguous(), k.contiguous(), w.contiguous()
    m, n = len(q), len(k)
    s = torch.empty((m, n), device=q.device, dtype=torch.float32)
    _index[(triton.cdiv(m, 8), triton.cdiv(n, 128))](q, k, w, s, n, m, 8, 128, q.size(1), q.size(2), num_warps=4)
    ids = select(s + 0.0, torch.zeros_like(visible), visible.clamp_min(topk), topk, deterministic=True, tie_break=1)
    cutoff = s.gather(1, ids.long()).amin(1)
    # Scale the threshold band by an upper bound on the absolute weighted
    # dot products. Replay the original FP32 FMA sequence inside the band.
    err = (q.float().norm(dim=-1) * w.abs()).sum(1) * maxnorm * (2.0**-13)
    _refine[(m, triton.cdiv(n, 128))](
        q, k, w, s, cutoff - err, cutoff + err, visible, n, 128, q.size(1), q.size(2), num_warps=1
    )
    return s
