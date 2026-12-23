# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DoSA interval filtering for GLM-5.3 KPool after E4M3 quantization."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dosa_coarse(Q, K, W, OUT, rows, cols, BM: tl.constexpr, BN: tl.constexpr):
    heads = tl.program_id(0) * BM + tl.arange(0, BM)
    keys = tl.program_id(1) * BN + tl.arange(0, BN)
    d = tl.arange(0, 32)
    acc = tl.full((BM, BN), 0, tl.float32)
    for offset in range(0, 128, 32):
        q = tl.load(
            Q + heads[:, None] * 128 + d[None, :] + offset,
            heads[:, None] < rows * 32,
            0,
        )
        k = tl.load(K + keys[None, :] * 128 + d[:, None] + offset, keys[None, :] < cols, 0)
        acc = tl.dot(q.to(tl.bfloat16), k.to(tl.bfloat16), acc)
    w = tl.load(W + heads, heads < rows * 32, 0)
    scores = tl.maximum(acc, 0.0) * w[:, None]
    scores = tl.sum(tl.reshape(scores, (BM // 32, 32, BN)), 1)
    r = tl.program_id(0) * (BM // 32) + tl.arange(0, BM // 32)
    tl.store(
        OUT + r[:, None] * cols + keys[None, :],
        scores,
        (r[:, None] < rows) & (keys[None, :] < cols),
    )


@triton.jit
def _dosa_candidates(SCORES, KTH, ERROR, IDS, LENGTHS, cols, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    score = tl.load(SCORES + r * cols + i, i < cols, -float("inf"))
    kth = tl.load(KTH + r)
    radius = 2.0 * tl.load(ERROR + r)
    keep = (score > -float("inf")) & (score >= kth - radius) & (score <= kth + radius)
    offsets = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(IDS + r * cols + offsets, i, keep)
    tl.store(LENGTHS + r, tl.sum(keep.to(tl.int32), 0))


@triton.jit
def _sum32(x, BN: tl.constexpr):
    # Match the FP32 reduction over 32 heads in ATen's thread_reduce_impl.
    # Four interleaved accumulators are combined from left to right.
    a, b = tl.split(tl.reshape(tl.trans(x), (BN, 16, 2)))
    s0, s2 = tl.split(tl.reshape(a, (BN, 8, 2)))
    s1, s3 = tl.split(tl.reshape(b, (BN, 8, 2)))
    return _acc(s0, BN) + _acc(s1, BN) + _acc(s2, BN) + _acc(s3, BN)


@triton.jit
def _acc(x, BN: tl.constexpr):
    a, b = tl.split(tl.reshape(x, (BN, 4, 2)))
    a0, a2 = tl.split(tl.reshape(a, (BN, 2, 2)))
    a1, a3 = tl.split(tl.reshape(b, (BN, 2, 2)))
    v0, v4 = tl.split(a0)
    v1, v5 = tl.split(a1)
    v2, v6 = tl.split(a2)
    v3, v7 = tl.split(a3)
    return v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7


@triton.jit
def _dosa_refine(Q, K, W, IDS, LENGTHS, OUT, cols, BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0)
    n = tl.load(LENGTHS + r)
    if tl.program_id(1) * BN >= n:
        return
    i = tl.program_id(1) * BN + tl.arange(0, BN)
    keys = tl.load(IDS + r * cols + i, i < n, 0)
    h = r * 32 + tl.arange(0, 32)
    d = tl.arange(0, BK)
    acc = tl.full((32, BN), 0, tl.float32)
    for off in range(0, 128, BK):
        q = tl.load(Q + h[:, None] * 128 + d[None, :] + off)
        k = tl.load(K + keys[None, :] * 128 + d[:, None] + off)
        acc = tl.dot(q, k, acc, input_precision="ieee")
    w = tl.load(W + h)
    x = tl.maximum(acc, 0.0) * w[:, None]
    y = _sum32(x, BN)
    tl.store(OUT + r * cols + keys, y, i < n)


def kpool_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
    budget: int,
) -> torch.Tensor:
    """Refine only the top-k boundary. Interior scores can change the order
    within the selected set.

    Q and K have already been quantized to E4M3 with power-of-two scales. BF16
    therefore represents both operands exactly. ReLU is 1-Lipschitz and the
    head weights can have either sign. Use the DoSA FP32 interval margin on the
    absolute weighted norm bound for the two dot products and reductions.
    """
    # TODO(agent): For longer contexts, benchmark passing E4M3 Q/K and scales to avoid full FP32 temporaries.
    # Compare on-chip BF16 dequantization with direct FP8 scoring. Keep FP32 boundary refinement,
    # recheck the error bound and verify top-k membership and tie-breaking against the target inference backend.
    rows, cols = len(q), len(k)
    q, k, weights = q.contiguous(), k.contiguous(), weights.float().contiguous()
    scores = q.new_empty((rows, cols))
    _dosa_coarse[(triton.cdiv(rows, 4), triton.cdiv(cols, 128))](q, k, weights, scores, rows, cols, 128, 128)
    scores.masked_fill_(~valid, -torch.inf)
    prod = torch.linalg.vector_norm(q, dim=-1) * weights.abs()
    error = prod.sum(-1).reshape(rows) * (torch.linalg.vector_norm(k, dim=-1).amax() * 2**-12)
    # A key and the kth threshold can each move by one error bound.
    kth = scores.topk(budget, sorted=False).values.amin(dim=-1)
    ids = torch.empty_like(scores, dtype=torch.int32)
    counts = ids.new_empty(rows)
    _dosa_candidates[(rows,)](scores, kth, error, ids, counts, cols, triton.next_power_of_2(cols))
    # Keep original columns so topk resolves ties at the cutoff on the same layout.
    _dosa_refine[(rows, triton.cdiv(cols, 64))](
        q,
        k,
        weights,
        ids,
        counts,
        scores,
        cols,
        64,
        16,
        num_warps=2,
        enable_fp_fusion=False,
    )
    return scores.unsqueeze(0)
