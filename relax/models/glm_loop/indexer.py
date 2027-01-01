# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Sparse indexer targets from the same BF16 queries and keys used by FlashMLA."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _indexer_target(
    Query, Key, Indices, Lse, Target, scale: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, TOPK: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    out = Target + row * TOPK + col
    ids = tl.load(Indices + row * TOPK + col)
    if tl.max(ids, axis=0) < 0:
        tl.store(out, tl.full((128,), 0.0, tl.float32))
        return

    valid = ids >= 0
    heads = tl.arange(0, HEADS)
    lse = tl.load(Lse + row * HEADS + heads)
    scores = tl.zeros((HEADS, 128), tl.float32)
    for i in tl.range(0, DIM // 64):
        dims = i * 64 + tl.arange(0, 64)
        q = tl.load(Query + (row * HEADS + heads[:, None]) * DIM + dims[None, :])
        k = tl.load(Key + ids[:, None] * DIM + dims[None, :], mask=valid[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k), scores)
    # FlashMLA returns the natural log of the denominator over all selected keys.
    probs = tl.exp2((scores * scale - lse[:, None]) * 1.4426950408889634)
    tl.store(out, tl.where(valid, tl.sum(probs, axis=0), 0.0))


def indexer_target(query: Tensor, key: Tensor, indices: Tensor, lse: Tensor, scale: float) -> Tensor:
    """Sum each selected key's attention probability over all heads on this rank."""
    rows, heads, dim = query.shape
    topk = indices.size(1)
    target = torch.empty_like(indices, dtype=torch.float32)
    _indexer_target[(rows, topk // 128)](
        query.contiguous(), key.contiguous(), indices, lse, target, scale, heads, dim, topk, num_warps=4, num_stages=2
    )
    return target
