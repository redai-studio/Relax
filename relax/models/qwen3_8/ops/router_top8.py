# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""One-warp Top8 for Qwen4 routing on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _top8_indices(scores, indices, EXPERTS: tl.constexpr, WIDTH: tl.constexpr, SPARSE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    x = tl.load(scores + row * EXPERTS + col, mask=col < EXPERTS, other=-float("inf"))
    x = tl.where(x != x, float("inf"), x)
    if SPARSE:
        # DeepEP receives at most eight positive entries. Dropped slots have score zero.
        positive = x > 0
        minimum = tl.min(tl.where(positive, x, float("inf")), axis=0)
        cutoff = tl.where(tl.sum(positive.to(tl.int32), axis=0) == 8, minimum, 0.0)
    else:
        remaining = x
        for _ in tl.static_range(7):
            best = tl.argmax(remaining, axis=0)
            remaining = tl.where(col == best, -float("inf"), remaining)
        cutoff = tl.max(remaining, axis=0)

    # CUDA gatherTopK emits larger scores in column order, then fills from ties.
    # Pack the two prefix counts into a single scan.
    above = (x > cutoff).to(tl.int32)
    equal = (x == cutoff).to(tl.int32)
    counts = tl.cumsum(above + (equal << 16), axis=0)
    slot = tl.where(above != 0, counts & 0xFFFF, (counts >> 16) + tl.sum(above, axis=0)) - 1
    tl.store(indices + row * 8 + slot, col, mask=(col < EXPERTS) & (x >= cutoff) & (slot < 8))


@torch.compiler.disable
def select_top8(scores: torch.Tensor, *, sorted: bool, sparse: bool) -> tuple[torch.Tensor, torch.Tensor]:
    rows, experts = scores.shape
    indices = scores.new_empty((rows, 8), dtype=torch.int64)
    _top8_indices[(rows,)](scores.contiguous(), indices, experts, triton.next_power_of_2(experts), sparse, num_warps=1)
    values = scores.gather(1, indices)
    if sorted:
        values, order = values.sort(dim=1, descending=True)
        indices = indices.gather(1, order)
    return values, indices
