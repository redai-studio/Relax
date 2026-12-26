# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Current FP8 scale and inverse scale from one row of amax bins per tensor."""

import triton
import triton.language as tl


@triton.jit
def compute_scales(Maxima, Scale, Inverse, BINS: tl.constexpr, LIMIT: tl.constexpr):
    row = tl.program_id(0)
    peak = tl.max(tl.load(Maxima + row * BINS + tl.arange(0, BINS)), 0)
    one = tl.full((), 1.0, tl.float32)
    limit = tl.full((), LIMIT, tl.float32)
    factor = tl.minimum(tl.div_rn(limit, tl.where(peak == 0, limit, peak)), 3.4028234663852886e38)
    tl.store(Scale + row, factor)
    tl.store(Inverse + row, tl.div_rn(one, factor))
