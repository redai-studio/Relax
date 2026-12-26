# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Fuse an expert's E4M3 FC1, SwiGLU and the BF16 hidden peak."""

import torch
import triton
import triton.language as tl

from . import mok_cast


@triton.jit
def _fc1(
    X,
    XS,
    W,
    WS,
    Ends,
    Hidden,
    Maxima,
    E: tl.constexpr,
    PAD: tl.constexpr,
    F: tl.constexpr,
    K: tl.constexpr,
    BINS: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BK: tl.constexpr,
):
    # Every MoK expert has its own 256-row padding. A tile therefore uses
    # only one pair of activation and weight scales, even after empty experts.
    tl.static_assert(256 % M == 0 and F % N == 0 and K % BK == 0)
    total = tl.load(Ends + E - 1)
    ids = tl.arange(0, PAD)
    limits = tl.load(Ends + ids, ids < E, other=2147483647)
    for job in range(tl.program_id(0), (total // M) * (F // N), tl.num_programs(0)):
        start = job // (F // N) * M
        expert = tl.sum((start >= limits).to(tl.int32), axis=0)
        rows = (start + tl.arange(0, M)).to(tl.int64)
        first = job % (F // N) * N
        cols = first + tl.arange(0, N)
        base = W + expert.to(tl.int64) * (2 * F * K)
        scale = tl.load(XS + expert) * tl.load(WS + expert)
        # Read a matching slice from each half of [gate, up]. One dot
        # computes both projections, reusing X and the native weight layout.
        pair = tl.arange(0, 2 * N)
        gather = (first + pair % N + pair // N * F).to(tl.int64)
        acc = tl.full((M, 2 * N), 0.0, tl.float32)
        for i in range(K // BK):
            ks = i * BK + tl.arange(0, BK)
            x = tl.load(X + rows[:, None] * K + ks[None, :])
            w = tl.load(base + gather[None, :] * K + ks[:, None])
            acc = tl.dot(x, w, acc, max_num_imprecise_acc=0)
        ag, au = tl.split(tl.permute(tl.reshape(acc, (M, 2, N)), (0, 2, 1)))
        # Match the unfused BF16 projection before FP32 SwiGLU. Only recompute
        # needs the rounded gate and up tensors for the subsequent backward.
        g = (ag * scale).to(tl.bfloat16)
        u = (au * scale).to(tl.bfloat16)
        gate = g.to(tl.float32)
        silu = gate * tl.sigmoid(gate)
        h = (silu * u.to(tl.float32)).to(tl.bfloat16)
        tl.store(Hidden + rows[:, None] * F + cols[None, :], h)
        # A single tile reduction avoids nested TMEM slice layouts in Triton.
        peak = tl.max(tl.abs(h.to(tl.float32)))
        tl.atomic_max(Maxima + expert * BINS + job % BINS, peak, sem="relaxed")


def project(
    x: torch.Tensor,
    xs: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute E4M3 hidden activations for the forward pass without retaining
    gate/up."""
    e, width, k = w.shape
    if (
        x.ndim != 2
        or x.size(1) != k
        or k % 128
        or width % 256
        or ends.numel() != e
        or xs.numel() != e
        or ws.numel() != e
        or x.dtype != torch.float8_e4m3fn
        or w.dtype != torch.float8_e4m3fn
        or not all(t.device == ends.device and t.is_contiguous() for t in (x, w, xs, ws))
    ):
        raise ValueError("Expected aligned E4M3 MoK FC1 operands and per-expert inverse scales")
    rows, f = x.size(0), width // 2
    hidden, maxima, grid = mok_cast._stage(ends, rows, f)
    # A 128 x 128 output tile covers 64 matching gate/up columns. Eight
    # warps keep the live FP32 accumulators and SwiGLU temporaries in registers.
    _fc1[(torch.cuda.get_device_properties(x.device).multi_processor_count * 4,)](
        x,
        xs,
        w,
        ws,
        ends,
        hidden,
        maxima,
        E=e,
        PAD=triton.next_power_of_2(e),
        F=f,
        K=k,
        BINS=mok_cast._BINS,
        M=128,
        N=64,
        BK=128,
        num_warps=8,
        num_stages=3,
    )
    return mok_cast._quantize(hidden, ends, maxima, grid, False)
