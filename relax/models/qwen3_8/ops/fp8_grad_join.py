# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Isolated finite BF16 gradients only.

Join four splits during current-scaled FP8 E5M2 packing.
"""

from typing import Any

import torch
import triton
import triton.language as tl

from relax.backends.megatron.fp8.scaling import compute_scales


GDN = (5120, 3072, 24, 24)
QSA = (3072, 3072, 256, 256)
Q4_GDN = (8192, 4096, 32, 32)
# Qwen4 TP1 places two consecutive [Q, gate, K, V] groups in one token row.
Q4_QSA = (2048, 2048, 256, 256)


def group_count(sizes: tuple[int, ...]) -> int:
    return 2 if sizes == Q4_QSA else 1


@triton.jit
def _amax_part(X, SCRATCH, N, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    pos = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + pos, pos < N, other=0.0).to(tl.float32)
    mx = tl.max(tl.abs(x), 0)
    tl.atomic_max(SCRATCH + (tile % 1024), mx, sem="relaxed")


@triton.jit
def _join_part(X, SCALE, Y, N, WIDTH: tl.constexpr, OUT: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offset, offset < N, other=0.0).to(tl.float32)
    # Fixed widths are multiples of eight. No group of eight crosses a row.
    dst = (offset // WIDTH) * OUT + offset % WIDTH
    dst = tl.max_contiguous(tl.multiple_of(dst, 8), 8)
    val = x * tl.load(SCALE)
    tl.store(Y + dst, val.to(tl.float8e5), offset < N)


def join_e5m2(parts: tuple[torch.Tensor, ...], quantizer: Any) -> torch.Tensor:
    """Accept contiguous BF16 matrices with identical rows and a local amax."""
    assert len(parts) == 4
    rows = parts[0].shape[0]
    sizes = tuple(x.shape[1] for x in parts)
    assert sizes in (GDN, QSA, Q4_GDN, Q4_QSA)
    groups = group_count(sizes)
    assert rows % groups == 0
    assert all(
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.ndim == 2
        and x.shape[0] == rows
        and x.device == parts[0].device
        and not x.requires_grad
        for x in parts
    )
    assert not quantizer.with_amax_reduction and not quantizer.force_pow_2_scales and quantizer.amax_epsilon == 0
    assert rows * sum(sizes) < 2**31
    dev = parts[0].device
    data = torch.empty((rows, 1, sum(sizes)), dtype=torch.float8_e5m2, device=dev)
    # Pack by group, but expose a single TE gradient row per token.
    logical = data.view(rows // groups, 1, groups * sum(sizes))
    result = quantizer.create_tensor_from_data(logical.view(torch.uint8), fake_dtype=torch.bfloat16)
    scratch = torch.zeros(1024, device=dev, dtype=torch.float32)
    scale = torch.empty(1, device=dev, dtype=torch.float32)
    for x in parts:
        _amax_part[(triton.cdiv(x.numel(), 16384),)](x, scratch, x.numel(), BLOCK=16384, num_warps=8)
    compute_scales[(1,)](scratch, scale, result._scale_inv, BINS=1024, LIMIT=57344.0, num_warps=4)
    offset = 0
    for x, width in zip(parts, sizes, strict=True):
        _join_part[(triton.cdiv(x.numel(), 4096),)](
            x, scale, data[..., offset:], x.numel(), WIDTH=width, OUT=sum(sizes), BLOCK=4096, num_warps=4
        )
        offset += width
    return result
