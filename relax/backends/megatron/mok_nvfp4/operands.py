# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Expose the two physical TE operands to a native MoK NVFP4 tensor-core
tile."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Operand:
    packed: torch.Tensor
    block_scales: torch.Tensor
    amax: torch.Tensor


def block_scales(
    source: torch.Tensor,
    rows: int,
    logical_k: int,
    *,
    swizzled: bool,
) -> torch.Tensor:
    """Map TE's padded [row,K/16] E4M3 bytes to 512-byte tensor-core scale
    tiles."""
    row_tiles = (rows + 127) // 128
    k_tiles = (logical_k + 63) // 64
    shape = (row_tiles, k_tiles, 32, 16)
    if not source.is_contiguous() or source.element_size() != 1 or source.numel() != row_tiles * k_tiles * 512:
        raise ValueError(f"Unexpected scale storage for NVFP4 [{rows}, {logical_k}]")
    raw = source.view(torch.uint8)
    if swizzled:
        return raw.view(shape)
    if tuple(raw.shape) != (row_tiles * 128, k_tiles * 4):
        raise ValueError(f"Expected padded row-major TE scales, got {tuple(raw.shape)}")
    out = torch.empty(shape, dtype=torch.uint8, device=source.device)
    src_tiles = raw.view(row_tiles, 4, 32, k_tiles, 4).permute(0, 3, 2, 1, 4)
    out.view(row_tiles, k_tiles, 32, 4, 4).copy_(src_tiles)
    return out


def from_te(tensor: torch.Tensor, *, columnwise: bool) -> Operand:
    """Alias E2M1 bytes, swizzled scale views and FP32 amax for one update."""
    if tensor.ndim != 2 or tensor._row_scaled_nvfp4 or tensor._nvfp4_use_4over6:
        raise ValueError("MoK requires a standard two-dimensional NVFP4 operand")
    rows, k = tuple(reversed(tensor.shape)) if columnwise else tuple(tensor.shape)
    name = "columnwise" if columnwise else "rowwise"
    payload = getattr(tensor, f"_{name}_data")
    scale = getattr(tensor, f"_{name}_scale_inv")
    amax = getattr(tensor, f"_amax_{name}")
    if payload is None or scale is None or amax is None:
        raise ValueError(f"TE has no complete {name} operand")
    if payload.dtype != torch.uint8 or not payload.is_contiguous() or payload.shape != (rows, k // 2):
        raise ValueError(f"Unexpected physical {name} NVFP4 payload shape or dtype")
    if k % 16 or amax.numel() != 1 or amax.dtype != torch.float32 or amax.device != payload.device:
        raise ValueError("MoK expects block-16 NVFP4 and one FP32 amax per expert and direction")
    scales = block_scales(
        scale,
        rows,
        k,
        swizzled=tensor._with_gemm_swizzled_scales,
    )
    return Operand(payload, scales, amax)
