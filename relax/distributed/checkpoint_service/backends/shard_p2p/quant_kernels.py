# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Online quantization kernels and recipes for Shard P2P weight sync.

Supports:
- Blockwise FP8 E4M3 (``fp8_b<M>x<N>`` and ``fp8_b<M>x<N>_ue8m0``): delegates on
  CUDA to Relax's ``blockwise_cast_to_fp8_triton`` / SGLang's ``quant_weight_ue8m0``
  so every tile is bit-for-bit identical to native ``quantize_params_fp8``.
- Packed MXFP4 E2M1 (``mxfp4_g32``): fused Triton kernel matching Megatron-Bridge's
  ``quantize_mxfp4_e2m1_like_scale`` bit-for-bit with zero intermediate FP32 copies.
- Pure-PyTorch CPU fallbacks for both modes so CPU unit tests run full end-to-end
  verification without requiring CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch


FP8_E4M3_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
FP8_E4M3_MIN = -FP8_E4M3_MAX
MXFP4_E2M1_MAX = 6.0
MXFP4_BLOCK_SIZE = 32

QSRC_PREFIX = "qsrc::"


@dataclass(frozen=True, slots=True)
class QuantizedSourceRecipe:
    """Describes one virtual quantized source tensor (weight or scale) derived
    from a Megatron BF16 parameter slice on the Actor side."""

    base_param: str  # Key in Actor `source_tensors` (Megatron BF16 parameter)
    quant_mode: str  # e.g. "fp8_b128x128", "fp8_b128x128_ue8m0", "mxfp4_g32"
    part: str  # "w" (quantized weight) or "s" (scale)
    sub_id: str  # Unique sub-slice tag (e.g. "0", "gate", "up", "q")
    src_storage_offset: int  # Element offset into `base_param`
    src_rows: int  # Rows of the BF16 2D sub-matrix
    src_cols: int  # Cols of the BF16 2D sub-matrix
    src_stride: int  # Row stride (in elements) in `base_param`
    block_m: int = 128
    block_n: int = 128


def make_qsrc_key(quant_mode: str, part: str, base_param: str, sub_id: str) -> str:
    """Deterministic virtual source key grouping `(w, s)` of the same slice
    together under `pack_source_slots` sort order."""
    return f"{QSRC_PREFIX}{base_param}::{sub_id}::{quant_mode}::{part}"


def is_qsrc_key(name: str) -> bool:
    return name.startswith(QSRC_PREFIX)


def parse_fp8_quant_mode(quant_mode: str) -> tuple[int, int, bool] | None:
    """Parse ``fp8_b<M>x<N>[_ue8m0]`` into ``(block_m, block_n,
    use_ue8m0)``."""
    if not quant_mode.startswith("fp8_b"):
        return None
    rest = quant_mode[len("fp8_b") :]
    use_ue8m0 = rest.endswith("_ue8m0")
    if use_ue8m0:
        rest = rest[: -len("_ue8m0")]
    parts = rest.split("x")
    if len(parts) != 2:
        return None
    bm, bn = int(parts[0]), int(parts[1])
    if bm <= 0 or bn <= 0:
        return None
    return bm, bn, use_ue8m0


def format_fp8_quant_mode(block_m: int, block_n: int, scale_fmt: str | None) -> str:
    suffix = "_ue8m0" if scale_fmt == "ue8m0" else ""
    return f"fp8_b{block_m}x{block_n}{suffix}"


def _quantize_fp8_blockwise_cpu(
    weight: torch.Tensor, block_m: int, block_n: int, *, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU reference matching ``blockwise_cast_to_fp8_triton`` (or UE8M0
    power-of-two scales when ``use_ue8m0=True``)."""
    m, n = weight.shape
    bm_cnt = (m + block_m - 1) // block_m
    bn_cnt = (n + block_n - 1) // block_n
    pad_m = bm_cnt * block_m - m
    pad_n = bn_cnt * block_n - n
    x = weight.detach().to(torch.float32)
    if pad_m or pad_n:
        x = torch.nn.functional.pad(x, (0, pad_n, 0, pad_m), value=0.0)
    blocks = x.reshape(bm_cnt, block_m, bn_cnt, block_n).permute(0, 2, 1, 3)
    amax = blocks.abs().amax(dim=(-2, -1))
    if use_ue8m0:
        unrounded = torch.where(amax > 0, amax / FP8_E4M3_MAX, torch.ones_like(amax))
        exp = torch.ceil(torch.log2(unrounded)).clamp(min=-127.0, max=127.0)
        scales = torch.exp2(exp).to(torch.float32)
    else:
        scales = amax.clamp(min=1e-10) / FP8_E4M3_MAX
    q_blocks = (blocks * (1.0 / scales[:, :, None, None])).clamp(FP8_E4M3_MIN, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    q = q_blocks.permute(0, 2, 1, 3).reshape(bm_cnt * block_m, bn_cnt * block_n)[:m, :n].contiguous()
    return q, scales.contiguous()


def quantize_fp8_blockwise(
    weight: torch.Tensor, block_m: int = 128, block_n: int = 128, *, use_ue8m0: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D BF16/FP32 weight to blockwise FP8 E4M3 + FP32 scales."""
    if weight.ndim != 2:
        raise ValueError(f"Blockwise FP8 expects 2D weight, got {tuple(weight.shape)}")
    if not weight.is_cuda:
        return _quantize_fp8_blockwise_cpu(weight, block_m, block_n, use_ue8m0=use_ue8m0)
    if use_ue8m0:
        from relax.backends.sglang import quant_weight_ue8m0

        if quant_weight_ue8m0 is None:
            raise RuntimeError("SGLang's UE8M0 FP8 quantizer is unavailable")
        q, s = quant_weight_ue8m0(weight, weight_block_size=[block_m, block_n])
        return q.contiguous(), s.contiguous()
    from relax.backends.megatron.kernels.fp8_kernel import blockwise_cast_to_fp8_triton

    q, s = blockwise_cast_to_fp8_triton(weight, [block_m, block_n])
    return q.contiguous(), s.contiguous()


@lru_cache(maxsize=1)
def _mxfp4_triton_kernel() -> Any:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _quant_mxfp4_kernel(
        src_ptr,
        packed_ptr,
        scale_ptr,
        total_groups: tl.int64,
        GROUPS_PER_PROG: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64) * GROUPS_PER_PROG + tl.arange(0, GROUPS_PER_PROG).to(tl.int64)
        g_mask = g < total_groups
        # Load 16 even elements and 16 odd elements per 32-element group
        idx16 = tl.arange(0, 16).to(tl.int64)
        base32 = g[:, None] * 32
        x_lo = tl.load(src_ptr + base32 + idx16[None, :] * 2, mask=g_mask[:, None], other=0.0).to(tl.float32)
        x_hi = tl.load(src_ptr + base32 + idx16[None, :] * 2 + 1, mask=g_mask[:, None], other=0.0).to(tl.float32)

        amax_lo = tl.max(tl.abs(x_lo), axis=1)
        amax_hi = tl.max(tl.abs(x_hi), axis=1)
        amax = tl.maximum(amax_lo, amax_hi)

        unrounded = tl.where(amax > 0.0, tl.div_rn(amax, 6.0), 1.0)
        exp_f = tl.minimum(tl.maximum(libdevice.ceil(libdevice.log2(unrounded)), -127.0), 127.0)
        exp_i = exp_f.to(tl.int32)
        scale_bits = tl.where(exp_i == -127, 0x00400000, (exp_i + 127) << 23)
        scale_f32 = scale_bits.to(tl.float32, bitcast=True)
        scale_u8 = tl.minimum(tl.maximum(exp_i + 127, 0), 254).to(tl.uint8)

        n_lo = tl.div_rn(x_lo, scale_f32[:, None])
        m_lo = tl.abs(n_lo)
        c_lo = (
            (m_lo > 0.25).to(tl.int32)
            + (m_lo > 0.75).to(tl.int32)
            + (m_lo > 1.25).to(tl.int32)
            + (m_lo > 1.75).to(tl.int32)
            + (m_lo > 2.5).to(tl.int32)
            + (m_lo > 3.5).to(tl.int32)
            + (m_lo > 5.0).to(tl.int32)
        )
        c_lo = c_lo | tl.where(n_lo < 0.0, 8, 0)

        n_hi = tl.div_rn(x_hi, scale_f32[:, None])
        m_hi = tl.abs(n_hi)
        c_hi = (
            (m_hi > 0.25).to(tl.int32)
            + (m_hi > 0.75).to(tl.int32)
            + (m_hi > 1.25).to(tl.int32)
            + (m_hi > 1.75).to(tl.int32)
            + (m_hi > 2.5).to(tl.int32)
            + (m_hi > 3.5).to(tl.int32)
            + (m_hi > 5.0).to(tl.int32)
        )
        c_hi = c_hi | tl.where(n_hi < 0.0, 8, 0)

        packed = (c_lo | (c_hi << 4)).to(tl.uint8)
        tl.store(packed_ptr + g[:, None] * 16 + idx16[None, :], packed, mask=g_mask[:, None])
        tl.store(scale_ptr + g, scale_u8, mask=g_mask)

    return _quant_mxfp4_kernel


def _quantize_mxfp4_cpu(weight: torch.Tensor, block_size: int = MXFP4_BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference matching Megatron-Bridge's
    ``quantize_mxfp4_e2m1_like_scale`` (returns ``(packed_u8, scale_u8)``)."""
    rows, cols = weight.shape
    scale_cols = cols // block_size
    x = weight.detach().to(torch.float32).reshape(rows, scale_cols, block_size)
    amax = x.abs().amax(dim=-1)
    unrounded = torch.where(amax > 0, amax / MXFP4_E2M1_MAX, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(unrounded)).clamp(min=-127.0, max=127.0)
    scale_f32 = torch.exp2(exp)
    output_scale = (torch.log2(scale_f32).round() + 127).clamp(min=0, max=254).to(torch.uint8)
    normalized = x / scale_f32[:, :, None]
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=weight.device)
    codes = torch.bucketize(normalized.abs(), boundaries).to(torch.uint8)
    codes = (codes | ((normalized < 0).to(torch.uint8) * 8)).reshape(rows, cols)
    lo = codes[:, 0::2].to(torch.int16)
    hi = codes[:, 1::2].to(torch.int16)
    packed = (lo | (hi << 4)).to(torch.uint8)
    return packed.contiguous(), output_scale.contiguous()


def quantize_mxfp4_e2m1(
    weight: torch.Tensor,
    *,
    block_size: int = MXFP4_BLOCK_SIZE,
    packed_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a contiguous 2D BF16/FP32 weight to packed MXFP4 E2M1 + uint8
    E8M0 scales (100% bit-exact with Bridge's
    ``quantize_mxfp4_e2m1_like_scale``).

    When ``packed_out`` / ``scale_out`` are supplied, writes directly into
    those pre-allocated contiguous destination buffers (zero temporary GPU
    allocation).
    """
    if weight.ndim != 2 or weight.shape[1] % block_size != 0 or block_size != MXFP4_BLOCK_SIZE:
        raise ValueError(
            f"MXFP4 quantization requires 2D tensor with K divisible by {MXFP4_BLOCK_SIZE}, got {tuple(weight.shape)}"
        )
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if not weight.is_cuda:
        packed, scale = _quantize_mxfp4_cpu(weight, block_size=block_size)
        if packed_out is not None:
            packed_out.copy_(packed)
            packed = packed_out
        if scale_out is not None:
            scale_out.copy_(scale)
            scale = scale_out
        return packed, scale

    rows, cols = weight.shape
    scale_cols = cols // MXFP4_BLOCK_SIZE
    total_groups = rows * scale_cols
    packed = (
        packed_out
        if packed_out is not None
        else torch.empty((rows, cols // 2), dtype=torch.uint8, device=weight.device)
    )
    scale = (
        scale_out
        if scale_out is not None
        else torch.empty((rows, scale_cols), dtype=torch.uint8, device=weight.device)
    )
    groups_per_prog = 16
    grid = ((total_groups + groups_per_prog - 1) // groups_per_prog,)
    _mxfp4_triton_kernel()[grid](weight, packed, scale, total_groups, GROUPS_PER_PROG=groups_per_prog, num_warps=4)
    return packed, scale


def extract_bf16_submatrix(
    base: torch.Tensor,
    recipe: QuantizedSourceRecipe,
    *,
    device: torch.device,
    h2d_copy_fn: Any | None = None,
) -> torch.Tensor:
    """Slice ``(src_rows, src_cols)`` from ``base`` (moving to ``device`` when
    ``base`` lives on CPU) as a contiguous 2D tensor.

    When ``h2d_copy_fn`` is provided and ``base`` lives on CPU while ``device``
    is CUDA, delegates the CPU->GPU copy to ``h2d_copy_fn(cpu_sub)`` so callers
    can reuse a double-buffered pinned CPU ring + GPU scratch with zero per-
    slice GPU allocation or pageable-memory driver stalls.
    """
    flat = base.detach()
    if not flat.is_contiguous():
        flat = flat.contiguous()
    flat = flat.reshape(-1)
    if recipe.src_stride == recipe.src_cols:
        total = recipe.src_rows * recipe.src_cols
        sub = flat[recipe.src_storage_offset : recipe.src_storage_offset + total].reshape(
            recipe.src_rows, recipe.src_cols
        )
    else:
        span = (recipe.src_rows - 1) * recipe.src_stride + recipe.src_cols
        window = flat[recipe.src_storage_offset : recipe.src_storage_offset + span]
        sub = window.as_strided((recipe.src_rows, recipe.src_cols), (recipe.src_stride, 1)).contiguous()
    if sub.device != device:
        if h2d_copy_fn is not None and device.type == "cuda" and sub.device.type == "cpu":
            return h2d_copy_fn(sub)
        sub = sub.to(device=device, non_blocking=(device.type == "cuda" and sub.device.type == "cpu"))
    return sub if sub.is_contiguous() else sub.contiguous()


def materialize_quantized_pair(
    base_tensor: torch.Tensor,
    recipe: QuantizedSourceRecipe,
    *,
    device: torch.device,
    h2d_copy_fn: Any | None = None,
    packed_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one ``(base_param, sub_id)`` BF16 sub-matrix on ``device`` into
    ``(qweight, qscale)``."""
    sub = extract_bf16_submatrix(base_tensor, recipe, device=device, h2d_copy_fn=h2d_copy_fn)
    if recipe.quant_mode == "mxfp4_g32":
        return quantize_mxfp4_e2m1(sub, block_size=MXFP4_BLOCK_SIZE, packed_out=packed_out, scale_out=scale_out)
    fp8_cfg = parse_fp8_quant_mode(recipe.quant_mode)
    if fp8_cfg is not None:
        bm, bn, use_ue8m0 = fp8_cfg
        return quantize_fp8_blockwise(sub, bm, bn, use_ue8m0=use_ue8m0)
    raise ValueError(f"Unsupported Shard P2P quant_mode: {recipe.quant_mode!r}")
