# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fused Triton forward and backward kernels for DeepSeek V4.1 pre-aggregate."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def is_fused_pre_aggregate_supported(hidden: torch.Tensor, pre: torch.Tensor | None, n: int) -> bool:
    """Return True when the 4-stream fused pre-aggregate kernel applies."""
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    return (
        n == 4
        and pre is not None
        and hidden.is_cuda
        and pre.is_cuda
        and hidden.device == pre.device
        and hidden.ndim == 3
        and pre.ndim == 3
        and hidden.shape[-1] > 0
        and hidden.shape[-1] % 4 == 0
        and pre.shape == (hidden.shape[0], hidden.shape[1], 4)
        and hidden.dtype in supported_dtypes
        and pre.dtype in supported_dtypes
        and _triton_available()
    )


@lru_cache(maxsize=1)
def _load_kernels() -> tuple[Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def _pre_agg_fwd_kernel(
        hidden_ptr,
        pre_ptr,
        out_ptr,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        EVEN_WIDTH: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = col < WIDTH
        base = row * (4 * WIDTH) + col
        p_base = row * 4

        p0 = tl.load(pre_ptr + p_base + 0).to(tl.float32)
        p1 = tl.load(pre_ptr + p_base + 1).to(tl.float32)
        p2 = tl.load(pre_ptr + p_base + 2).to(tl.float32)
        p3 = tl.load(pre_ptr + p_base + 3).to(tl.float32)
        if EVEN_WIDTH:
            s0 = tl.load(hidden_ptr + base + 0 * WIDTH).to(tl.float32)
            s1 = tl.load(hidden_ptr + base + 1 * WIDTH).to(tl.float32)
            s2 = tl.load(hidden_ptr + base + 2 * WIDTH).to(tl.float32)
            s3 = tl.load(hidden_ptr + base + 3 * WIDTH).to(tl.float32)
            out = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
            tl.store(out_ptr + row * WIDTH + col, out.to(out_ptr.dtype.element_ty))
        else:
            s0 = tl.load(hidden_ptr + base + 0 * WIDTH, mask=m, other=0.0).to(tl.float32)
            s1 = tl.load(hidden_ptr + base + 1 * WIDTH, mask=m, other=0.0).to(tl.float32)
            s2 = tl.load(hidden_ptr + base + 2 * WIDTH, mask=m, other=0.0).to(tl.float32)
            s3 = tl.load(hidden_ptr + base + 3 * WIDTH, mask=m, other=0.0).to(tl.float32)
            out = p0 * s0 + p1 * s1 + p2 * s2 + p3 * s3
            tl.store(out_ptr + row * WIDTH + col, out.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _pre_agg_bwd_kernel(
        hidden_ptr,
        pre_ptr,
        dy_ptr,
        dy_row_stride,
        dhidden_ptr,
        dpre_part_ptr,
        nblocks,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        EVEN_WIDTH: tl.constexpr,
        NEED_DH: tl.constexpr,
        NEED_DPRE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        bid = tl.program_id(1).to(tl.int64)
        col = bid * BLOCK + tl.arange(0, BLOCK)
        m = col < WIDTH
        base = row * (4 * WIDTH) + col
        p_base = row * 4

        if EVEN_WIDTH:
            dy = tl.load(dy_ptr + row * dy_row_stride + col).to(tl.float32)
        else:
            dy = tl.load(dy_ptr + row * dy_row_stride + col, mask=m, other=0.0).to(tl.float32)

        if NEED_DH:
            p0 = tl.load(pre_ptr + p_base + 0).to(tl.float32)
            p1 = tl.load(pre_ptr + p_base + 1).to(tl.float32)
            p2 = tl.load(pre_ptr + p_base + 2).to(tl.float32)
            p3 = tl.load(pre_ptr + p_base + 3).to(tl.float32)
            if EVEN_WIDTH:
                tl.store(dhidden_ptr + base + 0 * WIDTH, (p0 * dy).to(dhidden_ptr.dtype.element_ty))
                tl.store(dhidden_ptr + base + 1 * WIDTH, (p1 * dy).to(dhidden_ptr.dtype.element_ty))
                tl.store(dhidden_ptr + base + 2 * WIDTH, (p2 * dy).to(dhidden_ptr.dtype.element_ty))
                tl.store(dhidden_ptr + base + 3 * WIDTH, (p3 * dy).to(dhidden_ptr.dtype.element_ty))
            else:
                tl.store(dhidden_ptr + base + 0 * WIDTH, (p0 * dy).to(dhidden_ptr.dtype.element_ty), mask=m)
                tl.store(dhidden_ptr + base + 1 * WIDTH, (p1 * dy).to(dhidden_ptr.dtype.element_ty), mask=m)
                tl.store(dhidden_ptr + base + 2 * WIDTH, (p2 * dy).to(dhidden_ptr.dtype.element_ty), mask=m)
                tl.store(dhidden_ptr + base + 3 * WIDTH, (p3 * dy).to(dhidden_ptr.dtype.element_ty), mask=m)

        if NEED_DPRE:
            if EVEN_WIDTH:
                s0 = tl.load(hidden_ptr + base + 0 * WIDTH).to(tl.float32)
                s1 = tl.load(hidden_ptr + base + 1 * WIDTH).to(tl.float32)
                s2 = tl.load(hidden_ptr + base + 2 * WIDTH).to(tl.float32)
                s3 = tl.load(hidden_ptr + base + 3 * WIDTH).to(tl.float32)
            else:
                s0 = tl.load(hidden_ptr + base + 0 * WIDTH, mask=m, other=0.0).to(tl.float32)
                s1 = tl.load(hidden_ptr + base + 1 * WIDTH, mask=m, other=0.0).to(tl.float32)
                s2 = tl.load(hidden_ptr + base + 2 * WIDTH, mask=m, other=0.0).to(tl.float32)
                s3 = tl.load(hidden_ptr + base + 3 * WIDTH, mask=m, other=0.0).to(tl.float32)
            pm = (row * nblocks + bid) * 4
            tl.store(dpre_part_ptr + pm + 0, tl.sum(s0 * dy, axis=0))
            tl.store(dpre_part_ptr + pm + 1, tl.sum(s1 * dy, axis=0))
            tl.store(dpre_part_ptr + pm + 2, tl.sum(s2 * dy, axis=0))
            tl.store(dpre_part_ptr + pm + 3, tl.sum(s3 * dy, axis=0))

    return _pre_agg_fwd_kernel, _pre_agg_bwd_kernel


def _kernel_config(width: int) -> tuple[int, int, bool]:
    import triton

    block = 1024 if width >= 1024 else max(16, triton.next_power_of_2(width))
    num_warps = 8 if block >= 1024 else (4 if block >= 256 else 2)
    return block, num_warps, width % block == 0


class _PreAggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        hc = hidden if hidden.is_contiguous() else hidden.contiguous()
        pc = pre if pre.is_contiguous() else pre.contiguous()
        s, b, full_w = hc.shape
        width = full_w // 4
        rows = s * b
        out = torch.empty((s, b, width), dtype=hc.dtype, device=hc.device)
        if rows > 0 and width > 0:
            import triton

            fwd_kernel, _ = _load_kernels()
            block, nw, even_width = _kernel_config(width)
            fwd_kernel[(rows, triton.cdiv(width, block))](
                hc,
                pc,
                out,
                WIDTH=width,
                BLOCK=block,
                EVEN_WIDTH=even_width,
                num_warps=nw,
            )
        ctx.save_for_backward(hc, pc)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        hc, pc = ctx.saved_tensors
        s, b, full_w = hc.shape
        width = full_w // 4
        rows = s * b
        need_dh = bool(ctx.needs_input_grad[0])
        need_dpre = bool(ctx.needs_input_grad[1])

        if rows == 0 or width == 0:
            dhidden = torch.zeros_like(hc) if need_dh else None
            dpre = torch.zeros_like(pc) if need_dpre else None
            return dhidden, dpre

        import triton

        dy2d = dy.reshape(rows, width)
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()

        dhidden = torch.empty_like(hc) if need_dh else torch.empty((0,), dtype=hc.dtype, device=hc.device)
        block, nw, even_width = _kernel_config(width)
        nblocks = triton.cdiv(width, block)
        dpre_part = (
            torch.empty((rows, nblocks, 4), dtype=torch.float32, device=hc.device)
            if need_dpre
            else torch.empty((0,), dtype=torch.float32, device=hc.device)
        )
        _, bwd_kernel = _load_kernels()
        bwd_kernel[(rows, nblocks)](
            hc,
            pc,
            dy2d,
            dy2d.stride(0),
            dhidden,
            dpre_part,
            nblocks,
            WIDTH=width,
            BLOCK=block,
            EVEN_WIDTH=even_width,
            NEED_DH=need_dh,
            NEED_DPRE=need_dpre,
            num_warps=nw,
        )
        dpre = dpre_part.sum(dim=1).contiguous().to(pc.dtype).view_as(pc) if need_dpre else None
        return dhidden if need_dh else None, dpre


def fused_pre_aggregate(hidden: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Compute 4-stream ``v41_aggregate`` via fused Triton kernels."""
    return _PreAggregate.apply(hidden, pre)
