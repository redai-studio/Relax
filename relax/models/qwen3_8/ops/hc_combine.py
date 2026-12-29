# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025-2026 RadixArk, Inc. (miles).
# SPDX-License-Identifier: Apache-2.0
# Adapted for Relax tensor layouts and explicit FP32 rounding.
"""Gated residual write and its first-order gradients, without intermediate
streams."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice


@triton.jit
def _combine_fwd(R, Y, A, O, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mask = c < C
    y = tl.load(Y + row * C + c, mask, other=0).to(tl.float32)
    for stream in tl.static_range(N):
        offset = (row * N + stream) * C + c
        r = tl.load(R + offset, mask, other=0).to(tl.float32)
        a = tl.load(A + row * N + stream).to(tl.float32)
        tl.store(O + offset, libdevice.add_rn(r, libdevice.mul_rn(a, y)), mask)


@triton.jit
def _combine_and_rmsnorm_fwd(
    R,
    Y,
    A,
    W,
    O,
    NORM,
    RSTD,
    eps,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mask = c < C
    y = tl.load(Y + row * C + c, mask, other=0).to(tl.float32)
    for stream in tl.static_range(N):
        offset = (row * N + stream) * C + c
        r = tl.load(R + offset, mask, other=0).to(tl.float32)
        a = tl.load(A + row * N + stream).to(tl.float32)
        o_val = libdevice.add_rn(r, libdevice.mul_rn(a, y)).to(O.dtype.element_ty)
        tl.store(O + offset, o_val, mask)
        xv = tl.where(mask, o_val.to(tl.float32), 0.0)
        wv = tl.load(W + stream * C + c, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xv * xv, 0) / C + eps)
        tl.store(RSTD + row * N + stream, rstd)
        tl.store(NORM + offset, (xv * rstd * (1.0 + wv)).to(NORM.dtype.element_ty), mask=mask)


@triton.jit
def _combine_bwd(DO, Y, A, DY, DA, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    y = tl.load(Y + row * C + c, c < C, other=0).to(tl.float32)
    dy = tl.full((BLOCK,), 0, tl.float32)
    for stream in tl.static_range(N):
        grad = tl.load(DO + (row * N + stream) * C + c, c < C, other=0).to(tl.float32)
        a = tl.load(A + row * N + stream).to(tl.float32)
        dy += a * grad
        tl.store(DA + row * N + stream, tl.sum(grad * y, 0))
    tl.store(DY + row * C + c, dy, c < C)


class _Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, output: torch.Tensor, inject: torch.Tensor, n: int) -> torch.Tensor:
        r = residual.reshape(-1, residual.shape[-1]).contiguous()
        y = output.reshape(-1, output.shape[-1]).contiguous()
        a = inject.reshape(-1, n).contiguous()
        result = torch.empty_like(r)
        if r.shape[0]:
            block = triton.next_power_of_2(y.shape[-1])
            n_warps = 8 if block >= 1024 else 4
            _combine_fwd[(r.shape[0],)](
                r, y, a, result, y.shape[-1], n, block, num_warps=n_warps, enable_fp_fusion=False
            )
        ctx.save_for_backward(y, a)
        ctx.n = n
        ctx.shapes = residual.shape, output.shape, inject.shape
        return result.reshape(residual.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        y, a = ctx.saved_tensors
        grad = grad.reshape(-1, ctx.n * y.shape[-1]).contiguous()
        dy, da = torch.empty_like(y), torch.empty_like(a)
        if grad.shape[0]:
            _combine_bwd[(grad.shape[0],)](
                grad, y, a, dy, da, y.shape[-1], ctx.n, triton.next_power_of_2(y.shape[-1]), enable_fp_fusion=False
            )
        sr, sy, sa = ctx.shapes
        return grad.reshape(sr), dy.reshape(sy), da.reshape(sa), None


def combine(residual: torch.Tensor, output: torch.Tensor, inject: torch.Tensor, n: int) -> torch.Tensor:
    return _Combine.apply(residual, output, inject, n)


class _CombineWithNextNorm(torch.autograd.Function):
    """Bit-exact fused combine + next-sublayer GroupRMSNorm forward.

    Produces the identical residual stream ``O`` (with identical autograd
    backward to ``_Combine``) while simultaneously computing the next sub-
    layer's ``(normed, rstd)`` in registers from ``O`` before it leaves
    L1/registers, eliminating a full 537 MB HBM read of ``O``.
    """

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        output: torch.Tensor,
        inject: torch.Tensor,
        next_norm_weight: torch.Tensor,
        n: int,
        eps: float,
    ) -> torch.Tensor:
        from relax.models.qwen3_8.ops.hc_triton_mix import stash_prefused_norm

        r = residual.reshape(-1, residual.shape[-1]).contiguous()
        y = output.reshape(-1, output.shape[-1]).contiguous()
        a = inject.reshape(-1, n).contiguous()
        w = next_norm_weight.reshape(residual.shape[-1]).contiguous()
        result = torch.empty_like(r)
        normed = torch.empty_like(r)
        rstd = torch.empty((r.shape[0], n), dtype=torch.float32, device=r.device)
        if r.shape[0]:
            block = triton.next_power_of_2(y.shape[-1])
            n_warps = 8 if block >= 1024 else 4
            _combine_and_rmsnorm_fwd[(r.shape[0],)](
                r,
                y,
                a,
                w,
                result,
                normed,
                rstd,
                float(eps),
                y.shape[-1],
                n,
                block,
                num_warps=n_warps,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(y, a)
        ctx.n = n
        ctx.shapes = residual.shape, output.shape, inject.shape
        out = result.reshape(residual.shape)
        stash_prefused_norm(out, next_norm_weight, float(eps), normed, rstd)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):
        y, a = ctx.saved_tensors
        grad = grad.reshape(-1, ctx.n * y.shape[-1]).contiguous()
        dy, da = torch.empty_like(y), torch.empty_like(a)
        if grad.shape[0]:
            _combine_bwd[(grad.shape[0],)](
                grad, y, a, dy, da, y.shape[-1], ctx.n, triton.next_power_of_2(y.shape[-1]), enable_fp_fusion=False
            )
        sr, sy, sa = ctx.shapes
        return grad.reshape(sr), dy.reshape(sy), da.reshape(sa), None, None, None


def combine_with_next_norm(
    residual: torch.Tensor,
    output: torch.Tensor,
    inject: torch.Tensor,
    next_norm_weight: torch.Tensor,
    n: int,
    eps: float,
) -> torch.Tensor:
    # Detach next_norm_weight so autograd does not attach a spurious second
    # AccumulateGrad edge with grad=None (which trips DDP overlap_grad_reduce).
    # The next sub-layer's _FusedTritonMix owns next_norm_weight's real grad.
    return _CombineWithNextNorm.apply(residual, output, inject, next_norm_weight.detach(), n, eps)
