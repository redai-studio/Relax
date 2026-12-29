# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright (c) ModelScope Contributors. All rights reserved.
"""Triton HC kernels adapted from ms-swift's Qwen4Exp operators."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from relax.utils.env import Envs


@triton.jit
def _grouped_rms_norm_fwd(
    X,
    W,
    Y,
    RSTD,
    stride_xr,
    eps,
    G: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mask = c < C
    x_off = row * stride_xr + g * C + c
    y_off = (row * G + g) * C + c
    x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + g * C + c, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 0) / C + eps)
    tl.store(RSTD + row * G + g, rstd)
    w_eff = (1.0 + w) if ZERO_CENTERED else w
    y = x * rstd * w_eff
    tl.store(Y + y_off, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _grouped_rms_norm_bwd(
    X,
    W,
    DY,
    RSTD,
    DX,
    DW_PART,
    stride_xr,
    M,
    NSPLIT: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mask = c < C
    w_raw = tl.load(W + g * C + c, mask=mask, other=0.0).to(tl.float32)
    w = (1.0 + w_raw) if ZERO_CENTERED else w_raw
    dw_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(split_id, M, NSPLIT):
        x_off = row * stride_xr + g * C + c
        y_off = (row * G + g) * C + c
        x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + y_off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row * G + g)
        x_hat = x * rstd
        dw_acc += dy * x_hat
        dy_w = dy * w
        c1 = tl.sum(dy_w * x_hat, 0) / C
        dx = (dy_w - x_hat * c1) * rstd
        tl.store(DX + y_off, dx.to(DX.dtype.element_ty), mask=mask)
    tl.store(DW_PART + (split_id * G + g) * C + c, dw_acc, mask=mask)


class _GroupedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        group_size: int,
        eps: float,
        zero_centered: bool = True,
    ) -> torch.Tensor:
        dim = weight.numel()
        G = dim // group_size
        x_2d = x.reshape(-1, dim)
        if G > 1 or x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        w_1d = weight.reshape(dim).contiguous()
        M = x_2d.shape[0]
        y = torch.empty((M, dim), dtype=x.dtype, device=x.device)
        rstd = torch.empty((M, G), dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(group_size)
        n_warps = 2 if block <= 256 else (4 if block <= 1024 else 8)
        if M > 0:
            _grouped_rms_norm_fwd[(M, G)](
                x_2d,
                w_1d,
                y,
                rstd,
                x_2d.stride(0),
                float(eps),
                G=G,
                C=group_size,
                BLOCK=block,
                ZERO_CENTERED=zero_centered,
                num_warps=n_warps,
            )
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.group_size = group_size
        ctx.G = G
        ctx.dim = dim
        ctx.x_shape = x.shape
        ctx.w_shape = weight.shape
        ctx.zero_centered = zero_centered
        return y.reshape(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        M = x_2d.shape[0]
        G = ctx.G
        C = ctx.group_size
        dim = ctx.dim
        dy_2d = grad_output.reshape(-1, dim).contiguous()
        dx = torch.empty((M, dim), dtype=x_2d.dtype, device=x_2d.device)
        block = triton.next_power_of_2(C)
        n_warps = 2 if block <= 256 else (4 if block <= 1024 else 8)
        if M > 0:
            nsplit = min(M, 512 if G == 1 else 256)
            dw_part = torch.empty((nsplit, dim), dtype=torch.float32, device=x_2d.device)
            _grouped_rms_norm_bwd[(nsplit, G)](
                x_2d,
                w_1d,
                dy_2d,
                rstd,
                dx,
                dw_part,
                x_2d.stride(0),
                M,
                NSPLIT=nsplit,
                G=G,
                C=C,
                BLOCK=block,
                ZERO_CENTERED=ctx.zero_centered,
                num_warps=n_warps,
            )
            dw = dw_part.sum(dim=0).to(w_1d.dtype).reshape(ctx.w_shape)
        else:
            dw = torch.zeros(ctx.w_shape, dtype=w_1d.dtype, device=w_1d.device)
        return dx.reshape(ctx.x_shape), dw, None, None, None


def grouped_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    zero_centered: bool = True,
) -> torch.Tensor:
    return _GroupedRMSNorm.apply(x, weight, group_size, eps, zero_centered)


@triton.jit(do_not_specialize=["N_EL"])
def _hc_scale_silu_fwd(X, Y, scale, N_EL, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_EL
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    u = x * scale
    sig = tl.sigmoid(u)
    y = u * sig
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["N_EL"])
def _hc_scale_silu_bwd(X, DY, DX, scale, N_EL, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_EL
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
    u = x * scale
    sig = tl.sigmoid(u)
    dx = dy * scale * sig * (1.0 + u * (1.0 - sig))
    tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=mask)


class _HCScaleSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        x_flat = x.reshape(-1).contiguous()
        y = torch.empty_like(x_flat)
        n_el = x_flat.numel()
        if n_el > 0:
            BLOCK = 1024
            _hc_scale_silu_fwd[(triton.cdiv(n_el, BLOCK),)](x_flat, y, float(scale), n_el, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(x_flat)
        ctx.scale = float(scale)
        ctx.x_shape = x.shape
        return y.reshape(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        (x_flat,) = ctx.saved_tensors
        dy_flat = grad_output.reshape(-1).contiguous()
        dx = torch.empty_like(x_flat)
        n_el = x_flat.numel()
        if n_el > 0:
            BLOCK = 1024
            _hc_scale_silu_bwd[(triton.cdiv(n_el, BLOCK),)](
                x_flat, dy_flat, dx, ctx.scale, n_el, BLOCK=BLOCK, num_warps=4
            )
        return dx.reshape(ctx.x_shape), None


def hc_scale_silu(x: torch.Tensor, scale: float) -> torch.Tensor:
    return _HCScaleSiLU.apply(x, scale)


@triton.jit
def _hc_mix_and_reduce_fwd(UP, NORM, Y, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mask = c < C
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(N):
        off = (row * N + s) * C + c
        u = tl.load(UP + off, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(NORM + off, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(u) * h
    y = acc * (1.0 / N)
    tl.store(Y + row * C + c, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _hc_mix_and_reduce_bwd(UP, NORM, DY, DUP, DNORM, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    mask = c < C
    dy = tl.load(DY + row * C + c, mask=mask, other=0.0).to(tl.float32) * (1.0 / N)
    for s in tl.static_range(N):
        off = (row * N + s) * C + c
        u = tl.load(UP + off, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(NORM + off, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(u)
        du = dy * h * sig * (1.0 - sig)
        dh = dy * sig
        tl.store(DUP + off, du.to(DUP.dtype.element_ty), mask=mask)
        tl.store(DNORM + off, dh.to(DNORM.dtype.element_ty), mask=mask)


class _HCMixAndReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up_out: torch.Tensor, normed: torch.Tensor, hc_count: int) -> torch.Tensor:
        N = hc_count
        C = up_out.shape[-1] // N
        up_2d = up_out.reshape(-1, N * C).contiguous()
        norm_2d = normed.reshape(-1, N * C).contiguous()
        M = up_2d.shape[0]
        y = torch.empty((M, C), dtype=up_out.dtype, device=up_out.device)
        block = triton.next_power_of_2(C)
        n_warps = 4 if block <= 1024 else 8
        if M > 0:
            _hc_mix_and_reduce_fwd[(M,)](up_2d, norm_2d, y, N=N, C=C, BLOCK=block, num_warps=n_warps)
        ctx.save_for_backward(up_2d, norm_2d)
        ctx.N = N
        ctx.C = C
        ctx.up_shape = up_out.shape
        ctx.norm_shape = normed.shape
        return y.reshape(*up_out.shape[:-1], C)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        up_2d, norm_2d = ctx.saved_tensors
        N = ctx.N
        C = ctx.C
        M = up_2d.shape[0]
        dy_2d = grad_output.reshape(M, C).contiguous()
        dup = torch.empty_like(up_2d)
        dnorm = torch.empty_like(norm_2d)
        block = triton.next_power_of_2(C)
        n_warps = 4 if block <= 1024 else 8
        if M > 0:
            _hc_mix_and_reduce_bwd[(M,)](up_2d, norm_2d, dy_2d, dup, dnorm, N=N, C=C, BLOCK=block, num_warps=n_warps)
        return dup.reshape(ctx.up_shape), dnorm.reshape(ctx.norm_shape), None


def hc_mix_and_reduce(up_out: torch.Tensor, normed: torch.Tensor, hc_count: int) -> torch.Tensor:
    return _HCMixAndReduce.apply(up_out, normed, hc_count)


class _ReplayProjection(torch.autograd.Function):
    """Reuse a narrow HC projection while differentiating the replayed inputs."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, role: str) -> torch.Tensor:
        from relax.models.qwen3_8.qsa_cp import _cached

        ctx.save_for_backward(x, weight)
        # Weight views are republished on replay. The tape records projections in call order.
        return _cached(role, _ReplayProjection, lambda: F.linear(x, weight)).detach()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, weight = ctx.saved_tensors
        dy = grad.reshape(-1, weight.shape[0])
        return (dy @ weight).view_as(x), dy.t() @ x.reshape(-1, weight.shape[1]), None


def _project(x: torch.Tensor, weight: torch.Tensor, role: str) -> torch.Tensor:
    if Envs.RELAX_QWEN38_HC_PROJECTION_REPLAY and Envs.RELAX_QWEN38_QSA_RECOMPUTE_REPLAY:
        return _ReplayProjection.apply(x, weight, role)
    return F.linear(x, weight)


def triton_mix(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor | None,
    n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    normed = grouped_rms_norm(x, norm_weight, x.shape[-1] // n, eps)
    down = hc_scale_silu(_project(normed, down_weight, "hc_down"), 1.0 / n)
    block_input = hc_mix_and_reduce(F.linear(down, up_weight), normed, n)
    # The write gate is consumed in FP32 by Relax's residual combine.
    inject = (
        None
        if inject_weight is None
        else 2.0 * torch.sigmoid(_project(normed, inject_weight, "hc_inject").float() / n)
    )
    return block_input, inject
