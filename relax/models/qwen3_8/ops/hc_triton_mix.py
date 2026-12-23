# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright (c) ModelScope Contributors. All rights reserved.
"""Triton HC kernels adapted from ms-swift's Qwen4Exp operators."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_FUSED_TRITON_MIX_LOGGED = False
_FUSED_RESIDUAL_ADD_LOGGED = False
_FUSED_COMBINE_NORM_LOGGED = False

# Single-slot handoff from _CombineWithNextNorm to the immediately following
# _FusedTritonMix / _FusedTritonMixWithResidual call.
# Tuple: (x_data_ptr, x_shape, w_data_ptr, eps, normed, rstd, x_ref)
_prefused_norm_slot: ContextVar[
    tuple[int, tuple[int, ...], int, float, torch.Tensor, torch.Tensor, torch.Tensor] | None
] = ContextVar("hc_prefused_norm_slot", default=None)


def stash_prefused_norm(
    out: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    normed: torch.Tensor,
    rstd: torch.Tensor,
) -> None:
    """Stash bit-exact ``(normed, rstd)`` produced by fused combine+RMSNorm."""
    _prefused_norm_slot.set((out.data_ptr(), tuple(out.shape), norm_weight.data_ptr(), float(eps), normed, rstd, out))


def consume_prefused_norm(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pop stashed ``(normed, rstd)`` if ``(x, norm_weight, eps)`` matches."""
    entry = _prefused_norm_slot.get()
    if entry is None:
        return None
    _prefused_norm_slot.set(None)
    x_ptr, x_shape, w_ptr, stashed_eps, normed, rstd, _x_ref = entry
    if (
        x.data_ptr() == x_ptr
        and tuple(x.shape) == x_shape
        and norm_weight.data_ptr() == w_ptr
        and float(eps) == stashed_eps
    ):
        return normed, rstd
    return None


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


@triton.jit
def _grouped_rms_norm_bwd_add(
    X,
    W,
    DY,
    RSTD,
    GRAD_RES,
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
        gr = tl.load(GRAD_RES + y_off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row * G + g)
        x_hat = x * rstd
        dw_acc += dy * x_hat
        dy_w = dy * w
        c1 = tl.sum(dy_w * x_hat, 0) / C
        # Match standalone _grouped_rms_norm_bwd (BF16) + aten::add bit-for-bit.
        dx_norm = ((dy_w - x_hat * c1) * rstd).to(DX.dtype.element_ty)
        tot = (dx_norm.to(tl.float32) + gr).to(DX.dtype.element_ty)
        tl.store(DX + y_off, tot, mask=mask)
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


def _pad_rows_to_8(weight: torch.Tensor) -> tuple[torch.Tensor, int]:
    pad = (-weight.shape[0]) % 8
    if pad == 0:
        return weight, 0
    return torch.cat((weight, weight.new_zeros((pad, weight.shape[1]))), dim=0), pad


class _FusedTritonMix(torch.autograd.Function):
    """Single-autograd HC mix fusing ``[down_weight; inject_weight]`` and
    accumulating ``dnorm`` in-place via ``torch.addmm`` to eliminate redundant
    ``[M, N*C]`` ``aten::add`` kernels and ``normed`` HBM re-reads."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor | None,
        n: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        global _FUSED_TRITON_MIX_LOGGED
        if not _FUSED_TRITON_MIX_LOGGED:
            _FUSED_TRITON_MIX_LOGGED = True
            logger.info("Fused HC Triton mix autograd active (RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD=1).")
        dim = norm_weight.numel()
        c = dim // n
        x_2d = x.reshape(-1, dim).contiguous()
        w_1d = norm_weight.reshape(dim).contiguous()
        m = x_2d.shape[0]
        block = triton.next_power_of_2(c)
        norm_warps = 2 if block <= 256 else (4 if block <= 1024 else 8)
        mix_warps = 4 if block <= 1024 else 8
        prefused = consume_prefused_norm(x, norm_weight, float(eps))
        if prefused is not None and m > 0:
            normed, rstd = prefused
        else:
            normed = torch.empty((m, dim), dtype=x.dtype, device=x.device)
            rstd = torch.empty((m, n), dtype=torch.float32, device=x.device)
            if m > 0:
                _grouped_rms_norm_fwd[(m, n)](
                    x_2d,
                    w_1d,
                    normed,
                    rstd,
                    x_2d.stride(0),
                    float(eps),
                    G=n,
                    C=c,
                    BLOCK=block,
                    ZERO_CENTERED=True,
                    num_warps=norm_warps,
                )

        r_dim = down_weight.shape[0]
        if inject_weight is not None:
            w_cat, _ = _pad_rows_to_8(torch.cat((down_weight, inject_weight), dim=0))
            proj_all = F.linear(normed, w_cat)
            down_lin = proj_all[:, :r_dim].contiguous()
            inj_lin = proj_all[:, r_dim : r_dim + n].contiguous()
            inject = 2.0 * torch.sigmoid(inj_lin.float() * (1.0 / n))
        else:
            down_lin = F.linear(normed, down_weight).contiguous()
            inj_lin = None
            inject = None

        down = torch.empty_like(down_lin)
        n_el = down_lin.numel()
        if n_el > 0:
            _hc_scale_silu_fwd[(triton.cdiv(n_el, 1024),)](down_lin, down, 1.0 / n, n_el, BLOCK=1024, num_warps=4)

        up_out = F.linear(down, up_weight).contiguous()
        y = torch.empty((m, c), dtype=x.dtype, device=x.device)
        if m > 0:
            _hc_mix_and_reduce_fwd[(m,)](up_out, normed, y, N=n, C=c, BLOCK=block, num_warps=mix_warps)

        ctx.save_for_backward(
            x_2d,
            w_1d,
            rstd,
            normed,
            down_lin,
            down,
            up_out,
            down_weight,
            up_weight,
            inject_weight,
            inj_lin,
        )
        ctx.n = n
        ctx.c = c
        ctx.x_shape = x.shape
        ctx.w_shape = norm_weight.shape
        out_y = y.reshape(*x.shape[:-1], c)
        out_inj = None if inject is None else inject.reshape(*x.shape[:-1], n)
        return out_y, out_inj

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor | None, grad_inj: torch.Tensor | None):
        (
            x_2d,
            w_1d,
            rstd,
            normed,
            down_lin,
            down,
            up_out,
            down_weight,
            up_weight,
            inject_weight,
            inj_lin,
        ) = ctx.saved_tensors
        n = ctx.n
        c = ctx.c
        m, dim = normed.shape
        block = triton.next_power_of_2(c)
        norm_warps = 2 if block <= 256 else (4 if block <= 1024 else 8)
        mix_warps = 4 if block <= 1024 else 8

        need_x, need_nw, need_dw, need_uw, need_iw = ctx.needs_input_grad[:5]
        need_dnorm = need_x or need_nw

        if grad_y is not None and m > 0:
            dy_2d = grad_y.reshape(m, c).contiguous()
            dup = torch.empty_like(up_out)
            dnorm = torch.empty_like(normed)
            _hc_mix_and_reduce_bwd[(m,)](up_out, normed, dy_2d, dup, dnorm, N=n, C=c, BLOCK=block, num_warps=mix_warps)
            d_down = torch.matmul(dup, up_weight)
            d_up_weight = torch.matmul(dup.T, down) if need_uw else None
            d_down_lin = torch.empty_like(down_lin)
            n_el = down_lin.numel()
            if n_el > 0:
                _hc_scale_silu_bwd[(triton.cdiv(n_el, 1024),)](
                    down_lin, d_down, d_down_lin, 1.0 / n, n_el, BLOCK=1024, num_warps=4
                )
        else:
            dnorm = torch.zeros_like(normed) if need_dnorm else None
            d_up_weight = torch.zeros_like(up_weight) if need_uw else None
            d_down_lin = torch.zeros_like(down_lin) if (need_dnorm or need_dw) else None

        has_inj_grad = inject_weight is not None and grad_inj is not None and m > 0
        if has_inj_grad:
            sig = torch.sigmoid(inj_lin.float() * (1.0 / n))
            d_inj_lin = (grad_inj.reshape(m, n).float() * (2.0 / n) * sig * (1.0 - sig)).to(normed.dtype)
            r_dim = down_weight.shape[0]
            pad = (-(r_dim + n)) % 8
            if pad > 0:
                d_proj_all = torch.cat((d_down_lin, d_inj_lin, d_inj_lin.new_zeros((m, pad))), dim=1)
                w_cat = torch.cat((down_weight, inject_weight, inject_weight.new_zeros((pad, dim))), dim=0)
            else:
                d_proj_all = torch.cat((d_down_lin, d_inj_lin), dim=1)
                w_cat = torch.cat((down_weight, inject_weight), dim=0)
            if need_dnorm:
                torch.addmm(dnorm, d_proj_all, w_cat, out=dnorm)
            if need_dw or need_iw:
                d_w_cat = torch.matmul(d_proj_all.T, normed)
                d_down_weight = d_w_cat[:r_dim] if need_dw else None
                d_inject_weight = d_w_cat[r_dim : r_dim + n] if need_iw else None
            else:
                d_down_weight = None
                d_inject_weight = None
        else:
            if need_dnorm and m > 0 and d_down_lin is not None:
                torch.addmm(dnorm, d_down_lin, down_weight, out=dnorm)
            d_down_weight = (
                (torch.matmul(d_down_lin.T, normed) if m > 0 else torch.zeros_like(down_weight)) if need_dw else None
            )
            d_inject_weight = torch.zeros_like(inject_weight) if (inject_weight is not None and need_iw) else None

        if need_dnorm:
            dx = torch.empty_like(x_2d)
            if m > 0:
                nsplit = min(m, 512 if n == 1 else 256)
                dw_part = torch.empty((nsplit, dim), dtype=torch.float32, device=x_2d.device)
                _grouped_rms_norm_bwd[(nsplit, n)](
                    x_2d,
                    w_1d,
                    dnorm,
                    rstd,
                    dx,
                    dw_part,
                    x_2d.stride(0),
                    m,
                    NSPLIT=nsplit,
                    G=n,
                    C=c,
                    BLOCK=block,
                    ZERO_CENTERED=True,
                    num_warps=norm_warps,
                )
                d_norm_weight = dw_part.sum(dim=0).to(w_1d.dtype).reshape(ctx.w_shape) if need_nw else None
            else:
                d_norm_weight = torch.zeros(ctx.w_shape, dtype=w_1d.dtype, device=w_1d.device) if need_nw else None
            dx_out = dx.reshape(ctx.x_shape) if need_x else None
        else:
            dx_out = None
            d_norm_weight = None

        return dx_out, d_norm_weight, d_down_weight, d_up_weight, d_inject_weight, None, None


def triton_mix(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor | None,
    n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if Envs.RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD and x.is_cuda and x.dtype == torch.bfloat16:
        return _FusedTritonMix.apply(x, norm_weight, down_weight, up_weight, inject_weight, n, eps)
    normed = grouped_rms_norm(x, norm_weight, x.shape[-1] // n, eps)
    down = hc_scale_silu(F.linear(normed, down_weight), 1.0 / n)
    block_input = hc_mix_and_reduce(F.linear(down, up_weight), normed, n)
    # The write gate is consumed in FP32 by Relax's residual combine.
    inject = None if inject_weight is None else 2.0 * torch.sigmoid(F.linear(normed, inject_weight).float() / n)
    return block_input, inject


class _FusedTritonMixWithResidual(torch.autograd.Function):
    """Variant of ``_FusedTritonMix`` that returns a zero-copy view of ``x`` as
    the sub-layer residual passthrough so backward fuses ``grad_residual + dx``
    inside ``_grouped_rms_norm_bwd_add`` (bit-exact, zero ``aten::add``)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        down_weight: torch.Tensor,
        up_weight: torch.Tensor,
        inject_weight: torch.Tensor | None,
        n: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        global _FUSED_RESIDUAL_ADD_LOGGED
        if not _FUSED_RESIDUAL_ADD_LOGGED:
            _FUSED_RESIDUAL_ADD_LOGGED = True
            logger.info("Fused HC residual-add backward active (RELAX_QWEN38_HC_FUSED_RESIDUAL_ADD=1).")
        dim = norm_weight.numel()
        c = dim // n
        x_2d = x.reshape(-1, dim).contiguous()
        w_1d = norm_weight.reshape(dim).contiguous()
        m = x_2d.shape[0]
        block = triton.next_power_of_2(c)
        norm_warps = 2 if block <= 256 else (4 if block <= 1024 else 8)
        mix_warps = 4 if block <= 1024 else 8
        prefused = consume_prefused_norm(x, norm_weight, float(eps))
        if prefused is not None and m > 0:
            normed, rstd = prefused
        else:
            normed = torch.empty((m, dim), dtype=x.dtype, device=x.device)
            rstd = torch.empty((m, n), dtype=torch.float32, device=x.device)
            if m > 0:
                _grouped_rms_norm_fwd[(m, n)](
                    x_2d,
                    w_1d,
                    normed,
                    rstd,
                    x_2d.stride(0),
                    float(eps),
                    G=n,
                    C=c,
                    BLOCK=block,
                    ZERO_CENTERED=True,
                    num_warps=norm_warps,
                )

        r_dim = down_weight.shape[0]
        if inject_weight is not None:
            w_cat, _ = _pad_rows_to_8(torch.cat((down_weight, inject_weight), dim=0))
            proj_all = F.linear(normed, w_cat)
            down_lin = proj_all[:, :r_dim].contiguous()
            inj_lin = proj_all[:, r_dim : r_dim + n].contiguous()
            inject = 2.0 * torch.sigmoid(inj_lin.float() * (1.0 / n))
        else:
            down_lin = F.linear(normed, down_weight).contiguous()
            inj_lin = None
            inject = None

        down = torch.empty_like(down_lin)
        n_el = down_lin.numel()
        if n_el > 0:
            _hc_scale_silu_fwd[(triton.cdiv(n_el, 1024),)](down_lin, down, 1.0 / n, n_el, BLOCK=1024, num_warps=4)

        up_out = F.linear(down, up_weight).contiguous()
        y = torch.empty((m, c), dtype=x.dtype, device=x.device)
        if m > 0:
            _hc_mix_and_reduce_fwd[(m,)](up_out, normed, y, N=n, C=c, BLOCK=block, num_warps=mix_warps)

        ctx.save_for_backward(
            x_2d,
            w_1d,
            rstd,
            normed,
            down_lin,
            down,
            up_out,
            down_weight,
            up_weight,
            inject_weight,
            inj_lin,
        )
        ctx.n = n
        ctx.c = c
        ctx.x_shape = x.shape
        ctx.w_shape = norm_weight.shape
        out_y = y.reshape(*x.shape[:-1], c)
        out_inj = None if inject is None else inject.reshape(*x.shape[:-1], n)
        return out_y, out_inj, x.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y: torch.Tensor | None, grad_inj: torch.Tensor | None, grad_res: torch.Tensor | None):
        (
            x_2d,
            w_1d,
            rstd,
            normed,
            down_lin,
            down,
            up_out,
            down_weight,
            up_weight,
            inject_weight,
            inj_lin,
        ) = ctx.saved_tensors
        n = ctx.n
        c = ctx.c
        m, dim = normed.shape
        block = triton.next_power_of_2(c)
        norm_warps = 2 if block <= 256 else (4 if block <= 1024 else 8)
        mix_warps = 4 if block <= 1024 else 8

        need_x, need_nw, need_dw, need_uw, need_iw = ctx.needs_input_grad[:5]
        need_dnorm = need_x or need_nw

        if grad_y is not None and m > 0:
            dy_2d = grad_y.reshape(m, c).contiguous()
            dup = torch.empty_like(up_out)
            dnorm = torch.empty_like(normed)
            _hc_mix_and_reduce_bwd[(m,)](up_out, normed, dy_2d, dup, dnorm, N=n, C=c, BLOCK=block, num_warps=mix_warps)
            d_down = torch.matmul(dup, up_weight)
            d_up_weight = torch.matmul(dup.T, down) if need_uw else None
            d_down_lin = torch.empty_like(down_lin)
            n_el = down_lin.numel()
            if n_el > 0:
                _hc_scale_silu_bwd[(triton.cdiv(n_el, 1024),)](
                    down_lin, d_down, d_down_lin, 1.0 / n, n_el, BLOCK=1024, num_warps=4
                )
        else:
            dnorm = torch.zeros_like(normed) if need_dnorm else None
            d_up_weight = torch.zeros_like(up_weight) if need_uw else None
            d_down_lin = torch.zeros_like(down_lin) if (need_dnorm or need_dw) else None

        has_inj_grad = inject_weight is not None and grad_inj is not None and m > 0
        if has_inj_grad:
            sig = torch.sigmoid(inj_lin.float() * (1.0 / n))
            d_inj_lin = (grad_inj.reshape(m, n).float() * (2.0 / n) * sig * (1.0 - sig)).to(normed.dtype)
            r_dim = down_weight.shape[0]
            pad = (-(r_dim + n)) % 8
            if pad > 0:
                d_proj_all = torch.cat((d_down_lin, d_inj_lin, d_inj_lin.new_zeros((m, pad))), dim=1)
                w_cat = torch.cat((down_weight, inject_weight, inject_weight.new_zeros((pad, dim))), dim=0)
            else:
                d_proj_all = torch.cat((d_down_lin, d_inj_lin), dim=1)
                w_cat = torch.cat((down_weight, inject_weight), dim=0)
            if need_dnorm:
                torch.addmm(dnorm, d_proj_all, w_cat, out=dnorm)
            if need_dw or need_iw:
                d_w_cat = torch.matmul(d_proj_all.T, normed)
                d_down_weight = d_w_cat[:r_dim] if need_dw else None
                d_inject_weight = d_w_cat[r_dim : r_dim + n] if need_iw else None
            else:
                d_down_weight = None
                d_inject_weight = None
        else:
            if need_dnorm and m > 0 and d_down_lin is not None:
                torch.addmm(dnorm, d_down_lin, down_weight, out=dnorm)
            d_down_weight = (
                (torch.matmul(d_down_lin.T, normed) if m > 0 else torch.zeros_like(down_weight)) if need_dw else None
            )
            d_inject_weight = torch.zeros_like(inject_weight) if (inject_weight is not None and need_iw) else None

        if need_dnorm:
            if m > 0:
                dx = torch.empty_like(x_2d)
                nsplit = min(m, 512 if n == 1 else 256)
                dw_part = torch.empty((nsplit, dim), dtype=torch.float32, device=x_2d.device)
                if grad_res is not None and need_x:
                    gr_2d = grad_res.reshape(m, dim).contiguous()
                    _grouped_rms_norm_bwd_add[(nsplit, n)](
                        x_2d,
                        w_1d,
                        dnorm,
                        rstd,
                        gr_2d,
                        dx,
                        dw_part,
                        x_2d.stride(0),
                        m,
                        NSPLIT=nsplit,
                        G=n,
                        C=c,
                        BLOCK=block,
                        ZERO_CENTERED=True,
                        num_warps=norm_warps,
                    )
                else:
                    _grouped_rms_norm_bwd[(nsplit, n)](
                        x_2d,
                        w_1d,
                        dnorm,
                        rstd,
                        dx,
                        dw_part,
                        x_2d.stride(0),
                        m,
                        NSPLIT=nsplit,
                        G=n,
                        C=c,
                        BLOCK=block,
                        ZERO_CENTERED=True,
                        num_warps=norm_warps,
                    )
                d_norm_weight = dw_part.sum(dim=0).to(w_1d.dtype).reshape(ctx.w_shape) if need_nw else None
                dx_out = dx.reshape(ctx.x_shape) if need_x else None
            else:
                dx_out = (
                    (
                        grad_res.reshape(ctx.x_shape)
                        if grad_res is not None
                        else torch.empty_like(x_2d).reshape(ctx.x_shape)
                    )
                    if need_x
                    else None
                )
                d_norm_weight = torch.zeros(ctx.w_shape, dtype=w_1d.dtype, device=w_1d.device) if need_nw else None
        else:
            dx_out = grad_res.reshape(ctx.x_shape) if (need_x and grad_res is not None) else None
            d_norm_weight = None

        return dx_out, d_norm_weight, d_down_weight, d_up_weight, d_inject_weight, None, None


def triton_mix_with_residual(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor | None,
    n: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if Envs.RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD and x.is_cuda and x.dtype == torch.bfloat16:
        return _FusedTritonMixWithResidual.apply(x, norm_weight, down_weight, up_weight, inject_weight, n, eps)
    y, inj = triton_mix(x, norm_weight, down_weight, up_weight, inject_weight, n, eps)
    return y, inj, x


def install_qwen38_hc_fusions(model: Any) -> int:
    """Install bit-exact HC residual-add backward fusion and combine+RMSNorm
    forward fusion on ``GatedResidualHyperConnection`` modules."""
    want_res_add = bool(Envs.RELAX_QWEN38_HC_FUSED_RESIDUAL_ADD)
    want_comb_norm = bool(Envs.RELAX_QWEN38_HC_FUSED_COMBINE_NORM)
    if not (want_res_add or want_comb_norm):
        return 0

    from megatron.core import utils as mcore_utils
    from megatron.core.transformer.hyper_connection import GatedResidualHyperConnection
    from megatron.core.transformer.transformer_layer import HyperConnectionTransformerLayer

    from relax.models.qwen3_8.ops import hc_combine, hc_fused_combine, hc_fused_mix

    if want_res_add and not getattr(GatedResidualHyperConnection.forward, "_relax_hc_fused_res_add", False):
        orig_forward = GatedResidualHyperConnection.forward

        def _fused_hc_forward(
            self,
            hidden_states: torch.Tensor,
            mhc_recompute_manager=None,
            return_residual: bool = True,
            output_slot=None,
        ):
            if (
                return_residual
                and output_slot is None
                and torch.is_grad_enabled()
                and Envs.RELAX_QWEN38_HC_FUSED_RESIDUAL_ADD
                and Envs.RELAX_QWEN38_HC_TRITON_MIX
                and Envs.RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD
                and hc_fused_mix.supported(self, hidden_states)
            ):
                res = hc_fused_mix.fused_mix_with_residual(self, hidden_states)
                if res is not None:
                    block_input, inject, residual_view = res
                    return block_input, None, inject, residual_view
            return orig_forward(
                self,
                hidden_states,
                mhc_recompute_manager=mhc_recompute_manager,
                return_residual=return_residual,
                output_slot=output_slot,
            )

        _fused_hc_forward._relax_hc_fused_res_add = True
        _fused_hc_forward._relax_orig_forward = orig_forward
        GatedResidualHyperConnection.forward = _fused_hc_forward
        logger.info("Installed bit-exact HC residual-add backward fusion on GatedResidualHyperConnection.forward.")

    linked = 0
    if want_comb_norm:
        chunks = model if isinstance(model, (list, tuple)) else [model]
        for chunk in chunks:
            for module in chunk.modules():
                layers = getattr(module, "layers", None)
                if not isinstance(layers, torch.nn.ModuleList):
                    continue
                for idx, layer in enumerate(layers):
                    if not isinstance(layer, HyperConnectionTransformerLayer):
                        continue
                    attn_hc = getattr(layer, "self_attention_hyper_connection", None)
                    mlp_hc = getattr(layer, "mlp_hyper_connection", None)
                    if (
                        isinstance(attn_hc, GatedResidualHyperConnection)
                        and isinstance(mlp_hc, GatedResidualHyperConnection)
                        and getattr(mlp_hc, "hc_norm", None) is not None
                    ):
                        # Wrap in a 1-tuple so nn.Module.__setattr__ never registers
                        # the sibling norm as a submodule / duplicate state_dict param.
                        attn_hc._relax_next_hc_norm_ref = (mlp_hc.hc_norm,)
                        linked += 1
                    if idx + 1 < len(layers):
                        nxt = layers[idx + 1]
                        nxt_attn_hc = getattr(nxt, "self_attention_hyper_connection", None)
                        if (
                            isinstance(mlp_hc, GatedResidualHyperConnection)
                            and isinstance(nxt, HyperConnectionTransformerLayer)
                            and getattr(nxt, "per_layer_embedding", None) is None
                            and isinstance(nxt_attn_hc, GatedResidualHyperConnection)
                            and getattr(nxt_attn_hc, "hc_norm", None) is not None
                        ):
                            mlp_hc._relax_next_hc_norm_nograd_ref = (nxt_attn_hc.hc_norm,)
                            linked += 1

        if not getattr(GatedResidualHyperConnection.fused_h_res_h_post_bda, "_relax_hc_fused_comb_norm", False):
            orig_bda = GatedResidualHyperConnection.fused_h_res_h_post_bda
            ensure_ready = getattr(mcore_utils, "ensure_params_ready", None)

            def _fused_bda(
                self,
                h_res,
                original_residual: torch.Tensor,
                h_post: torch.Tensor,
                layer_output_with_bias,
                dropout_prob: float,
                training: bool,
                fused: bool,
                manager=None,
            ) -> torch.Tensor:
                global _FUSED_COMBINE_NORM_LOGGED
                x, bias = layer_output_with_bias
                if (
                    Envs.RELAX_QWEN38_HC_FUSED_COMBINE_NORM
                    and Envs.RELAX_QWEN38_HC_FUSED_COMBINE
                    and Envs.RELAX_QWEN38_HC_TRITON_MIX
                    and Envs.RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD
                    and (dropout_prob == 0.0 or not training)
                    and bias is None
                    and hc_fused_combine.supported(original_residual, h_post, x, bias, self.n)
                ):
                    next_norm_ref = getattr(self, "_relax_next_hc_norm_ref", None)
                    if next_norm_ref is None and not torch.is_grad_enabled():
                        next_norm_ref = getattr(self, "_relax_next_hc_norm_nograd_ref", None)
                    next_norm = next_norm_ref[0] if next_norm_ref is not None else None
                    if (
                        next_norm is not None
                        and getattr(next_norm, "weight", None) is not None
                        and next_norm.weight.is_cuda
                        and next_norm.weight.dtype == original_residual.dtype
                        and next_norm.weight.numel() == original_residual.shape[-1]
                        and next_norm.weight.data_ptr() % 16 == 0
                    ):
                        if ensure_ready is not None:
                            ensure_ready([next_norm.weight])
                        if not _FUSED_COMBINE_NORM_LOGGED:
                            _FUSED_COMBINE_NORM_LOGGED = True
                            logger.info(
                                "Bit-exact HC Combine+NextRMSNorm forward fusion active (n=%d, width=%d).",
                                self.n,
                                original_residual.shape[-1],
                            )
                        return hc_combine.combine_with_next_norm(
                            original_residual,
                            x,
                            h_post,
                            next_norm.weight,
                            self.n,
                            getattr(next_norm, "eps", self.norm_eps),
                        )
                return orig_bda(
                    self,
                    h_res,
                    original_residual,
                    h_post,
                    layer_output_with_bias,
                    dropout_prob,
                    training,
                    fused,
                    manager=manager,
                )

            _fused_bda._relax_hc_fused_comb_norm = True
            _fused_bda._relax_orig_bda = orig_bda
            GatedResidualHyperConnection.fused_h_res_h_post_bda = _fused_bda
            logger.info("Installed bit-exact HC Combine+NextRMSNorm fusion (%d sub-layer links).", linked)
    return linked
