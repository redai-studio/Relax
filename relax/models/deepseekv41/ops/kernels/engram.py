# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fused Triton forward and backward kernels for DeepSeek V4.1 Engram gate."""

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


def is_fused_engram_gate_supported(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
) -> bool:
    """Return True when the 4-stream fused Engram gate kernel supports this call."""
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    return (
        x.is_cuda
        and kv.is_cuda
        and q_weight.is_cuda
        and k_weight.is_cuda
        and x.device == kv.device == q_weight.device == k_weight.device
        and x.ndim == 4
        and x.shape[2] == 4
        and x.shape[3] > 0
        and kv.ndim == 3
        and kv.shape[:2] == x.shape[:2]
        and kv.shape[2] == 5 * x.shape[3]
        and q_weight.shape == k_weight.shape == (4, x.shape[3])
        and x.dtype in supported_dtypes
        and kv.dtype in supported_dtypes
        and q_weight.dtype in supported_dtypes
        and k_weight.dtype in supported_dtypes
        and _triton_available()
    )


@lru_cache(maxsize=1)
def _load_kernels() -> tuple[Any, Any, Any]:
    import triton
    import triton.language as tl

    @triton.jit
    def _engram_fwd_hc4_kernel(
        x_ptr,
        kv_ptr,
        qw_ptr,
        kw_ptr,
        out_ptr,
        stats_ptr,
        T,
        stride_xt,
        stride_xh,
        stride_kvt,
        eps,
        clamp_val,
        inv_sqrt_d,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        STORE_STATS: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        if r >= T:
            return
        offs_d = tl.arange(0, BLOCK_D)
        x_base = x_ptr + r * stride_xt
        k_base = kv_ptr + r * stride_kvt
        v_base = k_base + 4 * D

        g0 = 0.0
        g1 = 0.0
        g2 = 0.0
        g3 = 0.0
        for h in tl.static_range(4):
            ss_x = tl.zeros((), dtype=tl.float32)
            ss_k = tl.zeros((), dtype=tl.float32)
            raw_dot = tl.zeros((), dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                col = d0 + offs_d
                m = col < D
                x_v = tl.load(x_base + h * stride_xh + col, mask=m, other=0.0).to(tl.float32)
                k_v = tl.load(k_base + h * D + col, mask=m, other=0.0).to(tl.float32)
                qw = tl.load(qw_ptr + h * D + col, mask=m, other=0.0).to(tl.float32)
                kw = tl.load(kw_ptr + h * D + col, mask=m, other=0.0).to(tl.float32)
                ss_x += tl.sum(x_v * x_v, axis=0)
                ss_k += tl.sum(k_v * k_v, axis=0)
                raw_dot += tl.sum(x_v * (qw * kw) * k_v, axis=0)
            rx = tl.rsqrt(ss_x / D + eps)
            rk = tl.rsqrt(ss_k / D + eps)
            dot = raw_dot * rx * rk * inv_sqrt_d
            clamped = tl.maximum(tl.abs(dot), clamp_val)
            u_mag = tl.sqrt(clamped)
            u = tl.where(dot < 0.0, -u_mag, u_mag)
            gate = tl.sigmoid(u)
            if STORE_STATS:
                tl.store(stats_ptr + (0 * T + r) * 4 + h, rx)
                tl.store(stats_ptr + (1 * T + r) * 4 + h, rk)
                tl.store(stats_ptr + (2 * T + r) * 4 + h, dot)
                tl.store(stats_ptr + (3 * T + r) * 4 + h, gate)
            if h == 0:
                g0 = gate
            elif h == 1:
                g1 = gate
            elif h == 2:
                g2 = gate
            else:
                g3 = gate

        o_base = out_ptr + r * (4 * D)
        for d0 in range(0, D, BLOCK_D):
            col = d0 + offs_d
            m = col < D
            v_v = tl.load(v_base + col, mask=m, other=0.0).to(tl.float32)
            for h in tl.static_range(4):
                gh = g0 if h == 0 else (g1 if h == 1 else (g2 if h == 2 else g3))
                x_v = tl.load(x_base + h * stride_xh + col, mask=m, other=0.0).to(tl.float32)
                out_v = x_v + gh * v_v
                tl.store(o_base + h * D + col, out_v.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _engram_bwd_scalar_hc4_kernel(
        kv_ptr,
        dy_ptr,
        stats_ptr,
        coefs_ptr,
        T,
        stride_kvt,
        stride_dyt,
        clamp_val,
        inv_sqrt_d,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        if r >= T:
            return
        offs_d = tl.arange(0, BLOCK_D)
        v_base = kv_ptr + r * stride_kvt + 4 * D
        dy_base = dy_ptr + r * stride_dyt

        dg0 = tl.zeros((), dtype=tl.float32)
        dg1 = tl.zeros((), dtype=tl.float32)
        dg2 = tl.zeros((), dtype=tl.float32)
        dg3 = tl.zeros((), dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            col = d0 + offs_d
            m = col < D
            v_v = tl.load(v_base + col, mask=m, other=0.0).to(tl.float32)
            dy0 = tl.load(dy_base + 0 * D + col, mask=m, other=0.0).to(tl.float32)
            dy1 = tl.load(dy_base + 1 * D + col, mask=m, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_base + 2 * D + col, mask=m, other=0.0).to(tl.float32)
            dy3 = tl.load(dy_base + 3 * D + col, mask=m, other=0.0).to(tl.float32)
            dg0 += tl.sum(dy0 * v_v, axis=0)
            dg1 += tl.sum(dy1 * v_v, axis=0)
            dg2 += tl.sum(dy2 * v_v, axis=0)
            dg3 += tl.sum(dy3 * v_v, axis=0)

        for h in tl.static_range(4):
            dg = dg0 if h == 0 else (dg1 if h == 1 else (dg2 if h == 2 else dg3))
            rx = tl.load(stats_ptr + (0 * T + r) * 4 + h)
            rk = tl.load(stats_ptr + (1 * T + r) * 4 + h)
            dot = tl.load(stats_ptr + (2 * T + r) * 4 + h)
            gate = tl.load(stats_ptr + (3 * T + r) * 4 + h)
            du = dg * gate * (1.0 - gate)
            abs_dot = tl.abs(dot)
            clamped = tl.maximum(abs_dot, clamp_val)
            ddot = tl.where(abs_dot > clamp_val, du * 0.5 * tl.rsqrt(clamped), 0.0)
            c_dot = ddot * rx * rk * inv_sqrt_d
            c_rx = -ddot * dot * rx * rx / D
            c_rk = -ddot * dot * rk * rk / D
            tl.store(coefs_ptr + (0 * T + r) * 4 + h, c_dot)
            tl.store(coefs_ptr + (1 * T + r) * 4 + h, c_rx)
            tl.store(coefs_ptr + (2 * T + r) * 4 + h, c_rk)

    @triton.jit
    def _engram_bwd_grad_hc4_kernel(
        x_ptr,
        kv_ptr,
        qw_ptr,
        kw_ptr,
        dy_ptr,
        stats_ptr,
        coefs_ptr,
        dx_ptr,
        dkv_ptr,
        dw_part_ptr,
        T,
        stride_xt,
        stride_xh,
        stride_kvt,
        stride_dyt,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
        NEED_DX: tl.constexpr,
        NEED_DKV: tl.constexpr,
        NEED_W_GRAD: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        col = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        m_d = col < D

        w0 = (
            tl.load(qw_ptr + 0 * D + col, mask=m_d, other=0.0).to(tl.float32)
            * tl.load(kw_ptr + 0 * D + col, mask=m_d, other=0.0).to(tl.float32)
        )
        w1 = (
            tl.load(qw_ptr + 1 * D + col, mask=m_d, other=0.0).to(tl.float32)
            * tl.load(kw_ptr + 1 * D + col, mask=m_d, other=0.0).to(tl.float32)
        )
        w2 = (
            tl.load(qw_ptr + 2 * D + col, mask=m_d, other=0.0).to(tl.float32)
            * tl.load(kw_ptr + 2 * D + col, mask=m_d, other=0.0).to(tl.float32)
        )
        w3 = (
            tl.load(qw_ptr + 3 * D + col, mask=m_d, other=0.0).to(tl.float32)
            * tl.load(kw_ptr + 3 * D + col, mask=m_d, other=0.0).to(tl.float32)
        )

        dw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for i in range(BLOCK_R):
            r = pid_r * BLOCK_R + i
            if r < T:
                x_base = x_ptr + r * stride_xt
                k_base = kv_ptr + r * stride_kvt
                dy_base = dy_ptr + r * stride_dyt
                dx_base = dx_ptr + r * (4 * D)
                dk_base = dkv_ptr + r * (5 * D)

                dv = tl.zeros((BLOCK_D,), dtype=tl.float32)
                for h in tl.static_range(4):
                    wh = w0 if h == 0 else (w1 if h == 1 else (w2 if h == 2 else w3))
                    x_v = tl.load(x_base + h * stride_xh + col, mask=m_d, other=0.0).to(tl.float32)
                    k_v = tl.load(k_base + h * D + col, mask=m_d, other=0.0).to(tl.float32)
                    dy_v = tl.load(dy_base + h * D + col, mask=m_d, other=0.0).to(tl.float32)

                    gate = tl.load(stats_ptr + (3 * T + r) * 4 + h)
                    c_dot = tl.load(coefs_ptr + (0 * T + r) * 4 + h)
                    c_rx = tl.load(coefs_ptr + (1 * T + r) * 4 + h)
                    c_rk = tl.load(coefs_ptr + (2 * T + r) * 4 + h)

                    if NEED_DX:
                        dx_v = dy_v + c_dot * wh * k_v + c_rx * x_v
                        tl.store(dx_base + h * D + col, dx_v.to(dx_ptr.dtype.element_ty), mask=m_d)
                    if NEED_DKV:
                        dk_v = c_dot * wh * x_v + c_rk * k_v
                        tl.store(dk_base + h * D + col, dk_v.to(dkv_ptr.dtype.element_ty), mask=m_d)
                        dv += gate * dy_v
                    if NEED_W_GRAD:
                        dwh = c_dot * x_v * k_v
                        if h == 0:
                            dw0 += dwh
                        elif h == 1:
                            dw1 += dwh
                        elif h == 2:
                            dw2 += dwh
                        else:
                            dw3 += dwh
                if NEED_DKV:
                    tl.store(dk_base + 4 * D + col, dv.to(dkv_ptr.dtype.element_ty), mask=m_d)

        if NEED_W_GRAD:
            base_dw = pid_r * (4 * D) + col
            tl.store(dw_part_ptr + base_dw + 0 * D, dw0, mask=m_d)
            tl.store(dw_part_ptr + base_dw + 1 * D, dw1, mask=m_d)
            tl.store(dw_part_ptr + base_dw + 2 * D, dw2, mask=m_d)
            tl.store(dw_part_ptr + base_dw + 3 * D, dw3, mask=m_d)

    return _engram_fwd_hc4_kernel, _engram_bwd_scalar_hc4_kernel, _engram_bwd_grad_hc4_kernel


def _select_block_d(dim: int) -> tuple[int, int]:
    import triton

    block_d = min(1024, max(16, triton.next_power_of_2(dim)))
    num_warps = 8 if block_d >= 1024 else 4
    return block_d, num_warps


class _FusedEngramGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        kv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        clamp_value: float,
    ) -> torch.Tensor:
        xc = x if x.is_contiguous() else x.contiguous()
        kvc = kv if kv.is_contiguous() else kv.contiguous()
        qwc = q_weight if q_weight.is_contiguous() else q_weight.contiguous()
        kwc = k_weight if k_weight.is_contiguous() else k_weight.contiguous()
        s, b, hc, d = xc.shape
        tokens = s * b
        x2d = xc.view(tokens, hc, d)
        kv2d = kvc.view(tokens, (hc + 1) * d)
        out = torch.empty_like(xc)
        need_stats = any(ctx.needs_input_grad)
        stats = (
            torch.empty((4, tokens, hc), dtype=torch.float32, device=xc.device)
            if need_stats
            else torch.empty((0,), dtype=torch.float32, device=xc.device)
        )
        if tokens > 0:
            fwd_kernel, _, _ = _load_kernels()
            bd, nw = _select_block_d(d)
            fwd_kernel[(tokens,)](
                x2d,
                kv2d,
                qwc,
                kwc,
                out.view(tokens, hc * d),
                stats,
                tokens,
                x2d.stride(0),
                x2d.stride(1),
                kv2d.stride(0),
                float(eps),
                float(clamp_value),
                d**-0.5,
                D=d,
                BLOCK_D=bd,
                STORE_STATS=need_stats,
                num_warps=nw,
            )
        ctx.save_for_backward(x2d, kv2d, qwc, kwc, stats)
        ctx.cfg = (float(clamp_value), d, xc.shape, kvc.shape)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x2d, kv2d, qwc, kwc, stats = ctx.saved_tensors
        clamp_value, d, x_shape, kv_shape = ctx.cfg
        tokens = x2d.shape[0]
        need_dx = bool(ctx.needs_input_grad[0])
        need_dkv = bool(ctx.needs_input_grad[1])
        need_w = bool(ctx.needs_input_grad[2] or ctx.needs_input_grad[3])

        if tokens == 0:
            dx = torch.empty(x_shape, dtype=x2d.dtype, device=x2d.device) if need_dx else None
            dkv = torch.empty(kv_shape, dtype=kv2d.dtype, device=kv2d.device) if need_dkv else None
            dq = torch.zeros_like(qwc) if ctx.needs_input_grad[2] else None
            dk = torch.zeros_like(kwc) if ctx.needs_input_grad[3] else None
            return dx, dkv, dq, dk, None, None

        import triton

        dy2d = dy.reshape(tokens, 4 * d)
        if dy2d.stride(-1) != 1:
            dy2d = dy2d.contiguous()

        dx = (
            torch.empty(x_shape, dtype=x2d.dtype, device=x2d.device)
            if need_dx
            else torch.empty((0,), dtype=x2d.dtype, device=x2d.device)
        )
        dkv = (
            torch.empty(kv_shape, dtype=kv2d.dtype, device=kv2d.device)
            if need_dkv
            else torch.empty((0,), dtype=kv2d.dtype, device=kv2d.device)
        )

        _, scalar_kernel, grad_kernel = _load_kernels()
        bd, nw = _select_block_d(d)
        block_r = 32
        coefs = torch.empty((3, tokens, 4), dtype=torch.float32, device=x2d.device)
        scalar_kernel[(tokens,)](
            kv2d,
            dy2d,
            stats,
            coefs,
            tokens,
            kv2d.stride(0),
            dy2d.stride(0),
            clamp_value,
            d**-0.5,
            D=d,
            BLOCK_D=bd,
            num_warps=nw,
        )

        progs_r = triton.cdiv(tokens, block_r)
        dw_part = (
            torch.empty((progs_r, 4, d), dtype=torch.float32, device=x2d.device)
            if need_w
            else torch.empty((0,), dtype=torch.float32, device=x2d.device)
        )
        grad_kernel[(progs_r, triton.cdiv(d, bd))](
            x2d,
            kv2d,
            qwc,
            kwc,
            dy2d,
            stats,
            coefs,
            dx.view(tokens, 4 * d) if need_dx else dx,
            dkv.view(tokens, 5 * d) if need_dkv else dkv,
            dw_part,
            tokens,
            x2d.stride(0),
            x2d.stride(1),
            kv2d.stride(0),
            dy2d.stride(0),
            D=d,
            BLOCK_D=bd,
            BLOCK_R=block_r,
            NEED_DX=need_dx,
            NEED_DKV=need_dkv,
            NEED_W_GRAD=need_w,
            num_warps=nw,
        )
        if need_w:
            dw = dw_part.sum(dim=0)
            dq = (dw * kwc.float()).contiguous().to(qwc.dtype) if ctx.needs_input_grad[2] else None
            dk = (dw * qwc.float()).contiguous().to(kwc.dtype) if ctx.needs_input_grad[3] else None
        else:
            dq = None
            dk = None
        return dx if need_dx else None, dkv if need_dkv else None, dq, dk, None, None


def fused_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
) -> torch.Tensor:
    """Compute the 4-stream Engram gate via fused Triton kernels."""
    return _FusedEngramGate.apply(x, kv, q_weight, k_weight, float(eps), float(clamp_value))
