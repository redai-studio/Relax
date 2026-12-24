# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Four-stream Engram gate with FP32 reductions and BF16 activations."""

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _reduce(acc):
    # Match the four accumulators per lane of the CUDA row reduction.
    even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return tl.sum(a + b + c + d, 0)


@triton.jit
def _gate_stats(x, kv, weight, xx, kk, dot):
    # KV stores four independent keys followed by one shared value.
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    x2 = tl.full((128,), 0.0, tl.float32)
    k2 = tl.full((128,), 0.0, tl.float32)
    cross = tl.full((128,), 0.0, tl.float32)
    for tile in tl.range(40, loop_unroll_factor=4):
        idx = tile * 128 + col
        h = tl.load(x + row * 5120 + idx).to(tl.float32)
        k = tl.load(kv + (row + row // 4) * 5120 + idx).to(tl.float32)
        w = tl.load(weight + row % 4 * 5120 + idx)
        x2 += h * h
        k2 += k * k
        cross += h * w * k
    tl.store(xx + row, _reduce(x2) * (1.0 / 5120))
    tl.store(kk + row, _reduce(k2) * (1.0 / 5120))
    tl.store(dot + row, _reduce(cross))


@triton.jit
def _gate_apply(x, kv, gate, out):
    row = tl.program_id(0)
    col = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    h = tl.load(x + row * 5120 + col).to(tl.float32)
    v = tl.load(kv + (row // 4 * 5 + 4) * 5120 + col).to(tl.float32)
    g = tl.load(gate + row)
    tl.store(out + row * 5120 + col, h + g * v)


@triton.jit
def _gate_dg(dy, kv, dg):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    acc = tl.full((128,), 0.0, tl.float32)
    for tile in tl.range(40, loop_unroll_factor=4):
        idx = tile * 128 + col
        g = tl.load(dy + row * 5120 + idx).to(tl.float32)
        v = tl.load(kv + (row // 4 * 5 + 4) * 5120 + idx).to(tl.float32)
        acc += g * v
    tl.store(dg + row, _reduce(acc))


@triton.jit
def _gate_grad(x, kv, weight, gate, dy, dxx, dkk, dc, dx, dkv, dw):
    row = tl.program_id(0)
    col = tl.program_id(1) * 512 + tl.arange(0, 512)
    dv = tl.full((512,), 0.0, tl.float32)
    for i in tl.static_range(4):
        r = row * 4 + i
        idx = r * 5120 + col
        kidx = (row * 5 + i) * 5120 + col
        h = tl.load(x + idx).to(tl.float32)
        k = tl.load(kv + kidx).to(tl.float32)
        w = tl.load(weight + i * 5120 + col)
        g = tl.load(dy + idx).to(tl.float32)
        dk = tl.load(dc + r)
        dv += tl.load(gate + r) * g
        dh = g + (dk * k) * w + (2.0 * h) * tl.load(dxx + r)
        ds = dk * (h * w) + (2.0 * k) * tl.load(dkk + r)
        tl.store(dx + idx, dh)
        tl.store(dkv + kidx, ds)
        tl.store(dw + idx, (dk * k) * h)
    tl.store(dkv + (row * 5 + 4) * 5120 + col, dv)


def _gate(xx, kk, cross, eps, clamp):
    rstd = torch.rsqrt(xx + eps) * torch.rsqrt(kk + eps)
    dot = cross * rstd * 5120**-0.5
    return torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp).sqrt(), dot))


class EngramGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, kv, weight, eps, clamp):
        xx, kk, cross = weight.new_empty(3, x.numel() // 5120).unbind(0)
        n = xx.numel()
        _gate_stats[(n,)](x, kv, weight, xx, kk, cross, num_warps=1, enable_fp_fusion=False)
        gate = _gate(xx, kk, cross, eps, clamp)
        out = torch.empty_like(x)
        _gate_apply[(n, 5)](x, kv, gate, out, enable_fp_fusion=False)
        ctx.save_for_backward(x, kv, weight, xx, kk, cross, gate)
        ctx.eps, ctx.clamp = eps, clamp
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx: Any, dy):
        x, kv, weight, xx, kk, cross, gate = ctx.saved_tensors
        dy = dy.contiguous()
        n = gate.numel()
        dg = torch.empty_like(gate)
        _gate_dg[(n,)](dy, kv, dg, num_warps=1, enable_fp_fusion=False)
        # Differentiate only the scalar gate per stream. This preserves PyTorch's
        # clamp and sign derivatives without saving full-width FP32 activations.
        with torch.enable_grad():
            stats = [t.detach().requires_grad_(True) for t in (xx, kk, cross)]
            dxx, dkk, dc = torch.autograd.grad(_gate(*stats, ctx.eps, ctx.clamp), stats, dg)
        dx, dkv = torch.empty_like(x), torch.empty_like(kv)
        dw = torch.empty_like(x, dtype=torch.float32)
        _gate_grad[(n // 4, 10)](
            x, kv, weight, gate, dy, dxx / 5120, dkk / 5120, dc, dx, dkv, dw, enable_fp_fusion=False
        )
        return dx, dkv, dw.sum((0, 1)), None, None
