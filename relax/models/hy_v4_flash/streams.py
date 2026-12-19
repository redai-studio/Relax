# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""HY4 four-stream mixing and residual updates without expanded FP32
buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _streams(X, Gate, Branch, Y, DY, DX, DG, D: tl.constexpr, B: tl.constexpr, POST: tl.constexpr, BACK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    channel = tl.arange(0, 4)
    col = tile * B + tl.arange(0, B)
    offset = (4 * row + channel[:, None]) * D + col[None, :]
    gate = tl.load(Gate + 4 * row + channel)
    if BACK:
        if POST:
            grad = tl.load(DY + offset).to(tl.float32)
            x = tl.load(Branch + row * D + col).to(tl.float32)
            tl.store(DX + row * D + col, tl.sum(grad * gate[:, None], axis=0))
            product = grad * x[None, :]
        else:
            grad = tl.load(DY + row * D + col).to(tl.float32)
            x = tl.load(X + offset).to(tl.float32)
            tl.store(DX + offset, grad[None, :] * gate[:, None])
            product = x * grad[None, :]
        tl.store(DG + (row * (D // B) + tile) * 4 + channel, tl.sum(product, axis=1))
    else:
        x = tl.load(X + offset).to(tl.float32)
        if POST:
            branch = tl.load(Branch + row * D + col).to(tl.float32)
            tl.store(Y + offset, x + gate[:, None] * branch[None, :])
        else:
            tl.store(Y + row * D + col, tl.sum(x * gate[:, None], axis=0))


class StreamMix(torch.autograd.Function):
    """Collapse streams before a block, or add its output to each stream."""

    @staticmethod
    def forward(ctx, x, gate, branch):
        n, c, d = x.shape
        assert c == 4 and d == 3072 and gate.shape == (n, c)
        post = branch is not None
        if post:
            assert branch.shape == (n, d)
            branch = branch.contiguous()
        gate = gate.contiguous()
        y = x.new_empty(x.shape if post else (n, d))
        _streams[(n, d // 1024)](
            x.contiguous(), gate, branch, y, None, None, None, d, 1024, post, False, enable_fp_fusion=False
        )
        ctx.save_for_backward(branch if post else x, gate)
        ctx.post = post
        return y

    @staticmethod
    def backward(ctx, grad):
        value, gate = ctx.saved_tensors
        n, d = value.size(0), value.size(-1)
        dv = value.new_empty(value.shape)
        partial = gate.new_empty(n, d // 1024, 4)
        _streams[(n, d // 1024)](
            None if ctx.post else value.contiguous(),
            gate,
            value if ctx.post else None,
            None,
            grad.contiguous(),
            dv,
            partial,
            d,
            1024,
            ctx.post,
            True,
        )
        dg = partial.sum(1)
        return (grad, dg, dv) if ctx.post else (dv, dg, None)


@triton.jit
def _promote_and_normalize(X, F, Inv, eps):
    row = tl.program_id(0).to(tl.int64)
    sums = tl.full((4096,), 0.0, tl.float32)
    for j in tl.static_range(0, 12288, 4096):
        off = row * 12288 + j + tl.arange(0, 4096)
        x = tl.load(X + off).to(tl.float32)
        tl.store(F + off, x)
        sums += x * x
    tl.store(Inv + row, tl.rsqrt(tl.sum(sums, 0) / 12288 + eps))


@triton.jit
def _gate_backward(X, DX, Coef, Out):
    tile = tl.program_id(0).to(tl.int64)
    off = tile * 1024 + tl.arange(0, 1024)
    x = tl.load(X + off)
    dx = tl.load(DX + off)
    k = tl.load(Coef + tile // 12)
    tl.store(Out + off, dx + x * k)


class StreamProjection(torch.autograd.Function):
    """Project all streams in FP32 and apply the inverse RMS per token."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        assert x.shape[1:] == (4, 3072) and x.dtype == torch.bfloat16
        values = weight.new_empty(len(x), 12288)
        inv = weight.new_empty(len(x), 1)
        _promote_and_normalize[(len(x),)](x.contiguous(), values, inv, eps, num_warps=8)
        logits = values @ weight.T
        ctx.save_for_backward(values, weight, inv, logits)
        return logits * inv

    @staticmethod
    def backward(ctx, grad):
        x, weight, inv, logits = ctx.saved_tensors
        # d(inv)/dx = -x * inv**3 / width, shared across all gate logits.
        coeff = -(grad * logits).sum(-1, keepdim=True) * inv.pow(3) / x.size(1)
        dy = grad * inv
        dx = torch.empty((len(x), 4, 3072), dtype=torch.bfloat16, device=x.device)
        _gate_backward[(len(x) * 12,)](x, dy @ weight, coeff, dx)
        return dx, dy.T @ x, None
