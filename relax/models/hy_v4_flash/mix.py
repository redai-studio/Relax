# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import triton
import triton.language as tl


@triton.jit
def _mix(
    Out, Prob, Inv, Result, Grad, DOut, DProb, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, BWD: tl.constexpr
):
    i = tl.program_id(0)
    k = tl.arange(0, K)
    rows = tl.load(Inv + i * K + k)
    weights = tl.load(Prob + i * K + k)
    if BWD:
        dp = tl.zeros((K, BLOCK), tl.float32)
    for j in tl.static_range(0, D, BLOCK):
        d = j + tl.arange(0, BLOCK)
        off = rows[:, None] * D + d[None, :]
        v = tl.load(Out + off).to(tl.float32)
        if BWD:
            dy = tl.load(Grad + i * D + d).to(tl.float32)
            dp += v * dy[None, :]
            tl.store(DOut + off, weights[:, None] * dy[None, :])
        else:
            tl.store(Result + i * D + d, tl.sum(v * weights[:, None], axis=0))
    if BWD:
        tl.store(DProb + i * K + k, tl.sum(dp, axis=1))


class Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, weights, inv):
        n, k = weights.shape
        d = values.size(1)
        assert d == 1536 and k == 16 and weights.is_contiguous() and values.is_contiguous()
        y = values.new_empty((n, d))
        _mix[(n,)](values, weights, inv, y, None, None, None, d, k, 256, False)
        ctx.save_for_backward(values, weights, inv)
        return y

    @staticmethod
    def backward(ctx, grad):
        v, w, inv = ctx.saved_tensors
        dv, dw = torch.empty_like(v), torch.empty_like(w)
        _mix[(len(w),)](v, w, inv, None, grad.contiguous(), dv, dw, v.size(1), w.size(1), 256, True)
        return dv, dw, None


class Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, inv, k):
        ctx.save_for_backward(inv)
        ctx.k = k
        return x.index_select(0, order // k)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        return g.index_select(0, inv).view(-1, ctx.k, g.size(1)).sum(1), None, None, None


class Permute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, order)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        return g.index_select(0, inv), None, None


@triton.jit
def _swi(X, Y, DY, DX, C: tl.constexpr, B: tl.constexpr, W: tl.constexpr, BACK: tl.constexpr):
    # The concatenated gate/up matrix crosses 2**31 elements when an
    # expert rank receives more than 699050 assignments.
    p = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    off = p + (p // W) * W
    a = tl.load(X + off).to(tl.float32)
    b = tl.load(X + off + W).to(tl.float32)
    g = tl.minimum(a, C)
    u = tl.maximum(-C, tl.minimum(b, C))
    s = tl.sigmoid(g)
    z = (g * s).to(tl.bfloat16).to(tl.float32)
    if BACK:
        dy = tl.load(DY + p).to(tl.float32)
        da = (dy * u).to(tl.bfloat16).to(tl.float32) * s * (1 + g * (1 - s))
        tl.store(DX + off, tl.where(a <= C, da, 0.0))
        tl.store(DX + off + W, tl.where(tl.abs(b) <= C, dy * z, 0.0))
    else:
        tl.store(Y + p, z * u)


class Swi(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c):
        assert x.shape[1] == 3072 and x.is_contiguous()
        y = x.new_empty((x.shape[0], 1536))
        _swi[(y.numel() // 512,)](x, y, None, None, c, 512, 1536, False)
        ctx.save_for_backward(x)
        ctx.c = c
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        out = torch.empty_like(x)
        _swi[(dy.numel() // 512,)](x, None, dy.contiguous(), out, ctx.c, 512, 1536, True)
        return out, None


@triton.jit
def _combine_grad(Out, Prob, Rows, Grad, DOut, DProb, N, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    # Match mix._mix's 16 x 256 tile and FP32 reduction tree. Rows here are
    # in expert order, so each one loads its own source token and weight.
    r = tl.program_id(0) * K + tl.arange(0, K)
    valid = r < N
    slot = tl.load(Rows + r, mask=valid, other=0)
    weights = tl.load(Prob + slot)
    dp = tl.zeros((K, BLOCK), tl.float32)
    for j in tl.static_range(0, D, BLOCK):
        d = j + tl.arange(0, BLOCK)
        # A skewed owner can receive over 2**31 BF16 elements.
        off = r[:, None].to(tl.int64) * D + d[None, :]
        v = tl.load(Out + off, mask=valid[:, None], other=0).to(tl.float32)
        dy = tl.load(Grad + (slot[:, None] // K) * D + d[None, :]).to(tl.float32)
        dp += v * dy
        tl.store(DOut + off, weights[:, None] * dy, mask=valid[:, None])
    tl.store(DProb + r, tl.sum(dp, axis=1), mask=valid)


def combine_grads(out, weights, rows, gathered):
    dout = torch.empty_like(out)
    dp = weights.new_empty(len(rows))
    if len(rows):
        _combine_grad[(triton.cdiv(len(rows), 16),)](out, weights, rows, gathered, dout, dp, len(rows), 1536, 16, 256)
    return dout, dp
