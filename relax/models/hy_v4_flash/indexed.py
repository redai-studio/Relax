# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Streaming attention with causal group masks and a learned zero-value
sink."""

import torch
import triton
import triton.language as tl


@triton.jit
def _query_rows(
    Q,
    K,
    V,
    Mask,
    Sink,
    Y,
    L,
    DO,
    Delta,
    DQ,
    T,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BWD: tl.constexpr,
):
    h = tl.program_id(1)
    m = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, D)
    ix = (m[:, None] * H + h) * D + d[None, :]
    q = tl.load(Q + ix, m[:, None] < T, 0.0)
    a = tl.zeros([M, D], tl.float32)
    if BWD:
        dy = tl.load(DO + ix, m[:, None] < T, 0.0)
        lse = tl.load(L + m * H + h, m < T, 0.0)
        dl = tl.load(Delta + m * H + h, m < T, 0.0)
    else:
        hi = tl.full([M], 0, tl.float32) + tl.load(Sink + h) * 1.4426950408889634
        denom = tl.full([M], 1, tl.float32)
    for col in range(0, (tl.program_id(0) + 1) * M, N):
        n = col + tl.arange(0, N)
        jx = (n[:, None] * H + h) * D + d[None, :]
        k = tl.load(K + jx, n[:, None] < T, 0.0)
        logits = tl.dot(q, tl.trans(k)) * 0.09016844005556021
        valid = (m[:, None] >= n[None, :]) & (m[:, None] < T)
        select = tl.load(Mask + m[:, None] * S + n[None, :] // G, valid, 0).to(tl.int1)
        logits = tl.where(valid & select, logits, -float("inf"))
        v = tl.load(V + jx, n[:, None] < T, 0.0)
        if BWD:
            prob = tl.exp2(logits - lse[:, None])
            ds = prob * (tl.dot(dy, tl.trans(v)) - dl[:, None]) * 0.0625
            a = tl.dot(ds.to(tl.bfloat16), k, a)
        else:
            top = tl.maximum(hi, tl.max(logits, 1))
            factor = tl.exp2(hi - top)
            prob = tl.exp2(logits - top[:, None])
            denom = denom * factor + tl.sum(prob, 1)
            a = tl.dot(prob.to(tl.bfloat16), v, a * factor[:, None])
            hi = top
    if BWD:
        tl.store(DQ + ix, a, m[:, None] < T)
    else:
        tl.store(Y + ix, a / denom[:, None], m[:, None] < T)
        tl.store(L + m * H + h, hi + tl.log2(denom), m < T)


@triton.jit
def _key_rows(
    Q,
    K,
    V,
    Mask,
    L,
    DO,
    Delta,
    DK,
    DV,
    T,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    h = tl.program_id(1)
    n = tl.program_id(0) * N + tl.arange(0, N)
    d = tl.arange(0, D)
    jx = (n[:, None] * H + h) * D + d[None, :]
    k = tl.load(K + jx, n[:, None] < T, 0.0)
    v = tl.load(V + jx, n[:, None] < T, 0.0)
    dk = tl.zeros([N, D], tl.float32)
    dv = tl.zeros([N, D], tl.float32)
    for row in range(tl.program_id(0) * N, T, M):
        m = row + tl.arange(0, M)
        ix = (m[:, None] * H + h) * D + d[None, :]
        q = tl.load(Q + ix, m[:, None] < T, 0.0)
        dy = tl.load(DO + ix, m[:, None] < T, 0.0)
        lse = tl.load(L + m * H + h, m < T, 0.0)
        dl = tl.load(Delta + m * H + h, m < T, 0.0)
        logits = tl.dot(k, tl.trans(q)) * 0.09016844005556021
        valid = (n[:, None] <= m[None, :]) & (m[None, :] < T)
        select = tl.load(Mask + m[None, :] * S + n[:, None] // G, valid, 0).to(tl.int1)
        prob = tl.exp2(tl.where(valid & select, logits - lse[None, :], -float("inf")))
        dv = tl.dot(prob.to(tl.bfloat16), dy, dv)
        ds = prob * (tl.dot(v, tl.trans(dy)) - dl[None, :]) * 0.0625
        dk = tl.dot(ds.to(tl.bfloat16), q, dk)
    tl.store(DK + jx, dk, n[:, None] < T)
    tl.store(DV + jx, dv, n[:, None] < T)


class Indexed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, sink, group, cache, doc):
        t, h, d = q.shape
        assert d == 256 and q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert (
            q.shape == k.shape == v.shape
            and mask.is_contiguous()
            and mask.shape[0] == t
            and mask.shape[1] * group >= t
        )
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        key = ("attention", doc)
        if cache is not None and key in cache:
            out, lse = cache.pop(key)
        else:
            out = torch.empty_like(q)
            lse = torch.empty((t, h), device=q.device, dtype=torch.float32)
            _query_rows[(triton.cdiv(t, 64), h)](
                q,
                k,
                v,
                mask,
                sink,
                out,
                lse,
                None,
                None,
                None,
                t,
                mask.shape[1],
                h,
                d,
                group,
                64,
                64,
                False,
                num_warps=8,
                num_stages=1,
            )
            if cache is not None:
                cache[key] = out, lse
        ctx.save_for_backward(q, k, v, mask, sink, out, lse)
        ctx.group = group
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, mask, sink, out, lse = ctx.saved_tensors
        t, h, d = q.shape
        dy = grad.contiguous()
        delta = (out.float() * dy.float()).sum(-1)
        dq, dk, dv = [torch.empty_like(q) for _ in range(3)]
        ds = -((sink[None, :] * 1.4426950408889634 - lse).exp2() * delta).sum(0)
        _query_rows[(triton.cdiv(t, 64), h)](
            q,
            k,
            v,
            mask,
            sink,
            out,
            lse,
            dy,
            delta,
            dq,
            t,
            mask.shape[1],
            h,
            d,
            ctx.group,
            64,
            64,
            True,
            num_warps=8,
            num_stages=1,
        )
        _key_rows[(triton.cdiv(t, 64), h)](
            q, k, v, mask, lse, dy, delta, dk, dv, t, mask.shape[1], h, d, ctx.group, 64, 64, num_warps=8, num_stages=1
        )
        return dq, dk, dv, None, ds, None, None, None
