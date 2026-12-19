# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rearrange HY4 projections and apply interleaved query RoPE."""

import torch
import triton
import triton.language as tl


@triton.jit
def _layout(Query, KV, Rope, Cos, Sin, Q, K, V, H: tl.constexpr, BACK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = row * H + tl.program_id(1) * 8 + tl.arange(0, 8)
    d = tl.arange(0, 256)
    i = head[:, None] * 256 + d[None, :]
    j = head[:, None] * 448 + d[None, :]
    r = tl.arange(0, 64)
    tail = head[:, None] * 256 + 192 + r[None, :]
    col = row * 32 + tl.arange(0, 32)
    c = tl.load(Cos + col)
    s = tl.load(Sin + col)
    if BACK:
        t = tl.load(Q + tail)
        s = -s
        tl.store(Query + i, tl.load(Q + i, d[None, :] < 192, 0), d[None, :] < 192)
        tl.store(KV + j, tl.load(K + i, d[None, :] < 192, 0), d[None, :] < 192)
        tl.store(KV + j + 192, tl.load(V + i))
        dest = Query
    else:
        t = tl.load(Query + tail)
        tl.store(Q + i, tl.load(Query + i, d[None, :] < 192, 0), d[None, :] < 192)
        tl.store(K + i, tl.load(KV + j, d[None, :] < 192, 0), d[None, :] < 192)
        tl.store(K + tail, tl.load(Rope + row * 64 + r)[None, :])
        tl.store(V + i, tl.load(KV + j + 192))
        dest = Q
    a, b = tl.split(tl.reshape(t.to(tl.float32), (8, 32, 2)))
    rotated = tl.join(a * c[None, :] - b * s[None, :], a * s[None, :] + b * c[None, :])
    tl.store(dest + tail, tl.reshape(rotated, (8, 64)))


class PackedQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, kv, rope, angles):
        n, h, d = query.shape
        assert d == 256 and h % 8 == 0 and kv.shape == (n, h, 448)
        assert rope.shape == (n, 64) and angles.shape == (n, 32)
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        q, k, v = [query.new_empty(query.shape) for _ in range(3)]
        _layout[(n, h // 8)](
            query.contiguous(), kv.contiguous(), rope.contiguous(), cos, sin, q, k, v, h, False, enable_fp_fusion=False
        )
        ctx.save_for_backward(cos, sin)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        n, h, _ = dq.shape
        dx = dq.new_empty(dq.shape)
        dkv = dq.new_empty(n, h, 448)
        _layout[(n, h // 8)](
            dx, dkv, None, cos, sin, dq.contiguous(), dk.contiguous(), dv.contiguous(), h, True, enable_fp_fusion=False
        )
        return dx, dkv, dk[:, :, 192:].sum(1), None
