# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rearrange HY4 projections and apply interleaved query RoPE."""

from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import Tensor

from .routing import _Exchange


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


@triton.jit
def _pack_absorbed_query(
    Plain,
    Tail,
    Cos,
    Sin,
    Out,
    N,
    P_ROW,
    P_HEAD,
    T_ROW,
    T_HEAD,
    T_DIM,
    HEADS: tl.constexpr,
    BACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Consecutive programs cover adjacent heads of the same token tile.
    pid = tl.program_id(0)
    head = (pid % HEADS).to(tl.int64)
    row = (pid // HEADS * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    valid = row < N
    dst = row * HEADS + head
    if not BACK:
        d = tl.arange(0, 512)
        src = row * P_ROW + head * P_HEAD
        body = tl.load(Plain + src[:, None] + d[None, :], valid[:, None], 0)
        tl.store(Out + dst[:, None] * 576 + d[None, :], body, valid[:, None])

    r = tl.arange(0, 64)
    base = row * T_ROW + head * T_HEAD
    tail = tl.load(Tail + base[:, None] + r[None, :] * T_DIM, valid[:, None], 0)
    col = row[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(Cos + col, valid[:, None], 0)
    s = tl.load(Sin + col, valid[:, None], 0)
    if BACK:
        s = -s
        offset = dst * 64
    else:
        offset = dst * 576 + 512
    a, b = tl.split(tl.reshape(tail.to(tl.float32), (BLOCK, 32, 2)))
    rotated = tl.join(a * c - b * s, a * s + b * c)
    tl.store(Out + offset[:, None] + r[None, :], tl.reshape(rotated, (BLOCK, 64)), valid[:, None])


class AbsorbedQuery(torch.autograd.Function):
    """Pack the head-major BMM and rotate the strided query tail directly into
    MLA layout."""

    @staticmethod
    def forward(ctx: Any, plain: Tensor, qr: Tensor, angles: Tensor) -> Tensor:
        n, heads, _ = plain.shape
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        out = plain.new_empty(n, heads, 576)
        _pack_absorbed_query[(triton.cdiv(n, 8) * heads,)](
            plain,
            qr,
            cos,
            sin,
            out,
            n,
            *plain.stride()[:2],
            *qr.stride(),
            heads,
            False,
            8,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(cos, sin)
        return out

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple:
        cos, sin = ctx.saved_tensors
        n, heads, _ = grad.shape
        # CatBackward returns a view for the body. Only materialize the transposed rotation.
        tail = grad[..., 512:]
        dqr = grad.new_empty(n, heads, 64)
        _pack_absorbed_query[(triton.cdiv(n, 8) * heads,)](
            None,
            tail,
            cos,
            sin,
            dqr,
            n,
            0,
            0,
            *tail.stride(),
            heads,
            True,
            8,
            num_warps=2,
            enable_fp_fusion=False,
        )
        return grad[..., :512], dqr, None


_HALO = 511


def _exchange_windows(
    k: Tensor, v: Tensor, half: int, cp: dist.ProcessGroup, reverse: bool
) -> tuple[Tensor, Tensor | None]:
    """Forward sends local tails.

    The transpose sends gradients of the received halos.
    """
    rank, size = cp.rank(), cp.size()
    sizes = [int(abs(j - rank) == 1) for j in range(size)]
    first = half + (_HALO if rank else 0)
    last = rank == size - 1
    # Both directions use ascending peer order. Rank zero has no left peer.
    starts = []
    if rank:
        starts.append(0 if reverse else len(k) - _HALO)
    if not last:
        starts.append(first if reverse else first - _HALO)
    send = k.new_empty(len(starts), _HALO, k.size(1), 512)
    for block, start in zip(send, starts, strict=True):
        torch.cat((k[start : start + _HALO], v[start : start + _HALO]), dim=-1, out=block)
    received = _Exchange.apply(send, sizes, sizes, cp)
    # The innermost rank connects its two runs locally.
    if last:
        start = first if reverse else first - _HALO
        right = torch.cat((k[start : start + _HALO], v[start : start + _HALO]), dim=-1)
    else:
        right = received[-1]
    return right, received[0] if rank else None


class WindowQKV(torch.autograd.Function):
    """One projection gradient buffer across documents, separate contiguous FA4
    inputs per document."""

    @staticmethod
    def forward(
        ctx: Any,
        query: Tensor,
        kv: Tensor,
        rope: Tensor,
        angles: Tensor,
        lengths: tuple[int, ...],
        cp: dist.ProcessGroup,
    ) -> tuple[Tensor, ...]:

        _, heads, _ = query.shape
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        query, kv, rope = query.contiguous(), kv.contiguous(), rope.contiguous()
        left = _HALO if cp.rank() else 0
        outputs = []
        base = 0
        for length in lengths:
            half = length // 2
            q = query.new_empty(length, heads, 256)
            k = query.new_empty(length + left + _HALO, heads, 256)
            v = torch.empty_like(k)
            # Each half is contiguous. Offset the destination pointers once
            # per run so the native layout writes around the reserved halos.
            for src, dst in ((0, left), (half, left + half + _HALO)):
                rows = slice(base + src, base + src + half)
                _layout[(half, heads // 8)](
                    query[rows],
                    kv[rows],
                    rope[rows],
                    cos[rows],
                    sin[rows],
                    q[src:],
                    k[dst:],
                    v[dst:],
                    heads,
                    False,
                    enable_fp_fusion=False,
                )
            right, previous = _exchange_windows(k, v, half, cp, False)
            for start, block in ((0, previous), (left + half, right)):
                if block is not None:
                    k[start : start + _HALO].copy_(block[..., :256])
                    v[start : start + _HALO].copy_(block[..., 256:])
            del right, previous, block
            outputs.extend((q, k, v))
            base += length
        ctx.save_for_backward(cos, sin)
        ctx.lengths, ctx.cp = lengths, cp
        return tuple(outputs)

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple:

        cos, sin = ctx.saved_tensors
        n, heads = len(cos), grads[0].size(1)
        dx = grads[0].new_empty(n, heads, 256)
        dkv = dx.new_empty(n, heads, 448)
        drope = dx.new_empty(n, 64)
        left = _HALO if ctx.cp.rank() else 0

        def unpack(start: int, dq: Tensor, dk: Tensor, dv: Tensor) -> None:
            if not len(dq):
                return
            rows = slice(start, start + len(dq))
            _layout[(len(dq), heads // 8)](
                dx[rows],
                dkv[rows],
                None,
                cos[rows],
                sin[rows],
                dq.contiguous(),
                dk.contiguous(),
                dv.contiguous(),
                heads,
                True,
                enable_fp_fusion=False,
            )
            torch.sum(dk[:, :, 192:], 1, out=drope[rows])

        base = n
        for j in reversed(range(len(ctx.lengths))):
            length = ctx.lengths[j]
            base -= length
            half = length // 2
            dq, dk, dv = grads[3 * j : 3 * j + 3]
            first, second = _exchange_windows(dk, dv, half, ctx.cp, True)
            for i, extra in enumerate((first, second)):
                src = i * half
                dst = left + i * (half + _HALO)
                body = half - _HALO if extra is not None else half
                unpack(base + src, dq[src : src + body], dk[dst : dst + body], dv[dst : dst + body])
                if extra is not None:
                    # Each sent row has exactly one extra contribution. Round the
                    # sum in BF16 before the native RoPE head reduction. Never
                    # mutate Flash4's gradients or materialize a full unpadded KV.
                    tail = slice(dst + body, dst + half)
                    unpack(
                        base + src + body,
                        dq[src + body : src + half],
                        dk[tail] + extra[..., :256],
                        dv[tail] + extra[..., 256:],
                    )
            del first, second, extra
        return dx, dkv, drope, None, None, None
