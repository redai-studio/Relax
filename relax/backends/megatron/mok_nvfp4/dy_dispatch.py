# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Recover one routing probability per routed row.

Retain the reference weighted BF16 rounding.
"""

import triton
import triton.language as tl

from .kernels import _expert, _ptr, _rht


@triton.jit
def _pair_max(x):
    a, b = tl.split(x)
    return tl.abs(a) + tl.abs(b)


@triton.jit
def _max_h4(x, BC: tl.constexpr):
    a, b = tl.split(tl.reshape(x, (BC, 2, 2)))
    return tl.maximum(_pair_max(a + b), _pair_max(a - b))


@triton.jit
def _max_h8(x, BC: tl.constexpr):
    a, b = tl.split(tl.reshape(x, (BC, 4, 2)))
    return tl.maximum(_max_h4(a + b, BC), _max_h4(a - b, BC))


@triton.jit
def _max_h16(x, BC: tl.constexpr):
    a, b = tl.split(tl.reshape(x, (BC, 8, 2)))
    return tl.maximum(_max_h8(a + b, BC), _max_h8(a - b, BC))


@triton.jit
def dispatch_metadata(
    Peers,
    Slots,
    Srcs,
    Psrc,
    Ends,
    Addresses,
    Pout,
    E: tl.constexpr,
    TOP: tl.constexpr,
    WIDTH: tl.constexpr,
    WEIGHTED: tl.constexpr,
    POINTERS: tl.constexpr,
    B: tl.constexpr,
):
    count = tl.load(Ends + E - 1)
    for tile in range(tl.program_id(0), tl.cdiv(count, B), tl.num_programs(0)):
        rows = tile * B + tl.arange(0, B)
        peer = tl.load(Peers + rows, rows < count, -1)
        slot = tl.maximum(tl.load(Slots + rows, rows < count, 0), 0)
        if WEIGHTED:
            prob = _ptr(Psrc, tl.maximum(peer, 0), tl.float32)
            p = tl.load(prob + slot, peer >= 0, 0.0)
            tl.store(Pout + rows, p, rows < count)
        if POINTERS:
            base = tl.load(Srcs + tl.maximum(peer, 0))
            address = base + (slot // TOP).to(tl.int64) * (2 * WIDTH)
            tl.store(Addresses + rows, tl.where(peer >= 0, address, 0), rows < count)


@triton.jit
def _stage_scale(Srcs, Cache, OFFSET: tl.constexpr, NS: tl.constexpr, B: tl.constexpr):
    job = tl.program_id(0)
    peer = job % 8
    offset = (job // 8) * B + tl.arange(0, B)
    src = tl.multiple_of(tl.load(Srcs + peer).to(tl.pointer_type(tl.bfloat16)), 8)
    tl.store(Cache + peer * NS + offset, tl.load(src + OFFSET + offset))


def stage_scales(workspace, peers, wire: int, *, weighted: bool):
    """Read all eight contiguous scale arrays once into the unused tail of the
    local FP8 wire."""
    buf = workspace.d_y_buffer if weighted else workspace.x_buffer
    n, h = workspace.num_local_tokens, workspace.hidden_size
    if workspace.ep_size != 8 or wire != (256 if weighted else 128) or h % wire or n * h % (wire * 2048):
        raise ValueError("Expected the EP8 FP8 transport geometry")
    offset = n * (h // 2)
    count = n * (h // wire)
    # The published wire uses offset BF16 words for the FP8 payload, then count for scales.
    cache = buf.view(-1)[offset + count : offset + 9 * count]
    if cache.numel() != 8 * count:
        raise ValueError("Insufficient FP8 wire scratch space for scales")
    _stage_scale[(8 * (count // 2048),)](peers, cache, OFFSET=offset, NS=count, B=2048, num_warps=4, num_stages=1)
    return cache


@triton.jit
def _dy_amax(
    Peers,
    Slots,
    Srcs,
    Psrc,
    Ends,
    Out,
    Pout,
    Rmax,
    Cmax,
    Cache,
    TOKENS: tl.constexpr,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    TOP: tl.constexpr,
    WIDTH: tl.constexpr,
    WEIGHTED: tl.constexpr,
    ROW: tl.constexpr,
    COLUMN: tl.constexpr,
    SIGN_MASK: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    ALIGNED_SOURCE: tl.constexpr = False,
    PREPARED: tl.constexpr = 0,
    WIRE: tl.constexpr = 0,
):
    """Stage raw BF16 rows while reducing the full-expert post-RHT amax.

    Expert segments are padded to 256 rows, so an H16 tile never crosses an
    expert boundary. TE still receives raw input and applies RHT during
    packing.
    """
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), (count // BR) * (WIDTH // BC), tl.num_programs(0)):
        tile, feature = job // (WIDTH // BC), job % (WIDTH // BC)
        rr = tl.arange(0, BR)
        rows = tile * BR + rr
        cols = feature * BC + tl.arange(0, BC)
        tl.static_assert((PREPARED == 1 or not WEIGHTED) and WIDTH % BC == 0 and BC % WIRE == 0)
        peer = tl.load(Peers + rows)
        token = tl.maximum(tl.load(Slots + rows), 0) // TOP
        base = tl.load(Srcs + tl.maximum(peer, 0))
        raw = tl.multiple_of(base.to(tl.pointer_type(tl.uint8)), 16)
        scales = Cache + tl.maximum(peer, 0) * (TOKENS * (WIDTH // WIRE))
        fp = tl.load(raw[:, None] + token[:, None] * WIDTH + cols[None, :], peer[:, None] >= 0, 0)
        groups = feature * (BC // WIRE) + tl.arange(0, BC // WIRE)
        s = tl.load(
            scales[:, None] + token[:, None] * (WIDTH // WIRE) + groups[None, :],
            peer[:, None] >= 0,
            0.0,
        ).to(tl.float32)
        vec = tl.reshape(fp.to(tl.float8e4nv, bitcast=True).to(tl.float32), (BR, BC // WIRE, WIRE))
        x = tl.reshape(vec * s[:, :, None], (BR, BC)).to(tl.bfloat16).to(tl.float32)
        if WEIGHTED:
            p = tl.load(Pout + rows)
            x = (x * p[:, None]).to(tl.bfloat16).to(tl.float32)
        tl.store(Out + rows.to(tl.int64)[:, None] * WIDTH + cols[None, :], x)
        expert = _expert(Ends, tile * BR, E, EPAD)
        if ROW:
            tl.atomic_max(Rmax + expert, tl.max(tl.max(tl.abs(x), 1), 0), sem="relaxed")
        if COLUMN:
            if BR == 16:
                # A column only contributes its largest magnitude. The last pair
                # obeys max(abs(a+b), abs(a-b)) = abs(a)+abs(b). BF16 rounding
                # is monotone, so we round just the maximum for finite inputs.
                signed = tl.where(((SIGN_MASK >> rr) & 1)[:, None] != 0, -x, x)
                peak = (tl.max(_max_h16(tl.trans(signed), BC), 0) * 0.25).to(tl.bfloat16).to(tl.float32)
            else:
                rotated = _rht(x, rr, BR, BC, SIGN_MASK).to(tl.bfloat16).to(tl.float32)
                peak = tl.max(tl.max(tl.abs(rotated), 1), 0)
            tl.atomic_max(Cmax + expert, peak, sem="relaxed")


@triton.jit
def _encode_dy(DY, Byte, Scale, STRIDE, N: tl.constexpr, H: tl.constexpr, G: tl.constexpr, NR: tl.constexpr):
    for i in range(tl.program_id(0), N * (H // G) // NR, tl.num_programs(0)):
        blocks = i * NR + tl.arange(0, NR)
        col = tl.arange(0, G)
        offset = (blocks // (H // G))[:, None] * STRIDE + (blocks % (H // G))[:, None] * G + col[None, :]
        v = tl.load(DY + offset).to(tl.float32)
        mx = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30)
        inv = (mx * (1.0 / 448.0)).to(tl.bfloat16)
        tl.store(Scale + N * (H // 2) + blocks, inv)
        q = (v * (1.0 / inv.to(tl.float32))[:, None]).to(tl.float8e4nv)
        tl.store(Byte + blocks[:, None] * G + col[None, :], q.to(tl.uint8, bitcast=True))


def publish(w, dy, group):
    import torch

    buf = w.d_y_buffer
    n, h = w.num_local_tokens, w.hidden_size
    if (
        tuple(dy.shape) != (n, h)
        or h % 512
        or n * h % 4096
        or dy.stride(1) != 1
        or (n - 1) * dy.stride(0) + h > 2**31
        or dy.dtype != torch.bfloat16
        or not buf.is_contiguous()
        or buf.dtype != dy.dtype
        or buf.numel() != n * h
        or group != 256
    ):
        raise RuntimeError("Unsupported NVFP4 dY transport geometry")
    _encode_dy[(4096,)](
        dy, buf.view(torch.uint8), buf, dy.stride(0), N=n, H=h, G=group, NR=4096 // group, num_warps=4, num_stages=1
    )


@triton.jit
def _encode_x(
    X, Byte, Scale, Out, N: tl.constexpr, H: tl.constexpr, G: tl.constexpr, NR: tl.constexpr, LOCAL: tl.constexpr
):
    for i in range(tl.program_id(0), N * (H // G) // NR, tl.num_programs(0)):
        block = i * NR + tl.arange(0, NR)
        idx = block[:, None] * G + tl.arange(0, G)[None, :]
        x = tl.load(X + idx)
        v = x.to(tl.float32)
        vmax = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-30)
        scale = (vmax * (1.0 / 448.0)).to(tl.bfloat16)
        q = (v * tl.div_rn(1.0, scale.to(tl.float32))[:, None]).to(tl.float8e4nv)
        if LOCAL:
            tl.store(Out + idx, q.to(tl.float32) * scale[:, None].to(tl.float32))
        else:
            tl.store(Scale + N * (H // 2) + block, scale)
            tl.store(Byte + idx, q.to(tl.uint8, bitcast=True))


def publish_x(w, x, mode, *, local=False):
    import torch

    group = mode
    wire = w.x_buffer
    raw = w.d_y_buffer
    if (
        x.shape != (w.num_local_tokens, w.hidden_size)
        or w.hidden_size % 512
        or x.numel() % 4096
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or wire.numel() != x.numel()
        or raw.numel() != x.numel()
        or not wire.is_contiguous()
        or wire.dtype != x.dtype
        or raw.dtype != x.dtype
        or not raw.is_contiguous()
        or abs(raw.data_ptr() - wire.data_ptr()) < x.numel() * 2
        or mode != 128
    ):
        raise RuntimeError("Unsupported recompute X encoding or overlapping workspace")
    _encode_x[(4096,)](
        x,
        wire.view(torch.uint8),
        wire,
        wire,
        N=w.num_local_tokens,
        H=w.hidden_size,
        G=group,
        NR=4096 // group,
        LOCAL=local,
        num_warps=4,
        num_stages=1,
    )


@triton.jit
def _dg_amax(X, Ends, Rmax, Cmax, E: tl.constexpr, EPAD: tl.constexpr, WIDTH: tl.constexpr, BC: tl.constexpr):
    tl.static_assert(WIDTH % BC == 0)
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), count // 16 * (WIDTH // BC), tl.num_programs(0)):
        start = job // (WIDTH // BC) * 16
        row = tl.arange(0, 16)
        col = (job % (WIDTH // BC)) * BC + tl.arange(0, BC)
        x = tl.load(X + (start + row)[:, None].to(tl.int64) * WIDTH + col[None, :]).to(tl.float32)
        expert = _expert(Ends, start, E, EPAD)
        tl.atomic_max(Rmax + expert, tl.max(tl.abs(x)), sem="relaxed")
        signs = tl.where(((0xD7E8 >> row) & 1)[:, None] != 0, -x, x)
        peak = (tl.max(_max_h16(tl.trans(signs), BC), 0) * 0.25).to(tl.bfloat16).to(tl.float32)
        tl.atomic_max(Cmax + expert, peak, sem="relaxed")
