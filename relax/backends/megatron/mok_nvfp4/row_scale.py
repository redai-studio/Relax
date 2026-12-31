# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Per-route FP8 gain from an upper bound on the actual NVFP4 block dot
product."""

import torch
import triton
import triton.language as tl

from .kernels import _sf_index


@triton.jit
def _peer_row_scale(
    Sf,
    Alpha,
    Experts,
    Tiles,
    Peers,
    Slot,
    Dest,
    Coefficient,
    KB: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    H: tl.constexpr,
):
    count = tl.load(Tiles) * 256
    for t in range(tl.program_id(0), count // BR, tl.num_programs(0)):
        row = t * BR + tl.arange(0, BR)
        block = tl.arange(0, BC)
        idx = _sf_index(row[:, None], block[None, :], KB * 16)
        raw = tl.load(Sf + idx, block[None, :] < KB, 0)
        a = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        # E2M1 has magnitude <=6, a weight block scale <=448. Sum K/16 bounds.
        # 16 * 6 * 6 * 448 / 384 = 672. Leave margin to the E4M3 limit of 448.
        ceil = tl.maximum(672.0 * tl.sum(a, 1), 1.0)
        expert = tl.load(Experts + t * BR // 256)
        scale = tl.load(Alpha + expert) * ceil
        remote = tl.load(Peers + row)
        target = tl.load(Slot + row)
        addr = tl.load(Dest + tl.maximum(remote, 0)) + NUM_SLOTS * H
        inv = addr.to(tl.pointer_type(tl.float32))
        tl.store(Coefficient + row, tl.div_rn(1.0, ceil))
        tl.store(inv + tl.maximum(target, 0), scale, (remote >= 0) & (target >= 0))


def factors(run, sf, alpha, experts, tiles, peer, slot, dst, k, br):
    assert k in (run.f, 2 * run.f) and br in (16, 32, 64, 128) and run.cap % 256 == 0
    assert sf.numel() == run.cap * (k // 16) and sf.is_contiguous()
    assert run.w.hidden_size == run.h and run.h % 512 == 0
    factor = torch.empty(run.cap, device=run.device, dtype=torch.float32)
    _peer_row_scale[(run.sm * 8,)](
        sf.view(torch.uint8),
        alpha,
        experts,
        tiles,
        peer,
        slot,
        dst,
        factor,
        KB=k // 16,
        BR=br,
        BC=triton.next_power_of_2(k // 16),
        NUM_SLOTS=run.w.num_local_tokens * run.w.topk,
        H=run.h,
        num_warps=4,
        num_stages=1,
    )
    return factor


@triton.jit
def _combine_row_gain(
    Data, Inv, Top, Prob, Out, Flags, H: tl.constexpr, TOP: tl.constexpr, B: tl.constexpr, WEIGHTED: tl.constexpr
):
    t = tl.program_id(0) // (H // B)
    col = tl.program_id(0) % (H // B) * B + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    if Flags is not None:
        high = tl.full((B,), 0, tl.uint8)
        tl.static_assert(TOP <= 255)
    for k in tl.static_range(TOP):
        row = t * TOP + k
        valid = tl.load(Top + row) >= 0
        raw = tl.load(Data + row.to(tl.int64) * H + col, valid, 0)
        s = tl.load(Inv + row, valid, 0.0)
        if Flags is not None:
            # Count E4M3 magnitudes 126 and 127 in four byte lanes at once.
            # Clearing sign and bit 0 before adding 2 prevents carries between lanes.
            high = tl.inline_asm_elementwise(
                asm="""{
                    .reg .b32 a, v;
                    and.b32 a, $1, 0x7e7e7e7e;
                    add.u32 v, a, 0x02020202;
                    shr.u32 a, v, 7;
                    and.b32 v, a, 0x01010101;
                    add.u32 $0, v, $2;
                }""",
                constraints="=r,r,r",
                dtype=tl.uint8,
                is_pure=True,
                pack=4,
                args=[raw, high],
            )
        if WEIGHTED:
            s *= tl.load(Prob + row, valid, 0.0)
        acc += raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * s
    tl.store(Out + t * H + col, acc)
    if Flags is not None:
        count = tl.sum(high.to(tl.int32), 0)
        if count > 0:
            tl.atomic_add(Flags, count.to(tl.int64), sem="relaxed")


def combine_row(w, top, *, weighted, tile=512, counters):
    src = w.combine_buffer if weighted else w.d_x_routed_buffer
    n, h, topk = w.num_local_tokens, w.hidden_size, w.topk
    slots = n * topk
    assert src.is_contiguous() and src.dtype == torch.bfloat16 and src.numel() == slots * h
    assert tuple(top.shape) == (n, topk) and tile in (256, 512) and h % tile == 0
    # Peer writes place one FP32 scale per slot after the contiguous FP8 payload.
    scale = src.view(torch.float32).reshape(-1)[slots * h // 4 :][:slots]
    out = torch.empty((n, h), device=src.device, dtype=src.dtype)
    # A None pointer specializes away all E4M3 diagnostics outside MFSDP replay.
    flags = None
    if counters is not None:
        key = "fc2_extreme" if weighted else "dx_extreme"
        if key not in counters:
            counters[key] = torch.zeros(1, device=src.device, dtype=torch.int64)
        flags = counters[key]
    _combine_row_gain[(n * (h // tile),)](
        src.view(torch.uint8),
        scale,
        top,
        w.router_weight_buffer,
        out,
        flags,
        H=h,
        TOP=topk,
        B=tile,
        WEIGHTED=weighted,
        num_warps=1,
        num_stages=1,
    )
    return out
