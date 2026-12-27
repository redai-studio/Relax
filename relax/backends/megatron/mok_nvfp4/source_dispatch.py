# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Pack source activations for ordinary forward dispatch before the EP
scheduling barrier."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from . import kernels


@triton.jit
def _source_amax(
    X,
    Top,
    Maximum,
    TOKENS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOP: tl.constexpr,
    EXPERTS: tl.constexpr,
    B: tl.constexpr,
    BT: tl.constexpr,
):
    for token in range(tl.program_id(0), TOKENS, tl.num_programs(0)):
        columns = tl.arange(0, B)
        x = tl.load(X + token.to(tl.int64) * WIDTH + columns, columns < WIDTH, other=0).to(tl.float32)
        maximum = tl.max(tl.abs(x), 0)
        lanes = tl.arange(0, BT)
        expert = tl.load(Top + token * TOP + lanes, lanes < TOP, other=-1)
        tl.atomic_max(
            Maximum + tl.maximum(expert, 0), maximum, (lanes < TOP) & (expert >= 0) & (expert < EXPERTS), sem="relaxed"
        )


@triton.jit
def _e2m1x8(x, BT: tl.constexpr, N: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (BT, N, 4, 2)))
    g0, g2 = tl.split(tl.reshape(even, (BT, N, 2, 2)))
    g1, g3 = tl.split(tl.reshape(odd, (BT, N, 2, 2)))
    x0, x4 = tl.split(g0)
    x1, x5 = tl.split(g1)
    x2, x6 = tl.split(g2)
    x3, x7 = tl.split(g3)
    return tl.inline_asm_elementwise(
        """{
            .reg .b8 b0,b1,b2,b3;
            cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;
            cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;
            cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;
            cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;
            mov.b32 $0, {b0,b1,b2,b3};
        }""",
        constraints="=r,f,f,f,f,f,f,f,f",
        args=(x0, x1, x2, x3, x4, x5, x6, x7),
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _pack_source(
    X,
    Top,
    Maximum,
    Data,
    Scale,
    TOKENS: tl.constexpr,
    TOP: tl.constexpr,
    WIDTH: tl.constexpr,
    EXPERTS: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    # Keep each 16-element block in a single lane. Only its local peak is
    # reusable: each expert still sets its own global scale and FP4 codes.
    tl.static_assert(TOKENS % BT == 0 and WIDTH % BC == 0)
    for job in range(tl.program_id(0), (TOKENS // BT) * (WIDTH // BC), tl.num_programs(0)):
        token = (job // (WIDTH // BC)) * BT + tl.arange(0, BT)
        group = (job % (WIDTH // BC)) * (BC // 16) + tl.arange(0, BC // 16)
        block = token[:, None] * (WIDTH // 16) + group[None, :]
        addr = X + block[:, :, None] * 16 + tl.arange(0, 8)[None, None, :]
        lo = tl.load(addr).to(tl.float32)
        hi = tl.load(addr + 8).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(lo), 2), tl.max(tl.abs(hi), 2))
        for i in range(TOP):
            slot = token * TOP + i
            expert = tl.load(Top + slot)
            valid = (expert >= 0) & (expert < EXPERTS)
            maximum = tl.load(Maximum + tl.maximum(expert, 0), valid, other=0)
            enc = tl.minimum(tl.div_rn(2688.0, maximum), 3.4028234663852886e38)
            enc = tl.where((maximum == 0.0) | (enc == 0.0), 1.0, enc)
            dec = tl.div_rn(1.0, enc)
            s = tl.minimum(peak * (enc * (1.0 / 6.0))[:, None], 448.0).to(tl.float8e4nv)
            inv = tl.minimum(tl.div_rn(1.0, s.to(tl.float32) * dec[:, None]), 3.4028234663852886e38)
            pa = _e2m1x8(lo * inv[:, :, None], BT, BC // 16)
            pb = _e2m1x8(hi * inv[:, :, None], BT, BC // 16)
            code = pa.to(tl.uint64) | (pb.to(tl.uint64) << 32)
            offset = slot[:, None] * (WIDTH // 16) + group[None, :]
            tl.store(Data.to(tl.pointer_type(tl.uint64)) + offset, tl.where(valid[:, None], code, 0))
            tl.store(Scale + offset, tl.where(valid[:, None], s.to(tl.uint8, bitcast=True), 0))


@triton.jit
def _gather_packed(
    PeerRank,
    Slot,
    Peers,
    Ends,
    Out,
    Scale,
    E: tl.constexpr,
    WIDTH: tl.constexpr,
    SRC_BYTES: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    WORD_SCALE: tl.constexpr = False,
    ALIGNED: tl.constexpr = False,
    LINEAR_SF: tl.constexpr = False,
):
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), (count // BR) * (WIDTH // BC), tl.num_programs(0)):
        rows = job // (WIDTH // BC) * BR + tl.arange(0, BR)
        feature = job % (WIDTH // BC) * BC
        peer = tl.load(PeerRank + rows)
        slot = tl.maximum(tl.load(Slot + rows), 0).to(tl.int64)
        base = tl.load(Peers + tl.maximum(peer, 0))
        words = feature // 16 + tl.arange(0, BC // 16)
        src = base.to(tl.pointer_type(tl.uint64))
        if ALIGNED:
            src = tl.multiple_of(src, 16)
        payload = tl.load(src[:, None] + slot[:, None] * (WIDTH // 16) + words[None, :], peer[:, None] >= 0, other=0)
        tl.store(
            Out.to(tl.pointer_type(tl.uint64)) + rows.to(tl.int64)[:, None] * (WIDTH // 16) + words[None, :], payload
        )
        if WORD_SCALE:
            scale_blocks = feature // 16 + 4 * tl.arange(0, BC // 64)
            src_scale = (base + SRC_BYTES).to(tl.pointer_type(tl.uint32))
            if ALIGNED:
                src_scale = tl.multiple_of(src_scale, 16)
            index = (
                slot[:, None] * (WIDTH // 16) + scale_blocks[None, :]
                if LINEAR_SF
                else kernels._sf_index(slot[:, None], scale_blocks[None, :], WIDTH)
            )
            scales = tl.load(src_scale[:, None] + index // 4, peer[:, None] >= 0, other=0)
            tl.store(
                Scale.to(tl.pointer_type(tl.uint32))
                + kernels._sf_index(rows.to(tl.int64)[:, None], scale_blocks[None, :], WIDTH) // 4,
                scales,
            )
        else:
            src_scale = (base + SRC_BYTES).to(tl.pointer_type(tl.uint8))
            if ALIGNED:
                src_scale = tl.multiple_of(src_scale, 16)
            index = (
                slot[:, None] * (WIDTH // 16) + words[None, :]
                if LINEAR_SF
                else kernels._sf_index(slot[:, None], words[None, :], WIDTH)
            )
            scales = tl.load(src_scale[:, None] + index, peer[:, None] >= 0, other=0)
            tl.store(Scale + kernels._sf_index(rows.to(tl.int64)[:, None], words[None, :], WIDTH), scales)


def prepare(workspace, x: torch.Tensor, top: torch.Tensor, process_group, local_experts: int) -> torch.Tensor:
    """Pack into idle dX scratch; existing routing publication must follow this
    call.

    Qualified use is sequential ordinary forward, before any backward producer
    uses d_x_routed_buffer. The previous forward/backward completion barrier
    must already have protected reuse. This function does not publish the
    scratch.
    """
    if (
        x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or top.dtype != torch.int32
        or not top.is_contiguous()
        or x.shape != workspace.x_buffer.shape
        or top.shape != workspace.router_weight_buffer.shape
    ):
        raise ValueError("Source dispatch requires contiguous workspace-shaped BF16 X and int32 routing")
    if (
        dist.get_rank(group=process_group) != workspace.ep_rank
        or dist.get_world_size(group=process_group) != workspace.ep_size
        or process_group.group_name != workspace.group_name
    ):
        raise ValueError("Source maximum must reduce over the workspace EP group")
    slots, width = top.numel(), x.shape[1]
    if slots % 128 or x.shape[0] % 4 or width % 512:
        raise ValueError("Source FP4 scratch requires 128-aligned slots and complete 4-by-512 tiles")
    scratch = workspace.d_x_routed_buffer.view(torch.uint8).flatten()
    payload, scales = slots * width // 2, slots * width // 16
    if payload + scales > scratch.numel():
        raise ValueError("Source FP4 planes exceed the existing dX workspace")
    experts = local_experts * workspace.ep_size
    maximum = torch.zeros(experts, device=x.device, dtype=torch.float32)
    sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    _source_amax[(sm * 4,)](
        x,
        top,
        maximum,
        TOKENS=x.shape[0],
        WIDTH=width,
        TOP=top.shape[1],
        EXPERTS=experts,
        B=triton.next_power_of_2(width),
        BT=triton.next_power_of_2(top.shape[1]),
        num_warps=4,
        num_stages=1,
    )
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=process_group)
    _pack_source[(sm * 16,)](
        x,
        top,
        maximum,
        scratch[:payload],
        scratch[payload : payload + scales],
        TOKENS=x.shape[0],
        TOP=top.shape[1],
        WIDTH=width,
        EXPERTS=experts,
        BT=4,
        BC=512,
        num_warps=2,
        num_stages=1,
    )
    return maximum


def gather(run, maximum: torch.Tensor):
    """Gather already-published source planes into the ordinary TE row
    operand."""
    from .runtime import _Cast

    row = (
        torch.empty(run.cap * run.h // 2, dtype=torch.uint8, device=run.device),
        torch.empty(run.cap * run.h // 16, dtype=torch.uint8, device=run.device),
        maximum.narrow(0, run.w.ep_rank * run.e, run.e),
    )
    rows, columns, warps = 16, 512, 4
    aligned = True
    if aligned and any(p % 128 for p in run.w.d_x_routed_buffer_ptrs):
        raise ValueError("Source FP4 gather requires 128-byte aligned peer scratch")
    _gather_packed[(run.comm * 32,)](
        run.s.peer_rank,
        run.s.peer_token_idx,
        run.peer[4],
        run.ends,
        row[0],
        row[1],
        E=run.e,
        WIDTH=run.h,
        SRC_BYTES=run.w.num_local_tokens * run.w.topk * run.h // 2,
        BR=rows,
        BC=columns,
        WORD_SCALE=False,
        ALIGNED=aligned,
        LINEAR_SF=True,
        num_warps=warps,
        num_stages=1,
    )
    return _Cast(row, None)
