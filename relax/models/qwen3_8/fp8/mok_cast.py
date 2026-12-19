# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Current-scaled FP8 activations for MoK's expert-major, 256-row padded
schedule."""

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _expert(Ends, row, E: tl.constexpr, PAD: tl.constexpr):
    ids = tl.arange(0, PAD)
    limits = tl.load(Ends + ids, ids < E, other=2147483647)
    return tl.sum((row >= limits).to(tl.int32), 0)


@triton.jit
def _record(Maxima, expert, job, values, BINS: tl.constexpr):
    # Spread the atomics for a long expert across several cache lines.
    peak = tl.max(tl.max(tl.abs(values), 1), 0)
    tl.atomic_max(Maxima + expert * BINS + job % BINS, peak, sem="relaxed")


@triton.jit
def _encode_wire(
    Values,
    Bytes,
    Scales,
    Peaks,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Direct dispatch uses one program per token. The staged path retains
    # full, unpadded programs that can span more than one token.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    offsets = row * WIDTH + cols
    vals = tl.load(Values + offsets, cols < WIDTH, other=0.0)
    x = tl.reshape(vals.to(tl.float32), (BLOCK // GROUP, GROUP))
    peak = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-30)
    # Round the inverse scale before encoding so both peers use the same value.
    scale = (peak * (1.0 / 448.0)).to(tl.bfloat16)
    q = (x * tl.div_rn(1.0, scale.to(tl.float32))[:, None]).to(tl.float8e4nv)
    groups = tl.arange(0, BLOCK // GROUP)
    tl.store(Scales + row * (WIDTH // GROUP) + groups, scale, groups < WIDTH // GROUP)
    tl.store(Bytes + offsets, tl.reshape(q, (BLOCK,)).to(tl.uint8, bitcast=True), cols < WIDTH)
    if Peaks is not None:
        # Use the values actually decoded by each expert, including BF16
        # rounding. max(abs(.)) commutes with monotone rounding on magnitudes.
        decoded = q.to(tl.float32) * scale[:, None].to(tl.float32)
        tl.store(Peaks + row, tl.max(tl.abs(decoded)).to(tl.bfloat16))


@triton.jit
def _cache_wire_metadata(Pointers, Cache, OFFSET: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    peer = tl.program_id(0)
    pos = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(Pointers + peer).to(tl.pointer_type(Cache.dtype.element_ty))
    src = tl.multiple_of(src, 8)
    tl.store(Cache + peer * SIZE + pos, tl.load(src + OFFSET + pos, pos < SIZE, 0), pos < SIZE)


@triton.jit
def _wire_amax(
    Ranks,
    Slots,
    Probabilities,
    Scales,
    Ends,
    Maxima,
    TOKENS: tl.constexpr,
    TOP: tl.constexpr,
    GROUPS: tl.constexpr,
    BACKWARD: tl.constexpr,
    E: tl.constexpr,
    PAD: tl.constexpr,
    BINS: tl.constexpr,
):
    # Each peer publishes TOKENS * GROUPS block scales followed by TOKENS
    # decoded BF16 peaks. MoK pads every expert to a multiple of 256 routes.
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), count // 256, tl.num_programs(0)):
        first = job * 256
        rows = first + tl.arange(0, 256)
        rank = tl.load(Ranks + rows)
        peer = tl.maximum(rank, 0)
        slot = tl.where(rank >= 0, tl.load(Slots + rows), 0)
        base = peer * (TOKENS * (GROUPS + 1)) + TOKENS * GROUPS
        peak = tl.load(Scales + base + slot // TOP, rank >= 0, other=0.0).to(tl.float32)
        if BACKWARD:
            # The probability is constant across a route. Recover the exact
            # absmax of the BF16-weighted gradient from one scalar per token.
            p = tl.load(Probabilities + peer * (TOKENS * TOP) + slot, rank >= 0, other=0.0)
            peak = (peak * tl.abs(p)).to(tl.bfloat16).to(tl.float32)
        expert = _expert(Ends, first, E, PAD)
        tl.atomic_max(Maxima + expert * BINS + job % BINS, tl.max(peak), sem="relaxed")


@triton.jit
def _dispatch(
    Ranks,
    Slots,
    Sources,
    Probabilities,
    Scales,
    Ends,
    Values,
    Maxima,
    ExpertScale,
    TOP: tl.constexpr,
    H: tl.constexpr,
    TOKENS: tl.constexpr,
    GROUP: tl.constexpr,
    BACKWARD: tl.constexpr,
    E: tl.constexpr,
    PAD: tl.constexpr,
    BINS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    # A peer slot is a flattened (token, top-k choice) index. Padded lanes have rank -1.
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), (count // BR) * (H // BC), tl.num_programs(0)):
        first = job // (H // BC) * BR
        rows = first + tl.arange(0, BR)
        cols = job % (H // BC) * BC + tl.arange(0, BC)
        rank = tl.load(Ranks + rows)
        peer = tl.maximum(rank, 0)
        slot = tl.where(rank >= 0, tl.load(Slots + rows), 0)
        token = slot // TOP
        base = tl.load(Sources + peer)
        if GROUP:
            # Load a contiguous segment of the source token, then apply its
            # per-block scales from the local metadata cache.
            ptr = tl.multiple_of(base.to(tl.pointer_type(tl.uint8)), 16)
            src = ptr[:, None] + token[:, None] * H + cols[None, :]
            raw = tl.load(src, rank[:, None] >= 0, other=0)
            groups = job % (H // BC) * (BC // GROUP) + tl.arange(0, BC // GROUP)
            offsets = (peer * TOKENS + token) * (H // GROUP)
            if ExpertScale is not None:
                offsets += peer * TOKENS
            scale = tl.load(Scales + offsets[:, None] + groups[None, :], rank[:, None] >= 0, other=0.0)
            q = tl.reshape(raw.to(tl.float8e4nv, bitcast=True).to(tl.float32), (BR, BC // GROUP, GROUP))
            x = tl.reshape(q * scale[:, :, None].to(tl.float32), (BR, BC)).to(tl.bfloat16).to(tl.float32)
        else:
            ptr = base.to(tl.pointer_type(tl.bfloat16))
            src = ptr + token.to(tl.int64) * H
            x = tl.load(src[:, None] + cols[None, :], rank[:, None] >= 0, other=0.0).to(tl.float32)
        if BACKWARD:
            if GROUP:
                pptr = Probabilities + peer * (TOKENS * TOP)
            else:
                pptr = tl.load(Probabilities + peer).to(tl.pointer_type(tl.float32))
            p = tl.load(pptr + slot, rank >= 0, other=0.0)
            x = (x * p[:, None]).to(tl.bfloat16).to(tl.float32)
        expert = _expert(Ends, first, E, PAD)
        if ExpertScale is not None:
            x = (x * tl.load(ExpertScale + expert)).to(Values.dtype.element_ty)
        else:
            _record(Maxima, expert, job, x, BINS)
        tl.store(Values + rows.to(tl.int64)[:, None] * H + cols[None, :], x)


@triton.jit
def _swiglu(
    GU,
    DH,
    Ends,
    Values,
    Maxima,
    F: tl.constexpr,
    BACKWARD: tl.constexpr,
    E: tl.constexpr,
    PAD: tl.constexpr,
    BINS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), count // BR, tl.num_programs(0)):
        rows = (job * BR + tl.arange(0, BR)).to(tl.int64)
        cols = tl.arange(0, BC)
        pos = rows[:, None] * (2 * F) + cols[None, :]
        g = tl.load(GU + pos, cols[None, :] < F, other=0.0).to(tl.float32)
        u = tl.load(GU + pos + F, cols[None, :] < F, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        hpos = rows[:, None] * F + cols[None, :]
        if BACKWARD:
            dh = tl.load(DH + hpos, cols[None, :] < F, other=0.0).to(tl.float32)
            dg = (dh * u * (sig + silu * (1.0 - sig))).to(tl.bfloat16)
            du = (dh * silu).to(tl.bfloat16)
            tl.store(Values + pos, dg, cols[None, :] < F)
            tl.store(Values + pos + F, du, cols[None, :] < F)
            # Concatenated dG and dU share a single E5M2 scale for this expert.
            x = tl.maximum(tl.abs(dg.to(tl.float32)), tl.abs(du.to(tl.float32)))
        else:
            h = (silu * u).to(tl.bfloat16)
            tl.store(Values + hpos, h, cols[None, :] < F)
            x = h.to(tl.float32)
        _record(Maxima, _expert(Ends, job * BR, E, PAD), job, x, BINS)


@triton.jit
def _scales(Maxima, Scale, Inverse, BINS: tl.constexpr, LIMIT: tl.constexpr):
    expert = tl.program_id(0)
    peak = tl.max(tl.load(Maxima + expert * BINS + tl.arange(0, BINS)), 0)
    one = tl.full((), 1.0, tl.float32)
    limit = tl.full((), LIMIT, tl.float32)
    factor = tl.minimum(tl.div_rn(limit, tl.where(peak == 0, limit, peak)), 3.4028234663852886e38)
    tl.store(Scale + expert, factor)
    tl.store(Inverse + expert, tl.div_rn(one, factor))


@triton.jit
def _pack(Values, Ends, Scale, Out, WIDTH: tl.constexpr, E: tl.constexpr, PAD: tl.constexpr, BLOCK: tl.constexpr):
    # A tile cannot straddle two experts. Only the scheduled prefix is initialized.
    tl.static_assert((256 * WIDTH) % BLOCK == 0)
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), (count // 256) * (256 * WIDTH // BLOCK), tl.num_programs(0)):
        start = job * tl.full((), BLOCK, tl.int64)
        expert = _expert(Ends, start // WIDTH, E, PAD)
        pos = start + tl.arange(0, BLOCK)
        val = tl.load(Values + pos).to(tl.float32) * tl.load(Scale + expert)
        tl.store(Out + pos, val.to(Out.dtype.element_ty))


_BINS = 256


def _stage(
    ends: torch.Tensor, capacity: int, width: int, dtype: torch.dtype = torch.bfloat16
) -> tuple[torch.Tensor, torch.Tensor, tuple[int]]:
    if not ends.is_cuda or ends.ndim != 1 or not ends.is_contiguous() or not ends.numel():
        raise ValueError("MoK requires contiguous expert end offsets on CUDA")
    values = torch.empty((capacity, width), dtype=dtype, device=ends.device)
    maxima = torch.zeros((ends.numel(), _BINS), dtype=torch.float32, device=ends.device)
    grid = (torch.cuda.get_device_properties(ends.device).multi_processor_count * 8,)
    return values, maxima, grid


def _factors(maxima: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    e = maxima.size(0)
    scale = torch.empty(e, dtype=torch.float32, device=maxima.device)
    inverse = torch.empty_like(scale)
    _scales[(e,)](maxima, scale, inverse, _BINS, torch.finfo(dtype).max, num_warps=1)
    return scale, inverse


def _quantize(
    values: torch.Tensor, ends: torch.Tensor, maxima: torch.Tensor, grid: tuple[int], backward: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    e = ends.numel()
    dtype = torch.float8_e5m2 if backward else torch.float8_e4m3fn
    out = torch.empty_like(values, dtype=dtype)
    scale, inverse = _factors(maxima, dtype)
    _pack[grid](values, ends, scale, out, values.size(1), e, triton.next_power_of_2(e), 4096, num_warps=4)
    return out, inverse


def _wire_group(w: Any, backward: bool) -> int:
    return 256 if backward and w.hidden_size % 256 == 0 else 128


def publish(w: Any, x: torch.Tensor, *, backward: bool, packed: bool = False, direct: bool = False) -> torch.Tensor:
    """Publish X or unweighted dY and keep a contiguous BF16 input for dP."""
    buf = w.d_y_buffer if backward else w.x_buffer
    if not packed:
        if direct:
            raise ValueError("Direct MoK dispatch requires packed transport")
        buf.copy_(x)
        return buf
    if (
        x.shape != (w.num_local_tokens, w.hidden_size)
        or x.dtype != torch.bfloat16
        or buf.shape != x.shape
        or buf.dtype != x.dtype
        or not buf.is_contiguous()
        or buf.device != x.device
        or w.hidden_size % 128
        or x.numel() % 4096
    ):
        raise ValueError("Expected a full BF16 MoK token buffer aligned for E4M3 transport")
    x = x.contiguous()
    # The packed output and its original BF16 source must never overlap.
    if x.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr():
        x = x.clone()
    scales = buf.view(-1)[buf.numel() // 2 :]
    group = _wire_group(w, backward)
    width = w.hidden_size if direct else 4096
    peaks = scales[buf.numel() // group :] if direct else None
    _encode_wire[(x.numel() // width,)](
        x, buf.view(torch.uint8), scales, peaks, group, width, triton.next_power_of_2(width), num_warps=4, num_stages=1
    )
    return x


def _metadata(
    w: Any, peers: torch.Tensor, group: int, backward: bool, direct: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # The first half of the symmetric buffer holds E4M3 tokens. After the
    # published BF16 scales and optional token peaks, stage each peer's
    # scales and router probabilities once, replacing scattered NVLink reads.
    buf = w.d_y_buffer if backward else w.x_buffer
    offset = buf.numel() // 2
    count = buf.numel() // group + (w.num_local_tokens if direct else 0)
    tail = buf.view(-1)[offset + count :]
    words = w.ep_size * count
    probs = peers[2]
    if tail.numel() < words + (2 * w.ep_size * w.num_local_tokens * w.topk if backward else 0):
        raise ValueError("Insufficient MoK workspace for packed dispatch metadata")
    scales = tail[:words]
    _cache_wire_metadata[(w.ep_size, triton.cdiv(count, 2048))](
        peers[int(backward)], scales, offset, count, 2048, num_warps=4
    )
    if backward:
        count = w.num_local_tokens * w.topk
        probs = tail[words : words + 2 * w.ep_size * count].view(torch.float32)
        _cache_wire_metadata[(w.ep_size, triton.cdiv(count, 1024))](peers[2], probs, 0, count, 1024, num_warps=4)
    return scales, probs


def gather(
    w: Any,
    s: Any,
    peers: torch.Tensor,
    ends: torch.Tensor,
    capacity: int,
    *,
    backward: bool,
    packed: bool = False,
    direct: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather X or p*dY after the publication fence and quantize per expert."""
    if w.hidden_size % 128 or capacity > w.schedule_capacity:
        raise ValueError("Expected an aligned hidden width and a bounded MoK workspace")
    if direct and not packed:
        raise ValueError("Direct MoK dispatch requires packed transport")
    dtype = torch.float8_e5m2 if backward else torch.float8_e4m3fn
    values, maxima, grid = _stage(ends, capacity, w.hidden_size, dtype if direct else torch.bfloat16)
    group = _wire_group(w, backward) if packed else 0
    scales, probs = _metadata(w, peers, group, backward, direct) if packed else (None, peers[2])
    expert_scale = None
    if direct:
        _wire_amax[grid](
            s.peer_rank,
            s.peer_token_idx,
            probs,
            scales,
            ends,
            maxima,
            w.num_local_tokens,
            w.topk,
            w.hidden_size // group,
            backward,
            ends.numel(),
            triton.next_power_of_2(ends.numel()),
            _BINS,
            num_warps=4,
        )
        expert_scale, inverse = _factors(maxima, dtype)
    columns = 512 if packed and w.hidden_size % 512 == 0 else group or 128
    _dispatch[grid](
        s.peer_rank,
        s.peer_token_idx,
        peers[int(backward)],
        probs,
        scales,
        ends,
        values,
        maxima,
        expert_scale,
        w.topk,
        w.hidden_size,
        w.num_local_tokens,
        group,
        backward,
        ends.numel(),
        triton.next_power_of_2(ends.numel()),
        _BINS,
        8,
        columns,
        num_warps=4,
        num_stages=1,
    )
    if direct:
        return values, inverse
    return _quantize(values, ends, maxima, grid, backward)


def _activation(gu: torch.Tensor, dh: torch.Tensor | None, ends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if gu.ndim != 2 or gu.dtype != torch.bfloat16 or not gu.is_contiguous() or gu.device != ends.device:
        raise ValueError("Expected contiguous BF16 gate/up pairs")
    rows, width = gu.shape
    f = width // 2
    if width % 32 or f == 0:
        raise ValueError("Expected an expert intermediate size divisible by 16")
    backward = dh is not None
    if backward and (
        dh.shape != (rows, f) or dh.dtype != torch.bfloat16 or not dh.is_contiguous() or dh.device != ends.device
    ):
        raise ValueError("Expected one contiguous BF16 gradient per SwiGLU activation")
    values, maxima, grid = _stage(ends, rows, width if backward else f)
    _swiglu[grid](
        gu,
        dh,
        ends,
        values,
        maxima,
        f,
        backward,
        ends.numel(),
        triton.next_power_of_2(ends.numel()),
        _BINS,
        4,
        triton.next_power_of_2(f),
        num_warps=4,
    )
    return _quantize(values, ends, maxima, grid, backward)


def swiglu(gu: torch.Tensor, ends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E4M3 SwiGLU inputs to FC2 and their inverse scales."""
    return _activation(gu, None, ends)


def swiglu_backward(gu: torch.Tensor, dh: torch.Tensor, ends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return E5M2 gradients of the concatenated FC1 outputs and their inverse
    scales."""
    return _activation(gu, dh, ends)
