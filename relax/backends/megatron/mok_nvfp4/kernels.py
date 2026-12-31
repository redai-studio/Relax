# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SM103 routed MoK kernels.

Ragged offsets, peer addresses and scales stay on device.
"""

import triton
import triton.language as tl


@triton.jit
def _ptr(table, index, dtype: tl.constexpr):
    return tl.load(table + index).to(tl.pointer_type(dtype))


@triton.jit
def _expert(ends, row, E: tl.constexpr, EPAD: tl.constexpr):
    ids = tl.arange(0, EPAD)
    limits = tl.load(ends + ids, ids < E, other=2147483647)
    return tl.sum((row >= limits).to(tl.int32), 0)


@triton.jit
def _sf_index(rows, blocks, logical_k):
    return (
        ((rows // 128) * tl.cdiv(logical_k, 64) + blocks // 4) * 512
        + rows % 32 * 16
        + rows % 128 // 32 * 4
        + blocks % 4
    )


@triton.jit
def _rht(x, rows, BR: tl.constexpr, BC: tl.constexpr, SIGN_MASK: tl.constexpr):
    # TE uses diag(sign) @ normalized H16 independently for each 16 routed rows.
    x = tl.where(((SIGN_MASK >> (rows % 16)) & 1)[:, None] != 0, -x, x)
    for level in tl.static_range(4):
        stride = 1 << level
        other = tl.gather(x, tl.broadcast_to((rows ^ stride)[:, None], (BR, BC)), 0)
        x = tl.where((rows & stride)[:, None] == 0, x + other, other - x)
    return x * 0.25


@triton.jit
def _uniform(seed, offsets, R: tl.constexpr, C: tl.constexpr, FOUR: tl.constexpr):
    if FOUR:
        # Four consecutive logical elements consume all four Philox4x32-10 outputs.
        # Counter/seed separation and ten rounds are retained; elementwise draws
        # differ from the legacy one-output-per-counter path.
        counters = tl.max(tl.reshape(offsets, (R, C // 4, 4)), 2) // 4
        a, b, c, d = tl.rand4x(seed, counters, n_rounds=10)
        return tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (R, C))
    return tl.rand(seed, offsets)


@triton.jit
def _codes(values, random, SR: tl.constexpr):
    # E2M1 with saturation. Ties round to the even 3-bit magnitude.
    av = tl.minimum(tl.abs(values), 6.0)
    if SR:
        multiplier = tl.where(av < 2.0, 2.0, tl.where(av < 4.0, 1.0, 0.5))
        scaled = av * multiplier
        integer = scaled.to(tl.int32)
        probability = scaled - integer.to(tl.float32)
        base = tl.where(av < 2.0, 0, tl.where(av < 4.0, 2, 4))
        mag = integer + base + (random < probability).to(tl.int32)
    else:
        mag = (
            (av > 0.25).to(tl.int32)
            + (av >= 0.75).to(tl.int32)
            + (av > 1.25).to(tl.int32)
            + (av >= 1.75).to(tl.int32)
            + (av > 2.5).to(tl.int32)
            + (av >= 3.5).to(tl.int32)
            + (av > 5.0).to(tl.int32)
        )
    return (mag | ((values.to(tl.uint32, bitcast=True) >> 31).to(tl.int32) << 3)).to(tl.uint8)


@triton.jit
def _pack_plane(
    x,
    out,
    sf,
    amax,
    rr,
    cc,
    kval,
    rand,
    R: tl.constexpr,
    C: tl.constexpr,
    SR: tl.constexpr,
    WIDE_STORE: tl.constexpr = False,
    LINEAR_SF: tl.constexpr = False,
):
    # The scale used to round E2M1 values must itself already have been rounded to E4M3.
    groups = tl.reshape(x, (R, C // 16, 16))
    loc = tl.max(tl.abs(groups), 2)
    enc = tl.minimum(tl.div_rn(2688.0, amax), 3.4028234663852886e38)
    enc = tl.where((amax == 0.0) | (enc == 0.0), 1.0, enc)
    global_dec = tl.div_rn(1.0, enc)
    s = tl.minimum(loc * (enc * (1.0 / 6.0)), 448.0).to(tl.float8e4nv)
    inv = tl.minimum(tl.div_rn(1.0, s.to(tl.float32) * global_dec), 3.4028234663852886e38)
    normalized = tl.reshape(groups * inv[:, :, None], (R, C))
    if SR:
        bits = _codes(normalized, rand, True)
        lo, hi = tl.split(tl.reshape(bits, (R, C // 2, 2)))
        byte = lo | (hi << 4)
    else:
        even, odd = tl.split(tl.reshape(normalized, (R, C // 2, 2)))
        encoded = tl.inline_asm_elementwise(
            """{
                .reg .b8 byte;
                cvt.rn.satfinite.e2m1x2.f32 byte, $2, $1;
                mov.b32 $0, {byte, 0, 0, 0};
            }""",
            constraints="=r,f,f",
            args=[even, odd],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        byte = encoded.to(tl.uint8)
    cp = tl.max(tl.reshape(cc, (C // 2, 2)), 1) // 2
    sj = tl.max(tl.reshape(cc, (C // 16, 16)), 1) // 16
    if WIDE_STORE:
        # Column tiles cover complete block-16 groups. Expert starts/lengths
        # are padded to 256 rows, so each eight-byte payload is aligned.
        low, high = tl.split(tl.reshape(byte, (R, C // 4, 2)))
        word16 = low.to(tl.uint16) | (high.to(tl.uint16) << 8)
        low, high = tl.split(tl.reshape(word16, (R, C // 8, 2)))
        word32 = low.to(tl.uint32) | (high.to(tl.uint32) << 16)
        low, high = tl.split(tl.reshape(word32, (R, C // 16, 2)))
        word64 = low.to(tl.uint64) | (high.to(tl.uint64) << 32)
        address = out.to(tl.pointer_type(tl.uint64)) + rr.to(tl.int64)[:, None] * (kval // 16) + sj[None, :]
        tl.store(address, word64)
    else:
        tl.store(out + rr.to(tl.int64)[:, None] * (kval // 2) + cp[None, :], byte)
    scale_index = (
        rr.to(tl.int64)[:, None] * (kval // 16) + sj[None, :]
        if LINEAR_SF
        else _sf_index(rr.to(tl.int64)[:, None], sj[None, :], kval)
    )
    tl.store(sf + scale_index, s.to(tl.uint8, bitcast=True))


@triton.jit
def swiglu_backward(
    GU,
    DH,
    P,
    DG,
    PeerRank,
    Slot,
    PeerDP,
    Ends,
    E: tl.constexpr,
    F: tl.constexpr,
    BF: tl.constexpr,
):
    count = tl.load(Ends + E - 1)
    for r in range(tl.program_id(0), count, tl.num_programs(0)):
        c = tl.arange(0, BF)
        g = tl.load(GU + r.to(tl.int64) * (2 * F) + c, c < F, 0.0).to(tl.float32)
        u = tl.load(GU + r.to(tl.int64) * (2 * F) + F + c, c < F, 0.0).to(tl.float32)
        dh = tl.load(DH + r.to(tl.int64) * F + c, c < F, 0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        out = DG + r.to(tl.int64) * (2 * F) + c
        dg = (dh * u * (sig + silu * (1.0 - sig))).to(tl.bfloat16)
        du = (dh * silu).to(tl.bfloat16)
        tl.store(out, dg, c < F)
        tl.store(out + F, du, c < F)
        p = tl.load(P + r)
        peer = tl.load(PeerRank + r)
        slot = tl.load(Slot + r)
        dp_sum = tl.sum(dh * (silu * u), 0)
        dp = dp_sum * tl.where(p > 0.0, 1.0 / p, 0.0)
        if peer >= 0:
            dest = _ptr(PeerDP, peer, tl.float32)
            tl.store(dest + slot, dp)


@triton.jit
def dispatch_amax(
    Peers,
    Slots,
    Srcs,
    Psrc,
    Ends,
    Out,
    Pout,
    Rmax,
    Cmax,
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
        peer = tl.load(Peers + rows)
        slot = tl.maximum(tl.load(Slots + rows), 0)
        if ALIGNED_SOURCE:
            src = tl.multiple_of(tl.load(Srcs + tl.maximum(peer, 0)).to(tl.pointer_type(tl.bfloat16)), 16)
        else:
            src = _ptr(Srcs, tl.maximum(peer, 0), tl.bfloat16)
        x = tl.load(
            src[:, None] + (slot // TOP).to(tl.int64)[:, None] * WIDTH + cols[None, :], peer[:, None] >= 0, 0.0
        ).to(tl.float32)
        if WEIGHTED:
            probability = _ptr(Psrc, tl.maximum(peer, 0), tl.float32)
            p = tl.load(probability + slot, peer >= 0, 0.0)
            x = (x * p[:, None]).to(tl.bfloat16).to(tl.float32)
            if feature == 0:
                tl.store(Pout + rows, p)
        tl.store(Out + rows.to(tl.int64)[:, None] * WIDTH + cols[None, :], x)
        expert = _expert(Ends, tile * BR, E, EPAD)
        if ROW:
            tl.atomic_max(Rmax + expert, tl.max(tl.max(tl.abs(x), 1), 0), sem="relaxed")
        if COLUMN:
            rotated = _rht(x, rr, BR, BC, SIGN_MASK).to(tl.bfloat16).to(tl.float32)
            tl.atomic_max(Cmax + expert, tl.max(tl.max(tl.abs(rotated), 1), 0), sem="relaxed")


@triton.jit
def pack_staged(
    Values,
    Ends,
    Rmax,
    Cmax,
    Rdata,
    Rscale,
    Cdata,
    Cscale,
    Seed,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    ROW: tl.constexpr,
    COLUMN: tl.constexpr,
    PREPARE_COLUMN: tl.constexpr,
    STOCHASTIC: tl.constexpr,
    SIGN_MASK: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    WIDE_COLUMN: tl.constexpr = False,
    RANDOM4: tl.constexpr = False,
):
    """Pack row data before overwriting owned BF16 tiles with their column RHT.

    A later launch packs column data after the entire expert's Cmax is final.
    The BF16 scratch is always row-major, including when it holds transformed
    values.
    """
    count = tl.load(Ends + E - 1)
    for job in range(tl.program_id(0), (count // BR) * (WIDTH // BC), tl.num_programs(0)):
        tile, feature = job // (WIDTH // BC), job % (WIDTH // BC)
        rr = tl.arange(0, BR)
        rows = tile * BR + rr
        cols = feature * BC + tl.arange(0, BC)
        e = _expert(Ends, tile * BR, E, EPAD)
        addr = Values + rows.to(tl.int64)[:, None] * STRIDE + cols[None, :]
        x = tl.load(addr).to(tl.float32)
        offsets = rows.to(tl.uint32)[:, None] * WIDTH + cols[None, :].to(tl.uint32)
        if ROW:
            if STOCHASTIC:
                rnd = _uniform(tl.load(Seed), offsets, BR, BC, RANDOM4)
            else:
                rnd = tl.full((BR, BC), 0.0, tl.float32)
            _pack_plane(
                x,
                Rdata,
                Rscale,
                tl.load(Rmax + e),
                rows,
                cols,
                WIDTH,
                rnd,
                BR,
                BC,
                STOCHASTIC,
                WIDE_STORE=PREPARE_COLUMN,
            )
        if PREPARE_COLUMN:
            rotated = _rht(x, rr, BR, BC, SIGN_MASK).to(tl.bfloat16).to(tl.float32)
            tl.atomic_max(Cmax + e, tl.max(tl.max(tl.abs(rotated), 1), 0), sem="relaxed")
            tl.store(addr, rotated)
        if COLUMN:
            start = tl.load(Ends + e - 1, e > 0, other=0)
            num = tl.load(Ends + e) - start
            if STOCHASTIC:
                rnd_col = tl.trans(_uniform(tl.load(Seed + 1), offsets, BR, BC, RANDOM4))
            else:
                rnd_col = tl.full((BC, BR), 0.0, tl.float32)
            base = start.to(tl.int64) * WIDTH
            _pack_plane(
                tl.trans(x),
                Cdata + base // 2,
                Cscale + base // 16,
                tl.load(Cmax + e),
                cols,
                rows - start,
                num,
                rnd_col,
                BC,
                BR,
                STOCHASTIC,
                WIDE_STORE=WIDE_COLUMN,
            )
