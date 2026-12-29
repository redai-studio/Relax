# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Block-scaled E4M3 payloads in MoK's existing symmetric output slots."""

import torch
import triton
import triton.language as tl


def stride(hidden: int) -> int:
    """Reserve one aligned row per route, with BF16 scales after its data."""
    if hidden <= 0 or hidden % 128:
        raise ValueError("FP8 peer output requires a positive hidden width divisible by 128")
    # A full route, including alignment, always fits its original BF16 budget.
    return hidden + triton.cdiv(hidden // 128 * 2, 128) * 128


def workspace_width(hidden: int, topk: int, ep: int) -> int:
    """Required BF16 words per slot for FP8 payloads and peer metadata."""
    # For X and dY we stage the source scales plus a local copy of each
    # peer's metadata. Each dY route also needs one FP32 probability.
    groups_x = hidden // 128
    groups_dy = hidden // (256 if hidden % 256 == 0 else 128)
    words = max(
        stride(hidden) // 2,
        hidden // 2 + (ep + 1) * (groups_x + 1),
        hidden // 2 + (ep + 1) * (groups_dy + 1) + 2 * ep * topk,
    )
    # At large EP sizes, peer metadata can outweigh the FP8 payload savings.
    return max(256, triton.cdiv(words, 128) * 128)


@triton.jit
def store(Pointers, Rank, Slot, Values, Cols, BlockId, H: tl.constexpr, STRIDE: tl.constexpr):
    # One 128-column GEMM tile owns one complete quantization block per row.
    # Store the rounded scale used for encoding, including for an all-zero row.
    values = Values.to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(values), axis=1), 1.2037062152420224e-35)  # 2^-116
    scale = (peak / 448.0).to(tl.bfloat16)
    gain = 1.0 / scale.to(tl.float32)
    q = (values * gain[:, None]).to(tl.float8e4nv)

    addr = tl.load(Pointers + tl.maximum(Rank, 0)) + Slot.to(tl.int64) * STRIDE
    ptr = tl.multiple_of(addr.to(tl.pointer_type(tl.float8e4nv)), 16)
    inv = (addr + H).to(tl.pointer_type(tl.bfloat16))
    tl.store(ptr[:, None] + Cols[None, :], q, Rank[:, None] >= 0)
    tl.store(inv + BlockId, scale, Rank >= 0)


@triton.jit
def _decode(Data, Row, First, Valid, H: tl.constexpr, STRIDE: tl.constexpr, B: tl.constexpr):
    base = Data + Row.to(tl.int64) * STRIDE
    col = First + tl.arange(0, B)
    raw = tl.load(base + col, Valid & (col < H), 0)
    inv = (base + H).to(tl.pointer_type(tl.bfloat16))
    groups = First // 128 + tl.arange(0, B // 128)
    scale = tl.load(inv + groups, Valid & (groups < H // 128), 0.0)
    values = tl.reshape(raw.to(tl.float8e4nv, bitcast=True).to(tl.float32), (B // 128, 128))
    y = tl.reshape(values * scale.to(tl.float32)[:, None], (B,))
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _combine(Data, Top, Prob, Out, H: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    token = (tl.program_id(0) // (H // B)).to(tl.int64)
    first = tl.program_id(0) % (H // B) * B
    col = first + tl.arange(0, B)
    acc = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(K):
        row = token * K + k
        valid = tl.load(Top + row) >= 0
        y = _decode(Data, row, first, valid, H, STRIDE, B)
        if Prob is not None:
            y *= tl.load(Prob + row, valid, 0.0)
        acc += y
    tl.store(Out + token * H + col, acc)


@triton.jit
def _dot(Data, Top, DY, DP, S0, S1, H: tl.constexpr, STRIDE: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B).to(tl.int64)
    valid = tl.load(Top + row) >= 0
    y = _decode(Data, row, 0, valid, H, STRIDE, B)
    dy = tl.load(DY + (row // K).to(tl.int64) * S0 + col * S1, valid & (col < H), 0.0)
    tl.store(DP + row, tl.sum(y * dy.to(tl.float32), axis=0))


def _packed(buffer: torch.Tensor, top: torch.Tensor, hidden: int | None = None) -> tuple[torch.Tensor, int]:
    if (
        buffer.dtype != torch.bfloat16
        or not buffer.is_contiguous()
        or top.ndim != 2
        or not top.is_contiguous()
        or not top.numel()
        or buffer.numel() % top.numel()
    ):
        raise ValueError("Expected one contiguous MoK BF16 output slot per route")
    if hidden is None:
        hidden = buffer.numel() // top.numel()
    if buffer.nbytes < top.numel() * stride(hidden):
        raise ValueError("FP8 route data exceeds the physical symmetric buffer")
    packed = buffer.view(torch.uint8).view(-1)[: top.numel() * stride(hidden)]
    return packed.view(top.numel(), -1), hidden


def combine(
    buffer: torch.Tensor, top: torch.Tensor, prob: torch.Tensor | None = None, *, hidden: int | None = None
) -> torch.Tensor:
    """Decode and reduce FC2 with router weights, or dX without weights."""
    data, hidden = _packed(buffer, top, hidden)
    if prob is not None and (prob.numel() != top.numel() or not prob.is_contiguous()):
        raise ValueError("Expected contiguous MoK router weights")
    out = buffer.new_empty((top.size(0), hidden))
    tile = 512 if hidden % 512 == 0 else 128
    _combine[(top.size(0) * (hidden // tile),)](
        data, top, prob, out, hidden, data.size(1), top.size(1), tile, num_warps=1, num_stages=1
    )
    return out


def snapshot(buffer: torch.Tensor, top: torch.Tensor, *, hidden: int | None = None) -> torch.Tensor:
    """Preserve only the packed FC2 rows until the router backward."""
    data, _ = _packed(buffer, top, hidden)
    return data.clone()


def router_dot(data: torch.Tensor, dy: torch.Tensor, top: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
    """Compute dP from the unweighted FC2 output, even when p is zero."""
    h = dy.size(1)
    if data.shape != (top.numel(), stride(h)) or data.dtype != torch.uint8 or not data.is_contiguous():
        raise ValueError("Expected the packed FC2 snapshot")
    dp = torch.empty_like(prob, memory_format=torch.contiguous_format)
    _dot[(top.numel(),)](
        data, top, dy, dp, dy.stride(0), dy.stride(1), h, data.size(1), top.size(1), triton.next_power_of_2(h)
    )
    return dp
