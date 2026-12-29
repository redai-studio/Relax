# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""MoK grouped FP8 HYBRID projections and expert weight gradients."""

import torch
import triton
import triton.language as tl

from . import mok_peer


@triton.jit
def _project(
    X,
    XS,
    W,
    WS,
    Ends,
    Y,
    Peer,
    Slot,
    Pointers,
    E: tl.constexpr,
    EPAD: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    SCATTER: tl.constexpr,
    PEER_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # MoK pads each expert separately to 256 rows. Every row tile therefore
    # has a single expert even with empty experts and arbitrarily skewed loads.
    total = tl.load(Ends + E - 1)
    ids = tl.arange(0, EPAD)
    limits = tl.load(Ends + ids, ids < E, other=2147483647)
    for job in range(tl.program_id(0), (total // BLOCK) * (N // BLOCK), tl.num_programs(0)):
        start = job // (N // BLOCK) * BLOCK
        expert = tl.sum((start >= limits).to(tl.int32), axis=0)
        rows = start + tl.arange(0, BLOCK)
        cols = job % (N // BLOCK) * BLOCK + tl.arange(0, BLOCK)
        base = W + expert.to(tl.int64) * (N * K)
        scale = tl.load(XS + expert) * tl.load(WS + expert)
        acc = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
        # Row offsets can exceed INT_MAX at the maximum EP schedule capacity.
        for i in range(K // BLOCK):
            ks = i * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(X + rows.to(tl.int64)[:, None] * K + ks[None, :])
            if TRANSPOSED:
                w = tl.load(base + ks.to(tl.int64)[:, None] * N + cols[None, :])
            else:
                w = tl.load(base + cols.to(tl.int64)[None, :] * K + ks[:, None])
            acc = tl.dot(x, w, acc, max_num_imprecise_acc=0)
        result = (acc * scale).to(tl.bfloat16)
        if SCATTER:
            rank = tl.load(Peer + rows)
            slot = tl.load(Slot + rows)
            # The slot identifies a distinct top-k route on its source rank.
            # Negative rank denotes padding and must never write a route.
            if PEER_STRIDE:
                tl.static_assert(BLOCK == 128)
                mok_peer.store(Pointers, rank, slot, result, cols, job % (N // BLOCK), N, PEER_STRIDE)
            else:
                ptr = tl.load(Pointers + tl.maximum(rank, 0)).to(tl.pointer_type(tl.bfloat16))
                ptr = tl.multiple_of(ptr, 16)
                destinations = ptr[:, None] + slot.to(tl.int64)[:, None] * N + cols[None, :]
                tl.store(destinations, result, rank[:, None] >= 0)
        else:
            tl.store(Y + rows.to(tl.int64)[:, None] * N + cols[None, :], result)


@triton.jit
def _wgrad(
    DY,
    DYS,
    X,
    XS,
    Ends,
    GradPointers,
    M: tl.constexpr,
    N: tl.constexpr,
    GRAD_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    expert = tl.program_id(1)
    end = tl.load(Ends + expert)
    start = tl.load(Ends + expert - 1, expert > 0, other=0)
    if start == end:
        return
    rows = tl.program_id(0) // (N // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    cols = tl.program_id(0) % (N // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    scale = tl.load(DYS + expert) * tl.load(XS + expert)
    acc = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    for offset in range(start, end, BLOCK):
        ks = (offset + tl.arange(0, BLOCK)).to(tl.int64)
        dy = tl.load(DY + ks[None, :] * M + rows[:, None])
        x = tl.load(X + ks[:, None] * N + cols[None, :])
        acc = tl.dot(dy, x, acc, max_num_imprecise_acc=0)
    # Each CTA owns one complete tile. Preserve earlier microbatch contributions.
    base = tl.load(GradPointers + expert).to(tl.pointer_type(GRAD_DTYPE))
    # Each gradient pointer already addresses one expert. Widen only oversized matrices to limit spills.
    dst_rows = rows.to(tl.int64) if M * N > 2**31 else rows
    dest = tl.multiple_of(base, 16) + dst_rows[:, None] * N + cols[None, :]
    tl.store(dest, tl.load(dest).to(tl.float32) + acc * scale)


def project(
    x: torch.Tensor,
    xs: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    ends: torch.Tensor,
    *,
    transposed: bool = False,
    peer: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    fp8_peer: bool = False,
    overlap: bool = False,
) -> torch.Tensor | None:
    """Compute X @ W.T or dY @ W with inverse scales per local expert."""
    e, m, n = w.shape
    if not transposed:
        m, n = n, m
    if (
        x.shape[1] != m
        or m % 128
        or n % 128
        or ends.numel() != e
        or xs.numel() != e
        or ws.numel() != e
        or not x.is_contiguous()
        or not w.is_contiguous()
        or x.dtype != (torch.float8_e5m2 if transposed else torch.float8_e4m3fn)
        or w.dtype != torch.float8_e4m3fn
    ):
        raise ValueError("Expected aligned MoK FP8 HYBRID activations and E4M3 weights")
    if fp8_peer and peer is None:
        raise ValueError("FP8 peer output requires a MoK peer destination")
    y = None if peer is not None else torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    sm = torch.cuda.get_device_properties(x.device).multi_processor_count
    # One persistent CTA per SM leaves room for the concurrent dW1 grid.
    grid = (sm if overlap else sm * 4,)
    _project[grid](
        x,
        xs,
        w,
        ws,
        ends,
        y,
        *(peer if peer is not None else (None, None, None)),
        E=e,
        EPAD=triton.next_power_of_2(e),
        N=n,
        K=m,
        TRANSPOSED=transposed,
        SCATTER=peer is not None,
        PEER_STRIDE=mok_peer.stride(n) if fp8_peer else 0,
        BLOCK=128,
        num_warps=4,
        num_stages=3,
    )
    return y


def wgrad(
    dy: torch.Tensor,
    dys: torch.Tensor,
    x: torch.Tensor,
    xs: torch.Tensor,
    ends: torch.Tensor,
    grads: tuple[torch.Tensor, ...],
) -> None:
    """Accumulate dY.T @ X into this backward's full expert gradient views."""
    e, m, n = ends.numel(), dy.shape[1], x.shape[1]
    if (
        dy.dtype != torch.float8_e5m2
        or x.dtype != torch.float8_e4m3fn
        or m % 128
        or n % 128
        or not x.is_contiguous()
        or not dy.is_contiguous()
        or len(grads) != e
        or dys.numel() != e
        or xs.numel() != e
        or grads[0].dtype not in (torch.bfloat16, torch.float32)
        or any(g.shape != (m, n) or g.dtype != grads[0].dtype or not g.is_contiguous() for g in grads)
    ):
        raise ValueError("Expected aligned MoK FP8 HYBRID inputs and full expert gradients")
    # MFSDP can swap the underlying buffers between calls. Never cache their addresses.
    host = torch.tensor([g.data_ptr() for g in grads], dtype=torch.int64, device="cpu", pin_memory=True)
    dest = host.to(x.device, non_blocking=True)
    _wgrad[((m // 128) * (n // 128), e)](
        dy,
        dys,
        x,
        xs,
        ends,
        dest,
        M=m,
        N=n,
        GRAD_DTYPE=tl.float32 if grads[0].dtype == torch.float32 else tl.bfloat16,
        BLOCK=128,
        num_warps=4,
        num_stages=3,
    )
