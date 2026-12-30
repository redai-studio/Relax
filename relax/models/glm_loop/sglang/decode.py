# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2023-2024 SGLang Team. Licensed under the Apache License, Version 2.0.
# Adapted from sgl-project/sglang@53036c3e64738a4efd81b5632c13607357876a2d
# python/sglang/kernels/ops/attention/glm_loop_sparse_decode.py.
# BF16 only, one 64-key tile per split, with unpadded physical slot lists.

"""Split-K MLA decode over the selected first pass and the current pass's window."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _rope_and_cache(
    Q,
    QRot,
    KV,
    KRot,
    Cos,
    Sin,
    Bank,
    Slots,
    Out,
    stride_qr,
    stride_h,
    stride_kv,
    stride_kr,
    stride_bank,
    HEADS: tl.constexpr,
    RANK: tl.constexpr,
    PAIRS: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    channels = tl.arange(0, RANK)
    pairs = tl.arange(0, PAIRS)
    # One extra program per token writes only the MLA columns, leaving the index key intact.
    if head == HEADS:
        slot = tl.load(Slots + token).to(tl.int64)
        dest = Bank + slot * stride_bank
        latent = tl.load(KV + token * stride_kv + channels)
        rot = KRot + token * stride_kr
    else:
        row = head * tl.num_programs(0) + token
        dest = Out + row * (RANK + PAIRS * 2)
        latent = tl.load(Q + row * RANK + channels)
        rot = QRot + token * stride_qr + head * stride_h
    even = tl.load(rot + 2 * pairs).to(tl.float32)
    odd = tl.load(rot + 2 * pairs + 1).to(tl.float32)
    cos = tl.load(Cos + token * PAIRS + pairs)
    sin = tl.load(Sin + token * PAIRS + pairs)
    tl.store(dest + channels, latent)
    tl.store(dest + RANK + pairs, even * cos - odd * sin)
    tl.store(dest + RANK + PAIRS + pairs, odd * cos + even * sin)


def rope_and_cache(
    q: Tensor, q_rot: Tensor, kv: Tensor, k_rot: Tensor, cos: Tensor, sin: Tensor, bank: Tensor, slots: Tensor
) -> Tensor:
    """Rotate Q and K, concatenate Q in head-major order, and store K at its physical cache slot."""
    heads, tokens, rank = q.shape
    out = q.new_empty((heads, tokens, rank + k_rot.size(-1)))
    _rope_and_cache[(tokens, heads + 1)](
        q,
        q_rot,
        kv,
        k_rot,
        cos,
        sin,
        bank,
        slots,
        out,
        q_rot.stride(0),
        q_rot.stride(1),
        kv.stride(0),
        k_rot.stride(0),
        bank.stride(0),
        heads,
        rank,
        cos.size(-1),
        # Keep the original FP32 multiply and add rounding before the BF16 store.
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _index_scores(Query, Keys, Weights, Slots, Scores, stride_k, n, HEADS: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    h = tl.arange(0, HEADS)
    d = tl.arange(0, DIM)
    ids = tl.load(Slots + row * n + col, mask=col < n, other=-1)
    if tl.max(ids, axis=0) >= 0:
        q = tl.load(Query + (row * HEADS + h[:, None]) * DIM + d[None, :])
        k = tl.load(Keys + ids.to(tl.int64)[:, None] * stride_k + d[None, :], mask=ids[:, None] >= 0, other=0.0)
        w = tl.load(Weights + row * HEADS + h)
        scores = tl.dot(q, tl.trans(k))
        reduced = tl.sum(tl.maximum(scores, 0.0) * w[:, None], axis=0)
        out = tl.where(ids >= 0, reduced, -float("inf"))
    else:
        out = tl.full((64,), -float("inf"), tl.float32)
    tl.store(Scores + row * n + col, out, mask=col < n)


def index_slots(query: Tensor, keys: Tensor, weights: Tensor, slots: Tensor, lengths: Tensor) -> Tensor:
    """Score paged BF16 keys in FP32 without materializing [batch, heads, context]."""
    from flashinfer import top_k_page_table_transform

    rows, heads, dim = query.shape
    n = slots.size(1)
    scores = weights.new_empty(slots.shape)
    _index_scores[(rows, triton.cdiv(n, 64))](query, keys, weights, slots, scores, keys.stride(0), n, heads, dim)
    # FlashInfer also handles long rows whose scores concentrate in a single radix bucket.
    return top_k_page_table_transform(scores, slots, lengths.int(), 2048, dsa_graph_safe=True)


@triton.jit
def _split(
    Q,
    First,
    Second,
    Prefix,
    Window,
    Partial,
    Lse,
    stride_h,
    stride_first,
    stride_second,
    prefix_len,
    prefix_blocks,
    scale,
    HEADS: tl.constexpr,
    WINDOW: tl.constexpr,
):
    row, group, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    heads = group * 16 + tl.arange(0, 16)
    cols = tl.arange(0, 64)
    if block < prefix_blocks:
        idx = block * 64 + cols
        slots = tl.load(Prefix + row * prefix_len + idx, mask=idx < prefix_len, other=-1)
        bank = First
        stride = stride_first
    else:
        idx = (block - prefix_blocks) * 64 + cols
        slots = tl.load(Window + row * WINDOW + idx, mask=idx < WINDOW, other=-1)
        bank = Second
        stride = stride_second

    valid = slots >= 0
    out = (row * tl.num_programs(2) + block) * HEADS + heads
    # Entire graph tiles may be padding. The reduction masks their unwritten partials.
    if tl.max(slots, axis=0) < 0:
        tl.store(Lse + out, -float("inf"), mask=heads < HEADS)
        return
    kv = bank + slots.to(tl.int64)[:, None] * stride
    q = Q + heads[:, None] * stride_h + row * 576
    d = tl.arange(0, 512)
    latent = tl.load(kv + d[None, :], mask=valid[:, None], other=0.0)
    query = tl.load(q + d[None, :], mask=heads[:, None] < HEADS, other=0.0)
    scores = tl.dot(query, tl.trans(latent))
    rope = tl.load(q + 512 + cols[None, :], mask=heads[:, None] < HEADS, other=0.0)
    key_rope = tl.load(kv + 512 + cols[None, :], mask=valid[:, None], other=0.0)
    scores += tl.dot(rope, tl.trans(key_rope))
    scores = tl.where(valid[None, :], scores * scale, -float("inf"))
    # A mixed batch can have entire splits containing only padding.
    peak = tl.max(scores, axis=1)
    p = tl.exp2(scores - tl.where(peak == -float("inf"), 0.0, peak)[:, None])
    mass = tl.sum(p, axis=1)
    acc = tl.dot(p.to(tl.bfloat16), latent)
    tl.store(Lse + out, peak + tl.log2(mass), mask=heads < HEADS)
    acc *= (1.0 / tl.where(mass > 0, mass, 1.0))[:, None]
    tl.store(Partial + out[:, None] * 512 + d[None, :], acc, mask=heads[:, None] < HEADS)


@triton.jit
def _reduce(Partial, Lse, Out, blocks, HEADS: tl.constexpr, TILE: tl.constexpr):
    row, head, chunk = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    splits = tl.arange(0, TILE)
    idx = (row * blocks + splits) * HEADS + head
    d = chunk * 128 + tl.arange(0, 128)
    lse = tl.load(Lse + idx, mask=splits < blocks, other=-float("inf"))
    partial = tl.load(Partial + idx[:, None] * 512 + d[None, :], mask=lse[:, None] != -float("inf"), other=0.0)
    # Normalize once across both banks, including distinct keys at the same position.
    weights = tl.exp2(lse - tl.max(lse, axis=0))
    result = tl.sum(partial * weights[:, None], axis=0) / tl.sum(weights, axis=0)
    tl.store(Out + (head * tl.num_programs(0) + row) * 512 + d, result)


def sparse_decode(
    query: Tensor, first: Tensor, prefix: Tensor, second: Tensor, window: Tensor | None, scale: float
) -> Tensor:
    """Read physical slots directly. Query is [heads, batch, 512 + 64], padded slots are -1."""
    heads, rows, _ = query.shape
    width = window.size(1) if window is not None else 0
    prefix_blocks = triton.cdiv(prefix.size(1), 64)
    blocks = prefix_blocks + triton.cdiv(width, 64)
    lse = torch.empty((rows, blocks, heads), dtype=torch.float32, device=query.device)
    partial = lse.new_empty((*lse.shape, 512))
    out = query.new_empty((heads, rows, 512))
    _split[(rows, triton.cdiv(heads, 16), blocks)](
        query,
        first,
        second if width else first,
        prefix,
        window if width else prefix,
        partial,
        lse,
        query.stride(0),
        first.stride(0),
        second.stride(0) if width else first.stride(0),
        prefix.size(1),
        prefix_blocks,
        scale * 1.4426950408889634,
        heads,
        width,
        num_stages=1,
    )
    _reduce[(rows, heads, 4)](partial, lse, out, blocks, heads, triton.next_power_of_2(blocks))
    return out
