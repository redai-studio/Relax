# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Zigzag CP for full-length trajectories.

Exchange sequence for heads only inside attention.
"""

from collections.abc import Callable
from functools import lru_cache
from itertools import accumulate
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from .attention import PACKED_TOKEN_LIMIT, Attention, Indexer, join_rows, rotate
from .routing import exchange


def _spans(n: int, cp: dist.ProcessGroup) -> tuple[tuple[int, int], tuple[int, int]]:
    if n % (2 * cp.size()):
        raise ValueError("Unaligned HY4 CP input")
    w = n // (2 * cp.size())
    a = w * cp.rank()
    return (a, a + w), (n - a - w, n - a)


def local_rows(lengths: tuple[int, ...], cp: dist.ProcessGroup, device: torch.device) -> Tensor:
    from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
        build_packed_allgather_cp_local_positions_from_host,
    )

    return build_packed_allgather_cp_local_positions_from_host(
        list(accumulate(lengths, initial=0)), cp.size(), cp.rank(), device
    )


def local_image_features(
    lengths: tuple[int, ...], layout: tuple, cp: dist.ProcessGroup, features: Tensor
) -> tuple[Tensor, Tensor]:
    """Intersect image spans (including row separators) with both local CP
    slices on the host."""
    rows, parts = [], []
    local = offset = 0
    for n, images in zip(lengths, layout, strict=False):
        spans = _spans(n, cp)
        for start, h, w in images:
            size = h // 2 * (w // 2 + 1)
            for half, (lo, hi) in enumerate(spans):
                a, b = max(start, lo), min(start + size, hi)
                if a < b:
                    row = local + half * (hi - lo) + a - lo
                    rows.append(torch.arange(row, row + b - a, device=features.device))
                    parts.append(features[offset + a - start : offset + b - start])
            offset += size
        local += n // cp.size()
    if not rows:
        return features.new_empty(0, dtype=torch.long), features[:0]
    return torch.cat(rows), torch.cat(parts)


def restore_order(shards: Tensor) -> Tensor:
    # [CP, 2*width, ...] -> global document, in original sequence order
    a, b = shards.chunk(2, 1)
    return torch.cat((a.flatten(0, 1), b.flip(0).flatten(0, 1)))


def gather(t: Tensor, cp: dist.ProcessGroup) -> Tensor:
    result = t.new_empty((len(t) * cp.size(), *t.shape[1:]))
    dist.all_gather_into_tensor(result, t.contiguous(), group=cp)
    return restore_order(result.unflatten(0, (cp.size(), -1)))


def to_heads(t: Tensor, cp: dist.ProcessGroup) -> Tensor:
    c = cp.size()
    # Equal all-to-all. The backward is its exact transpose.
    v = t.unflatten(1, (c, -1)).transpose(0, 1).contiguous()
    return restore_order(exchange(v, [1] * c, [1] * c, cp))


def to_rows(t: Tensor, cp: dist.ProcessGroup) -> Tensor:
    c = cp.size()
    a, b = t.unflatten(0, (2 * c, -1)).chunk(2, 0)
    v = torch.cat((a, b.flip(0)), dim=1)
    return exchange(v, [1] * c, [1] * c, cp).transpose(0, 1).flatten(1, 2)


@torch.no_grad()
def _index_keys(idx: Indexer, x: Tensor, angles: Tensor, cp: dist.ProcessGroup) -> Tensor:
    g = idx.group
    keys = idx.token_key_norm(idx.token_key_projection(x))
    if len(x) % (2 * g):
        keys = gather(keys, cp)
        ka = gather(angles, cp)
    else:
        ka = angles
    # Bound intermediate projections for global, unaligned key groups.
    end = len(keys) // g * g
    pooled = [idx.pool(chunk) for chunk in keys[:end].split(8192 * g)]
    keys = rotate(torch.cat(pooled), ka[:end:g])
    if len(x) % (2 * g) == 0:
        keys = gather(keys, cp)
    return keys


@torch.no_grad()
def select_groups(
    idx: Indexer,
    x: Tensor,
    q: Tensor,
    angles: Tensor,
    pos: Tensor,
    cp: dist.ProcessGroup,
    *,
    keys: Tensor | None = None,
) -> Tensor:
    # Each query owns its current and up to K-1 closed groups.
    g, limit = idx.group, idx.limit
    if keys is None:
        keys = _index_keys(idx, x, angles, cp)
    query = rotate(idx.query_projection(q).view(len(q), -1, keys.size(-1)), angles[:, None])
    fused = (
        query.is_cuda
        and query.dtype == torch.bfloat16
        and keys.dtype == query.dtype
        and query.shape[1:] == (16, 128)
        and (g, limit) == (4, 512)
        and _ragged_topk() is not None
    )
    if fused:
        from .index_score import select_refined

        norm = keys.float().norm(dim=-1).amax()
    else:
        keys, query = keys.float(), query.float()
    weights = idx.head_weight_projection(x).float() * query.size(1) ** -0.5 * query.size(2) ** -0.5
    out = torch.empty((len(q), limit), device=x.device, dtype=torch.int32)
    own = pos // g
    cols = torch.arange(len(keys), device=x.device)
    # The two local spans can be far apart. Bound the causal width separately,
    # targeting 512 MiB of FP32 intermediates, or 128 MiB for fused scores.
    half = len(q) // 2
    for part, chunk_id in enumerate((cp.rank(), 2 * cp.size() - 1 - cp.rank())):
        offset = part * half
        base = chunk_id * half
        tile = min(512, max(16, (512 << 20) // 4 // (max(limit, (base + half) // g) * query.size(1))))
        if fused:
            # Fused scoring only materializes the final 2D score tile.
            tile = min(1024, (128 << 20) // 4 // max(limit, (base + half) // g))
        for start in range(0, half, tile):
            stop = min(start + tile, half)
            s = slice(offset + start, offset + stop)
            width = max(limit - 1, (base + stop - 1) // g)
            if base + stop <= g * limit:
                top = cols[None, : limit - 1]
            else:
                if fused and width >= 1024:
                    score, selected = select_refined(
                        query[s], keys[:width], weights[s], own[s].int(), norm, _ragged_topk()
                    )
                    top = _order_closed(score, selected, cols[:width], own[s].int(), limit - 1)
                else:
                    score = (query[s].float() @ keys[:width].float().T).relu_()
                    score = torch.bmm(weights[s, None], score).squeeze(1)
                    top = select_closed(score, cols[:width], own[s], limit - 1)
            out[s, :-1] = torch.where(top < own[s, None], top, -1)
    out[:, -1] = own
    return out


@lru_cache(maxsize=1)
def _ragged_topk() -> Callable | None:
    try:
        from flashinfer.topk import top_k_ragged_transform
    except ImportError:
        return None
    return top_k_ragged_transform


def _order_closed(score, indices, cols, visible, k):
    # Match CUDA radix topk(sorted=False): all keys above the boundary
    # in original column order, then the last key. BF16 attention is
    # sensitive to the order in which the same selected rows are summed.
    values = score.gather(1, indices.long())
    boundary = torch.where(values == values.amin(1, keepdim=True), indices, -1).amax(1, keepdim=True)
    ordered = indices.masked_fill(indices == boundary, score.size(1)).sort(1).values
    ordered[:, -1:] = boundary
    # Rows shorter than k see all earlier groups. The caller drops padding.
    return torch.where(visible[:, None] < k, cols[:k].int()[None], ordered)


def select_closed(score: Tensor, cols: Tensor, lengths: Tensor, k: int) -> Tensor:
    if score.is_cuda and k == 511 and score.size(1) >= 1024 and _ragged_topk() is not None:
        # Radix selection otherwise orders -0 below +0. Canonicalize signed
        # zeros, keep exact FP32 scores and prefer the lower group on ties.
        visible = lengths.to(torch.int32)
        indices = _ragged_topk()(
            score + 0.0, torch.zeros_like(visible), visible.clamp_min(k), k, deterministic=True, tie_break=1
        )
        return _order_closed(score, indices, cols, visible, k)
    score.masked_fill_(cols[None] >= lengths[:, None], -torch.inf)
    return stable_topk(score, cols, k)


def stable_topk(score: Tensor, cols: Tensor, k: int) -> Tensor:
    # Lexicographic order: FP32 descending, then earlier groups first.
    # Concatenating a 32-bit ordered float and -column preserves exact ties.
    bits = score.contiguous().view(torch.int32)
    ordered = torch.where(bits < 0, (-2147483648 - bits), bits).long()
    key = (ordered << 31) - cols
    return key.topk(k, sorted=False).indices


def reference(q: Tensor, k: Tensor, v: Tensor, sink: Tensor, window: int) -> Tensor:
    n = len(q)
    query = torch.arange(len(k) - n, len(k), device=q.device)
    distance = query[:, None] - torch.arange(len(k), device=q.device)
    keep = distance >= 0
    if window:
        keep &= distance < window
    scores = (q.transpose(0, 1) @ k.permute(1, 2, 0)).float() * q.size(-1) ** -0.5
    scores.masked_fill_(~keep, -torch.inf)
    prob = torch.cat((scores, sink[:, None, None].expand(-1, n, 1)), -1).softmax(-1)[..., :-1]
    return (prob.to(v.dtype) @ v.transpose(0, 1)).transpose(0, 1)


@lru_cache(maxsize=512)
def _cu(device: torch.device, *offsets: int) -> Tensor:
    """All window layers share immutable document offsets on the same
    device."""
    return torch.tensor(offsets, device=device, dtype=torch.int32)


def window_attention(
    layer: Attention,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cp: dist.ProcessGroup,
    cache: dict | None = None,
    doc: int | None = None,
) -> Tensor:
    """Each CP rank owns two mirrored contiguous runs.

    Exchange only their preceding K,V window. Autograd reverses the neighbor
    transfer.
    """
    r, c = cp.rank(), cp.size()
    half = len(q) // 2
    width = layer.window - 1
    # Each run sends its tail to its logical successor. Rank c-1
    # already owns the tail just before the second half of the document.
    sizes = [int(abs(j - r) == 1) for j in range(c)]

    def tail(sel):
        return torch.cat((k[sel], v[sel]), dim=-1)

    tails = []
    if r > 0:
        tails.append(tail(slice(-width, None)))
    if r < c - 1:
        tails.append(tail(slice(half - width, half)))
    recv = exchange(torch.stack(tails), sizes, sizes, cp)
    left = recv[0].split((k.size(-1), v.size(-1)), dim=-1) if r else None
    right = recv[-1] if r < c - 1 else tail(slice(half - width, half))
    right = right.split((k.size(-1), v.size(-1)), dim=-1)

    def extend(t, channel):
        a, b = t.chunk(2)
        return torch.cat(([left[channel]] if r else []) + [a, right[channel], b])

    # The causal mask aligns queries with the end of each KV span. Only
    # keys and values need the preceding window, never dummy queries.
    k, v = extend(k, 0), extend(v, 1)
    first = half + (width if r else 0)
    if q.is_cuda:
        from .fa4 import Flash4

        cu = _cu(q.device, 0, half, len(q)), _cu(q.device, 0, first, len(k))
        return Flash4.apply(q, k, v, layer.learnable_sink_param, cu, half + width, layer.window, None, cache, doc)
    return torch.cat(
        [
            reference(q[:half], k[:first], v[:first], layer.learnable_sink_param, layer.window),
            reference(q[half:], k[first:], v[first:], layer.learnable_sink_param, layer.window),
        ]
    )


class _GatherLatent(torch.autograd.Function):
    """Gather the shared KV latent in causal order, sum dKV from all query
    ranks."""

    @staticmethod
    def forward(ctx: Any, latent: Tensor, cp: dist.ProcessGroup, cache: dict | None, doc: int | None) -> Tensor:
        ctx.cp = cp
        key = ("cp_shared_kv", doc)
        if cache is not None and key in cache:
            return cache.pop(key)
        kv = gather(latent, cp)
        if cache is not None:
            cache[key] = kv
        return kv

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple:
        cp = ctx.cp
        a, b = grad.unflatten(0, (2 * cp.size(), -1)).chunk(2, 0)
        shards = torch.cat((a, b.flip(0)), 1)
        local = torch.empty_like(shards[0])
        dist.reduce_scatter_tensor(local, shards.flatten(0, 1), group=cp)
        return local, None, None, None


def token_indices(routes: Tensor, pos: Tensor, group: int) -> Tensor:
    offsets = torch.arange(group, device=pos.device, dtype=torch.int32)
    ids = (routes[:, :, None] * group + offsets).flatten(1)
    return ids.masked_fill_((ids < 0) | (ids > pos[:, None]), -1)


def _sparse_inputs(
    idx: Indexer,
    x: Tensor,
    q: Tensor,
    angles: Tensor,
    pos: Tensor,
    latent: Tensor,
    cp: dist.ProcessGroup,
    replay: dict | None,
    cache: dict | None,
    doc: int,
) -> tuple[Tensor, Tensor]:
    route_key = ("long_routes", doc)
    if replay is not None and route_key in replay:
        routes = replay.pop(route_key)
    elif cache is not None and not torch.is_grad_enabled():
        # Finish compressed-key collectives first. Only the no-grad checkpoint
        # pass can bypass _GatherLatent and overlap its transfer with scoring.
        keys = _index_keys(idx, x, angles, cp)
        shards = latent.new_empty((len(latent) * cp.size(), latent.size(-1)))
        work = dist.all_gather_into_tensor(shards, latent, group=cp, async_op=True)
        try:
            routes = select_groups(idx, x, q, angles, pos, cp, keys=keys)
            ids = token_indices(routes, pos, idx.group)
        finally:
            work.wait()
        kv = restore_order(shards.unflatten(0, (cp.size(), -1)))
        cache[route_key] = routes
        cache[("cp_shared_kv", doc)] = kv
        return ids, kv
    else:
        routes = select_groups(idx, x, q, angles, pos, cp)
        if replay is not None:
            replay[route_key] = routes
    # Reattach the cached latent to reduce-scatter backward on recompute.
    return token_indices(routes, pos, idx.group), _GatherLatent.apply(latent, cp, cache, doc)


def absorbed_attention(
    layer: Attention,
    x: Tensor,
    lengths: tuple[int, ...],
    coords: Tensor | None,
    positions: Tensor,
    cp: dist.ProcessGroup,
    replay: dict | None,
) -> Tensor:
    """Keep queries local.

    Move the key and value projections outside the sparse attention.
    """
    cache = replay if len(x) <= PACKED_TOKEN_LIMIT else None
    query, latent, rope, latent_q, angles = layer._latent(x, positions, coords)
    idx = layer.compressed_indexer
    wk, wv = layer.kv_b_proj.weight.view(layer.heads, layer.nope + layer.v, -1).split((layer.nope, layer.v), 1)
    qn, qr = query.split((layer.nope, layer.rope), -1)
    plain = torch.bmm(qn.transpose(0, 1), wk).transpose(0, 1)
    if query.is_cuda and plain.shape[1:] == (32, 512) and qr.size(-1) == 64 and not angles.requires_grad:
        from .qkv import AbsorbedQuery

        q = AbsorbedQuery.apply(plain, qr, angles)
    else:
        q = torch.cat((plain, rotate(qr, angles[:, None])), -1)
    kv = torch.cat((latent, rope), -1)
    sink = layer.learnable_sink_param.float()
    # Score scaling is defined before absorption (D=256), never from D=576.
    scale = (layer.nope + layer.rope) ** -0.5
    outputs = []
    offset = 0
    for j, n in enumerate(lengths):
        s = slice(offset, offset + n)
        offset += n
        pos = positions[s]
        if n * cp.size() > idx.limit * idx.group:
            ids, keys = _sparse_inputs(idx, x[s], latent_q[s], angles[s], pos, kv[s], cp, replay, cache, j)
        else:
            ids = torch.arange(n * cp.size(), device=x.device, dtype=torch.int32)
            ids = torch.where(ids <= pos[:, None], ids, -1)
            keys = _GatherLatent.apply(kv[s], cp, cache, j)
        if x.is_cuda:
            from ..deepseekv41.ops.sparse_attention import sparse_attention

            ctx = sparse_attention(
                q[s][None], keys[None, :, None], ids[None, :, None], scale, d_v=latent.size(-1), attn_sink=sink
            )[0]
        else:
            logits = torch.einsum("qhd,kd->hqk", q[s], keys) * scale
            mask = (ids[:, :, None] == torch.arange(len(keys), device=keys.device)[None, None]).any(1)
            logits.masked_fill_(~mask, -torch.inf)
            probs = torch.cat((logits, sink[:, None, None].expand(-1, n, 1)), -1).softmax(-1)[..., :-1]
            ctx = torch.einsum("hqk,kd->qhd", probs, keys[:, : latent.size(-1)])
        outputs.append(torch.bmm(ctx.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1))
    return layer._gated_output(x, join_rows(outputs).flatten(1), None)


def sequence_attention(
    layer: Attention,
    x: Tensor,
    lengths: tuple[int, ...],
    coords: Tensor | None,
    positions: Tensor,
    cp: dist.ProcessGroup,
    replay: dict | None,
) -> Tensor:
    c = cp.size()
    if x.is_cuda and x.dtype != torch.bfloat16:
        raise ValueError("HY4 sequence CP requires BF16 on CUDA")
    if layer.compressed_indexer is not None:
        return absorbed_attention(layer, x, lengths, coords, positions, cp, replay)
    if layer.heads % c:
        raise ValueError("HY4 sequence CP must divide attention heads")
    cache = replay if len(x) <= PACKED_TOKEN_LIMIT else None
    # All peers share document lengths in mirrored CP. A single short
    # half requires the regular per-document path on every rank.
    if (
        x.is_cuda
        and (layer.window, layer.heads, layer.nope, layer.rope, layer.v) == (512, 64, 192, 64, 256)
        and all(n % 2 == 0 and n >= 1022 for n in lengths)
    ):
        from .fa4 import Flash4
        from .qkv import WindowQKV

        query, latent, rope, _, angles = layer._latent(x, positions, coords)
        projected = layer.kv_b_proj(latent).view(len(x), layer.heads, 448)
        packed = WindowQKV.apply(query, projected, rope, angles, lengths, cp)
        del query, projected, rope, latent, _
        chunks = []
        for j, n in enumerate(lengths):
            q, k, v = packed[3 * j : 3 * j + 3]
            half = n // 2
            halo = layer.window - 1
            first = half + (halo if cp.rank() else 0)
            cu = _cu(x.device, 0, half, n), _cu(x.device, 0, first, len(k))
            chunks.append(
                Flash4.apply(q, k, v, layer.learnable_sink_param, cu, half + halo, layer.window, None, cache, j)
            )
        return layer._gated_output(x, join_rows(chunks).flatten(1), None)
    q, k, v, _, _ = layer._project(x, positions, coords, packed=x.is_cuda)
    sink = layer.learnable_sink_param.chunk(c)[cp.rank()]
    chunks = []
    spans = zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True)
    for j, (q_doc, k_doc, v_doc) in enumerate(spans):
        n = len(q_doc)
        if layer.window and 1 < layer.window <= n // 2 + 1:
            chunks.append(window_attention(layer, q_doc, k_doc, v_doc, cp, cache, j))
            continue
        a, b, d = (to_heads(t, cp) for t in (q_doc, k_doc, v_doc))
        if not x.is_cuda:
            y = reference(a, b, d, sink, layer.window)
        else:
            from .fa4 import Flash4

            cu = _cu(x.device, 0, n * c)
            y = Flash4.apply(a, b, d, sink, cu, n * c, layer.window, None, cache, j)
        chunks.append(to_rows(y, cp))
    return layer._gated_output(x, join_rows(chunks).flatten(1), None)
