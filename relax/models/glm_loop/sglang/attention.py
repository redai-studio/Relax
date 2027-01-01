# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""BF16 MLA with distinct prefix and recurrent KV banks."""

import torch
from torch import Tensor


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1).to(x.dtype)


def _topk(query: Tensor, key: Tensor, weights: Tensor, valid: Tensor, topk: int) -> Tensor:
    scores = (query.float() @ key.transpose(-2, -1)).relu_()
    scores = (weights.unsqueeze(1) @ scores).squeeze(1)
    return scores.masked_fill_(~valid, -torch.inf).topk(topk, dim=-1).indices


def select_prefix(query: Tensor, key: Tensor, weights: Tensor, causal: Tensor, topk: int) -> Tensor:
    """Bound the FP32 [queries, index heads, keys] prefill scores to 512 MiB per block."""
    if key.size(0) <= topk:
        return causal
    rows = max(1, (512 << 20) // (4 * query.size(1) * key.size(0)))
    key = key.float()
    selected = torch.zeros_like(causal)
    for start in range(0, query.size(0), rows):
        block = slice(start, start + rows)
        indices = _topk(query[block], key, weights[block], causal[block], topk)
        selected[block].scatter_(1, indices, True)
    return selected & causal


def decode_slots(slots: Tensor, lengths: Tensor, window: int) -> tuple[Tensor, Tensor]:
    """Mask unused request slots before sharing the slot tables across all layers."""
    positions = torch.arange(slots.size(1), device=slots.device)
    prefix = slots.masked_fill(positions >= lengths[:, None], -1)
    recent = lengths[:, None] - torch.arange(window, 0, -1, device=slots.device)
    return prefix, slots.gather(1, recent.clamp_min(0)).masked_fill_(recent < 0, -1)


def select_slots(
    query: Tensor, keys: Tensor, weights: Tensor, slots: Tensor, topk: int, lengths: Tensor | None = None
) -> Tensor:
    """Decode one query per request and keep physical indices instead of a dense mask."""
    if slots.size(1) <= topk:
        return slots
    if lengths is not None and topk == 2048:
        from .decode import index_slots

        return index_slots(query, keys, weights, slots, lengths)
    indices = _topk(query, keys[slots].float(), weights, slots >= 0, topk)
    # Match the eager prefix order when all requests fit under topk during graph replay.
    return torch.where((slots[:, topk] >= 0).any(), slots.gather(1, indices), slots[:, :topk])


def attend(
    query: Tensor, prefix: Tensor, selected: Tensor, recent: Tensor | None, window: int, rank: int, scale: float
) -> Tensor:
    """One request. Query rows correspond to the last q_len tokens of the cached sequence."""
    if recent is not None:
        rows = torch.arange(-query.size(1), 0, device=query.device)
        cols = torch.arange(-recent.size(0), 0, device=query.device)
        age = rows[:, None] - cols
        selected = torch.cat((selected, (age >= 0) & (age < window)), dim=-1)
        prefix = torch.cat((prefix, recent))
    logits = (query @ prefix.T).float().mul_(scale)
    probs = logits.masked_fill_(~selected, -torch.inf).softmax(-1).to(query.dtype)
    return probs @ prefix[:, :rank]
