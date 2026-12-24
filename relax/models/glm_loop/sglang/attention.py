# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Eager BF16 MLA with distinct prefix and recurrent KV banks."""

import torch
from torch import Tensor


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1).to(x.dtype)


def select_prefix(query: Tensor, key: Tensor, weights: Tensor, causal: Tensor, topk: int) -> Tensor:
    """Apply the learned indexer only when the visible prefix can exceed top-k."""
    if key.size(0) <= topk:
        return causal
    scores = (query.float() @ key.float().T).relu_()
    scores = (weights.unsqueeze(1) @ scores).squeeze(1)
    indices = scores.masked_fill_(~causal, -torch.inf).topk(topk, dim=-1).indices
    return torch.zeros_like(causal).scatter_(1, indices, True) & causal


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
