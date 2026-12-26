# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025-2026 RadixArk, Inc. (miles).
# Copyright 2025 Zhipu AI.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Relax.

"""Dispatch Flash/Grouped sparse GQA by document length."""

import torch

from relax.models.qwen3_8.ops.qsa_mixed_ops.cudnn import _flash as short_attention
from relax.models.qwen3_8.ops.qsa_mixed_ops.cudnn import document_groups
from relax.models.qwen3_8.ops.qsa_mixed_ops.geometry import validate_geometry
from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped import attention_bf16


def long_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, scale: float
) -> torch.Tensor:
    validate_geometry("grouped", q.shape[1], k.shape[1], q.shape[-1], k.shape[-1])
    assert k.shape == v.shape
    return attention_bf16(q, k, v, indices, scale)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, scale: float) -> torch.Tensor:
    if q.shape[0] == 0:
        return q.clone()
    bounds = getattr(indices, "_qsa_bounds", (0, q.shape[0]))
    short, long = document_groups(bounds, q.shape[0], dense_limit=indices.shape[1] - 1)
    if not short:
        return long_attention(q, k, v, indices, scale)
    lengths = tuple(end - start for start, end in short)
    if not long:
        return short_attention(q, k, v, lengths, scale)

    outputs, order = [], []
    for group in (short, long):
        rows = torch.cat([torch.arange(a, b, device=q.device) for a, b in group])
        local = [tensor.index_select(0, rows) for tensor in (q, k, v)]
        if group is short:
            output = short_attention(*local, lengths, scale)
        else:
            selected = indices.index_select(0, rows)
            # Each key shifts by the same offset as its query in the packed group.
            offsets = torch.arange(rows.numel(), device=q.device) - rows
            selected = torch.where(selected >= 0, selected + offsets[:, None].to(selected.dtype), selected)
            output = long_attention(*local, selected, scale)
        outputs.append(output)
        order.append(rows)
    permutation = torch.cat(order)
    inverse = torch.empty_like(permutation)
    inverse.scatter_(0, permutation, torch.arange(q.shape[0], device=q.device))
    return torch.cat(outputs).index_select(0, inverse)
