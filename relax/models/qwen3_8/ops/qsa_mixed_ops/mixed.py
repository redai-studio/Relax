# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025-2026 RadixArk, Inc. (miles).
# Copyright 2025 Zhipu AI.
# SPDX-License-Identifier: Apache-2.0
# Adapted for Relax.

"""Dispatch Flash/Grouped sparse GQA by document length."""

from collections.abc import Sequence

import torch

from relax.models.qwen3_8.ops.qsa_mixed_ops.geometry import validate_geometry
from relax.models.qwen3_8.ops.qsa_mixed_ops.grouped import attention_bf16
from relax.utils.env import Envs


def short_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bounds: Sequence[int], scale: float
) -> torch.Tensor:
    from flash_attn import flash_attn_varlen_func

    cu = torch.tensor(bounds, device=q.device, dtype=torch.int32)
    maximum = max(b - a for a, b in zip(bounds, bounds[1:]))
    return flash_attn_varlen_func(
        q.contiguous(), k.contiguous(), v.contiguous(), cu, cu, maximum, maximum, softmax_scale=scale, causal=True
    )


def long_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, scale: float
) -> torch.Tensor:

    validate_geometry("grouped", q.shape[1], k.shape[1], q.shape[-1], k.shape[-1])
    assert k.shape == v.shape
    return attention_bf16(q, k, v, indices, scale, block_k=64, gradient_group=None)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, scale: float) -> torch.Tensor:
    if q.shape[0] == 0:
        return q.clone()
    bounds = getattr(indices, "_qsa_bounds", (0, q.shape[0]))
    budget = indices.shape[1] - 4
    flash_max_len = Envs.RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN
    if flash_max_len == -1:
        flash_max_len = budget + 3
    if not 0 <= flash_max_len <= budget + 3:
        raise ValueError("Mixed QSA Flash maximum length exceeds the dense selector budget")
    groups = [[], []]
    for start, end in zip(bounds, bounds[1:]):
        length = end - start
        if length == 0:
            continue
        kind = 0 if length <= flash_max_len else 1
        groups[kind].append((start, end))
    if sum(bool(group) for group in groups) <= 1:
        if groups[1]:
            return long_attention(q, k, v, indices, scale)
        return short_attention(q, k, v, bounds, scale)

    outputs, order = [], []
    for kind, group in enumerate(groups):
        if not group:
            continue
        rows = torch.cat([torch.arange(a, b, device=q.device) for a, b in group])
        local_bounds = [0]
        for a, b in group:
            local_bounds.append(local_bounds[-1] + b - a)
        local = [tensor.index_select(0, rows) for tensor in (q, k, v)]
        if kind == 0:
            output = short_attention(*local, local_bounds, scale)
        else:
            selected = indices.index_select(0, rows)
            offsets = torch.cat(
                [
                    torch.full((b - a, 1), new_start - a, device=q.device, dtype=indices.dtype)
                    for (a, b), new_start in zip(group, local_bounds)
                ]
            )
            selected = torch.where(selected >= 0, selected + offsets, selected)
            selected._qsa_bounds = tuple(local_bounds)
            output = long_attention(*local, selected, scale)
        outputs.append(output)
        order.append(rows)
    permutation = torch.cat(order)
    inverse = torch.empty_like(permutation)
    inverse.scatter_(0, permutation, torch.arange(q.shape[0], device=q.device))
    return torch.cat(outputs).index_select(0, inverse)
