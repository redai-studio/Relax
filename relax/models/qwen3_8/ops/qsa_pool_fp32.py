# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Ordered FP32 key pooling for packed and rectangular QSA layouts."""

import torch
from torch import Tensor


def pool_complete_keys(
    raw_keys: Tensor, doc_ids: Tensor, positions: Tensor, num_docs: int, ratio: int
) -> tuple[Tensor, Tensor]:
    """Return complete block means in document order and the per-document
    counts."""
    docs = doc_ids.long()
    lengths = torch.zeros(num_docs, dtype=torch.int32, device=raw_keys.device)
    lengths.scatter_add_(0, docs, torch.ones_like(doc_ids, dtype=torch.int32))
    counts = lengths // ratio

    # CP reconstruction restores token order. Drop each document's tail before
    # grouping, then add in order: CUDA index_add_ can reorder floating-point sums.
    complete = positions < counts[docs] * ratio
    blocks = raw_keys[complete].reshape(-1, ratio, raw_keys.shape[-1])
    total = blocks[:, 0].float()
    for offset in range(1, ratio):
        total = total + blocks[:, offset].float()
    return (total / ratio).to(raw_keys.dtype), counts


def pool_padded_keys(
    raw_keys: Tensor, doc_ids: Tensor, positions: Tensor, num_docs: int, max_doc_len: int, ratio: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Place each document's complete blocks at the start of its own row."""
    means, counts = pool_complete_keys(raw_keys, doc_ids, positions, num_docs, ratio)
    columns = torch.arange(max_doc_len // ratio, device=raw_keys.device)
    valid = columns[None, :] < counts[:, None]
    pooled = raw_keys.new_zeros((num_docs, columns.numel(), raw_keys.shape[-1]))
    pooled[valid] = means
    return pooled, (columns * ratio).expand(num_docs, -1), valid
