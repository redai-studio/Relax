# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Dense causal attention for documents fully covered by GLM KPool."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class MixedKPool:
    # Dense spans use local Q rows and global KV offsets. Sparse IDs stay global.
    dense: list[tuple[int, int, int, int]]
    sparse_rows: torch.Tensor
    all_dense: bool

    def combine(self, query: torch.Tensor, key: torch.Tensor, sparse: torch.Tensor, scale: float) -> torch.Tensor:
        from torch.nn.attention.bias import causal_lower_right

        output = torch.empty_like(query)
        if self.sparse_rows.numel():
            output.index_copy_(0, self.sparse_rows, sparse)
        for start, stop, kv_start, kv_end in self.dense:
            q = query[start:stop].permute(1, 2, 0, 3)
            # A TP shard can begin inside a document. Align its final Q with the final visible K.
            length = stop - start
            kv = key[kv_start:kv_end].permute(1, 2, 0, 3)
            kv = kv.expand(-1, q.size(1), -1, -1)
            bias = causal_lower_right(length, kv.size(2))
            attended = F.scaled_dot_product_attention(q, kv, kv, attn_mask=bias, scale=scale)
            output[start:stop] = attended.permute(2, 0, 1, 3)
        return output


def split_documents(
    bounds: list[int], budget: int, pool_size: int, offset: int, rows: int, device: torch.device
) -> MixedKPool | None:
    """KPool selects complete pools plus the incomplete causal tail."""
    dense, sparse = [], []
    all_dense = True
    for left, right in zip(bounds, bounds[1:]):
        short = (right - left) // pool_size <= budget // pool_size
        all_dense &= short
        start, stop = max(left, offset), min(right, offset + rows)
        if start >= stop:
            continue
        if short:
            dense.append((start - offset, stop - offset, left, stop))
        else:
            sparse.append((start - offset, stop - offset))
    if not dense:
        return None
    indices = [torch.arange(start, stop, device=device) for start, stop in sparse]
    sparse_rows = torch.cat(indices) if indices else torch.empty(0, dtype=torch.long, device=device)
    return MixedKPool(dense, sparse_rows, all_dense)
