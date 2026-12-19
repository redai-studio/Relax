# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Expand selected document-local blocks for mixed QSA attention."""

from typing import Any

import torch
from torch import Tensor


def token_routes(
    selection: Any,
    batch: int,
    sequence_length: int,
    *,
    query_positions: Tensor | None = None,
    query_ids: Tensor | None = None,
) -> Tensor:
    """Expand each selected four-token block and the current incomplete
    tail."""
    ids = selection.selected_ids.view(batch, sequence_length, -1)
    positions = selection.positions
    if query_ids is not None:
        # Bitwise CP slices a global selection. Keep serving's TopK order,
        # including invalid slots, rather than sorting local DoSA routes.
        if query_positions is not None or batch != 1 or query_ids.ndim != 1:
            raise ValueError("Global QSA selection requires one packed row and only local query IDs")
        rows = query_ids.long()
        ids = ids.index_select(1, rows)
        positions = positions.index_select(1, rows)
        physical = query_ids.to(torch.int32).view(1, -1)
    elif query_positions is None:
        physical = torch.arange(sequence_length, device=ids.device, dtype=torch.int32).view(1, -1)
    else:
        if query_positions.shape != (sequence_length,) or batch != 1:
            raise ValueError("Local-Q token routes require one packed row and one physical index per local query")
        physical = query_positions.to(torch.int32).view(1, -1)
        # DoSA boundary and rank-ordered radix are equivalent as sets only.
        # Canonicalize both before Grouped so the kernel sees the same reduction order.
        ids = ids.sort(dim=-1).values
    document_start = physical - positions
    offsets = torch.arange(selection.compress_ratio, device=ids.device, dtype=torch.int32)
    selected = document_start[..., None, None] + ids[..., None] * selection.compress_ratio + offsets
    selected = selected.masked_fill(ids[..., None] < 0, -1).flatten(-2)
    tail_offsets = torch.arange(selection.compress_ratio - 1, device=ids.device, dtype=torch.int32)
    tail_count = (positions + 1) % selection.compress_ratio
    tail_start = document_start + (positions // selection.compress_ratio) * selection.compress_ratio
    tail = (tail_start[..., None] + tail_offsets).masked_fill(tail_offsets >= tail_count[..., None], -1)
    return torch.cat((selected, tail), dim=-1).contiguous()
