# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Document-bounded PLE input windows for four-way Zigzag CP."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
from torch.distributed.nn.functional import all_gather

from relax.utils.data import zigzag


if TYPE_CHECKING:
    from megatron.core.transformer.per_layer_embedding import PerLayerEmbedding


def quad_halo_windows(
    layer: PerLayerEmbedding,
    hidden: torch.Tensor,
    lengths: tuple[int, ...],
    group: torch.distributed.ProcessGroup,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return hidden rows, global IDs, document positions and local output
    indices."""
    halo = layer.halo
    size, rank = group.size(), group.rank()
    device = hidden.device
    # (global start, global end, owner, local offset, offset in owner's halo payload)
    segments = []
    send = []
    windows = []
    offset = 0
    halo_width = 0
    for base, length in zip(accumulate((0, *lengths)), lengths, strict=False):
        doc = []
        for peer in range(size):
            local = offset
            slot = halo_width
            for lo, hi in zigzag.ranges(length, size, peer):
                n = hi - lo
                if not n:
                    continue
                tail = min(halo, n)
                doc.append((base + lo, base + hi, peer, local, slot))
                if peer == rank:
                    send.append(hidden.narrow(0, local + n - tail, tail))
                    windows.append((base, base + lo, base + hi))
                local += n
                slot += tail
        segments.extend(sorted(doc))
        offset = local
        halo_width = slot
    if mode == "adaptive":
        mode = "halo" if all(hi - lo >= halo for lo, hi, *_ in segments) else "full"

    def indices(intervals):
        return torch.cat([torch.arange(a, b, device=device, dtype=torch.long) for a, b in intervals])

    rows = [(max(base, lo - halo), hi) for base, lo, hi in windows]
    ids = indices(rows)
    positions = indices([(a - base, hi - base) for (a, hi), (base, _, _) in zip(rows, windows, strict=True)])
    keeps = []
    end = 0
    for (a, hi), (_, lo, _) in zip(rows, windows, strict=True):
        keeps.append((end + lo - a, end + hi - a))
        end += hi - a
    if mode == "full":
        from megatron.core.ssm.mamba_context_parallel import reconstruct_tensor_cp

        source = reconstruct_tensor_cp(hidden, layer._cp_packed_seq_params, dim=0, differentiable=True)
        return source.index_select(0, ids), ids, positions, indices(keeps)
    if mode != "halo":
        raise ValueError(f"Invalid PLE input halo transport {mode!r}")
    if halo_width:
        boundaries = all_gather(torch.cat(send), group=group)
        source = torch.cat((hidden, *boundaries))
    else:
        source = hidden
    # Each remote intersection is a suffix of its owner's segment.
    ends = [item[1] for item in segments]
    reads = []
    for a, b in rows:
        i = bisect_right(ends, a)
        while a < b:
            lo, hi, peer, local, slot = segments[i]
            stop = min(b, hi)
            if peer == rank:
                start = local + a - lo
            else:
                tail = min(halo, hi - lo)
                start = len(hidden) + peer * halo_width + slot + a - (hi - tail)
            reads.append((start, start + stop - a))
            a, i = stop, i + 1
    return source.index_select(0, indices(reads)), ids, positions, indices(keeps)
