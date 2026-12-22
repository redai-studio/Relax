# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Context parallelism for packed HY4 training."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from .attention import PACKED_TOKEN_LIMIT
from .routing import _Exchange


class ContextPlan(NamedTuple):
    """No document assignment means every rank owns mirrored spans of each
    document."""

    lengths: tuple[int, ...]
    bins: list[list[int]] | None
    cp: dist.ProcessGroup

    def owner_tokens(self, ep: dist.ProcessGroup) -> list[int] | None:
        """Lengths in EP rank order, only when all peers share the same CP
        plan."""
        ranks = dist.get_process_group_ranks(self.cp)
        owners = dist.get_process_group_ranks(ep)
        if not set(owners).issubset(ranks):
            return None
        if self.bins is None:
            return [sum(self.lengths) // self.cp.size()] * len(owners)
        return [sum(self.lengths[j] for j in self.bins[ranks.index(r)]) for r in owners]

    @property
    def max_tokens(self) -> int:
        if self.bins is None:
            return sum(self.lengths) // self.cp.size()
        return max(sum(self.lengths[j] for j in rank) for rank in self.bins)


def assign(lengths, size):
    if len(lengths) < size or not size or min(lengths) < 1:
        raise ValueError("A HY4 pack needs at least one complete document per context rank")
    bins = [[] for _ in range(size)]
    totals = [0] * size
    for j in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        k = min(range(size), key=totals.__getitem__)
        bins[k].append(j)
        totals[k] += lengths[j]
    return [sorted(indices) for indices in bins]


def zigzag(x, lengths, bins, cp):
    """Move only the collapsed final hidden states to Megatron's loss
    layout."""
    size, rank = cp.size(), cp.rank()
    local = [lengths[j] for j in bins[rank]]
    if sum(local) != x.shape[0] or any(n % (2 * size) for n in lengths):
        raise ValueError("Missing CP alignment")
    parts = [doc.reshape(2 * size, -1, x.shape[-1]) for doc in x.split(local)]
    # Pack the first and mirrored halves per destination, then exchange.
    block = torch.cat(parts, dim=1)
    send = torch.cat((block[:size], block[size:].flip(0)), dim=1).flatten(0, 1)
    recv = [sum(lengths[j] for j in group) // size for group in bins]
    result = _Exchange.apply(send, [recv[rank]] * size, recv, cp)
    chunks = [None] * len(lengths)
    for by_src, group in zip(result.split(recv), bins, strict=True):
        widths = [lengths[j] // (2 * size) for j in group]
        halves = by_src.reshape(2, -1, x.shape[-1]).split(widths, dim=1)
        for j, part in zip(group, halves, strict=True):
            chunks[j] = part.flatten(0, 1)
    return torch.cat(chunks)


def local_inputs(ids, params, layout, pixels, cp, first):
    cu = params.cu_seqlens_q_cpu
    valid = params.valid_seqlens_q_cpu
    lengths = tuple(b - a for a, b in zip(cu, cu[1:]))
    if not layout:
        layout = ((),) * len(valid)
    if len(valid) != len(layout) or len(lengths) != len(valid) or sum(lengths) != ids.numel() or ids.shape[0] != 1:
        raise ValueError(
            f"Incomplete global THD row {len(valid)=} {len(layout)=} {len(lengths)=} {sum(lengths)=} {ids.shape=}"
        )
    # For a small number of long trajectories, a whole document cannot be
    # balanced across CP. Keep global token and image metadata until Stage
    # constructs the loss-aligned local slices, including Engram predecessors.
    if len(lengths) < cp.size() or max(lengths) > PACKED_TOKEN_LIMIT:
        return ids, lengths, layout if any(layout) else (), pixels, ContextPlan(lengths, None, cp)
    bins = assign(lengths, cp.size())
    docs = bins[cp.rank()]
    ids = torch.cat([ids[:, cu[j] : cu[j + 1]] for j in docs], dim=1)
    sizes = [sum(h * w for _, h, w in spans) for spans in layout]
    local_layout = tuple(layout[j] for j in docs)
    if first and any(sizes):
        buf = pixels.split(sizes)
        pixels = torch.cat([buf[j] for j in docs]) if any(local_layout) else None
    if not any(local_layout):
        local_layout = ()
    return ids, tuple(lengths[j] for j in docs), local_layout, pixels, ContextPlan(lengths, bins, cp)
