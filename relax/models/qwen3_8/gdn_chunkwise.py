# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Redistribute one zigzag sequence into contiguous FLA chunks before projection."""

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from relax.utils.data.zigzag import ranges


if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _splits(rows: int, size: int, rank: int) -> tuple[list[int], list[int], int]:
    # Only the last rank may end with a partial 64-token recurrence chunk.
    total = rows * size
    cuts = [(i * rows + 63) // 64 * 64 for i in range(size)] + [total]

    def overlap(src: int, dst: int) -> int:
        left, right = cuts[dst : dst + 2]
        return sum(max(0, min(end, right) - max(start, left)) for start, end in ranges(total, size, src))

    return [overlap(rank, dst) for dst in range(size)], [overlap(src, rank) for src in range(size)], cuts[rank]


@lru_cache(maxsize=128)
def _layout(
    rows: int, group: torch.distributed.ProcessGroup, kernel: int, device: torch.device
) -> tuple[list[int], list[int], "FLACPContext"]:
    from fla.ops.cp import build_cp_context

    send, recv, start = _splits(rows, group.size(), group.rank())
    global_cu = torch.tensor([0, rows * group.size()], dtype=torch.int32, device="cpu")
    local_cu = torch.tensor([0, sum(recv)], dtype=torch.int32, device="cpu")
    context = build_cp_context(
        global_cu.to(device, non_blocking=True), group, conv1d_kernel_size=kernel, cu_seqlens_cpu=global_cu
    )
    # FLA caches the equal-split context. Keep it intact for other callers.
    aligned = replace(
        context,
        cu_seqlens=local_cu.to(device, non_blocking=True),
        cu_seqlens_cpu=local_cu,
        pre_num_conv_tokens=start,
        ordered_state=True,
    )
    return send, recv, aligned


def aligned_input(
    x: torch.Tensor, group: torch.distributed.ProcessGroup, kernel: int
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor], "FLACPContext"]:
    from megatron.core.tensor_parallel.mappings import all_to_all

    send, recv, context = _layout(x.size(0), group, kernel, x.device)
    # In the mirrored half, incoming pieces arrive in descending sequence order.
    reverse = group.rank() >= group.size() // 2
    pieces = [length for length in recv if length]
    local = all_to_all(group, x, recv, send)
    if reverse:
        local = torch.cat(local.split(pieces)[::-1])

    def restore(y: torch.Tensor) -> torch.Tensor:
        if reverse:
            y = torch.cat(y.split(pieces[::-1])[::-1])
        return all_to_all(group, y, send, recv)

    return local, restore, context
