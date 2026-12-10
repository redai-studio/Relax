# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Physical CP ownership.

Layout partitions never introduce attention/document resets.
"""

import torch

from relax.utils.env import Envs


def midpoint(length, size):
    # Each half must be divisible by 2*CP, including already-packed odd chunk widths.
    return (length // (4 * size)) * (2 * size)


def ranges(length: int, size: int, rank: int) -> tuple[tuple[int, int], ...]:
    """Global half-open intervals in the order stored on this rank."""
    if size == 1:
        return ((0, length),)
    if length % (2 * size) or not 0 <= rank < size:
        raise ValueError(f"Invalid CP geometry: {length=}, {size=}, {rank=}")
    halves = (0, length)
    if Envs.RELAX_QWEN38_CP_DOUBLE_ZIGZAG:
        halves = (0, midpoint(length, size), length)
    result = []
    for start, stop in zip(halves, halves[1:]):
        width = (stop - start) // (2 * size)
        for chunk in (rank, 2 * size - rank - 1):
            begin = start + chunk * width
            result.append((begin, begin + width))
    return tuple(result)


def partition_bounds(cu: torch.Tensor, size: int) -> torch.Tensor:
    """Virtual bounds for legacy two-piece *permutation* primitives only."""
    mid = cu[:-1] + midpoint(cu.diff(), size)
    return torch.cat((torch.stack((cu[:-1], mid), dim=1).flatten(), cu[-1:]))


def local_positions(cu: torch.Tensor, rows: int, size: int, rank: int) -> torch.Tensor:
    """Map local packed rows to global coordinates without a device-to-host
    read."""
    if size > 1 and Envs.RELAX_QWEN38_CP_DOUBLE_ZIGZAG:
        cu = partition_bounds(cu, size)
    local = torch.arange(rows, dtype=torch.long, device=cu.device)
    bounds = cu.long() // size
    docs = torch.searchsorted(bounds[1:], local, right=True)
    start = bounds[docs]
    relative = local - start
    width = (bounds[docs + 1] - start) // 2
    offset = torch.where(relative < width, rank, 2 * size - 2 - rank)
    return start * size + relative + width * offset
