# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Physical CP ownership.

Layout partitions never introduce attention/document resets.
"""

import torch

from relax.utils.env import Envs


REPEATS = 4


def _cut(length: int | torch.Tensor, size: int, index: int | torch.Tensor) -> int | torch.Tensor:
    """Round each quarter boundary down to a full mirrored CP group."""
    unit = 2 * size
    return (length // unit * index // REPEATS) * unit


def boundaries(length: int, size: int) -> tuple[int, ...]:
    return tuple(_cut(length, size, i) for i in range(REPEATS + 1))


def ranges(length: int, size: int, rank: int) -> tuple[tuple[int, int], ...]:
    """Global half-open intervals in the order stored on this rank."""
    if size == 1:
        return ((0, length),)
    if length % (2 * size) or not 0 <= rank < size:
        raise ValueError(f"Invalid CP geometry: {length=}, {size=}, {rank=}")
    cuts = boundaries(length, size) if Envs.RELAX_QWEN38_CP_QUAD_ZIGZAG else (0, length)
    result = []
    for start, stop in zip(cuts, cuts[1:], strict=False):
        width = (stop - start) // (2 * size)
        for chunk in (rank, 2 * size - rank - 1):
            begin = start + chunk * width
            result.append((begin, begin + width))
    return tuple(result)


def partition_bounds(cu: torch.Tensor, size: int) -> torch.Tensor:
    """Virtual bounds for legacy two-piece *permutation* primitives only."""
    steps = torch.arange(REPEATS, dtype=cu.dtype, device=cu.device)
    starts = cu[:-1, None] + _cut(cu.diff()[:, None], size, steps)
    return torch.cat((starts.flatten(), cu[-1:]))


def local_positions(cu: torch.Tensor, rows: int, size: int, rank: int) -> torch.Tensor:
    """Map local packed rows to global coordinates without a device-to-host
    read."""
    if size > 1 and Envs.RELAX_QWEN38_CP_QUAD_ZIGZAG:
        cu = partition_bounds(cu, size)
    local = torch.arange(rows, dtype=torch.long, device=cu.device)
    bounds = cu.long() // size
    docs = torch.searchsorted(bounds[1:], local, right=True)
    start = bounds[docs]
    relative = local - start
    width = (bounds[docs + 1] - start) // 2
    offset = torch.where(relative < width, rank, 2 * size - 2 - rank)
    return start * size + relative + width * offset
