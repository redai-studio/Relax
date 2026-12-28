# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Pure-Torch bilinear positional embedding lookup shared by training and SGLang."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor


if TYPE_CHECKING:
    from collections.abc import Sequence


def bilinear_indices_and_weights(
    grid_thw: Tensor | Sequence[Sequence[int]],
    side: int,
    *,
    use_ij_pos_encoding: bool = False,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Bilinear resample of the learned vision position table with zero padding.

    Matches ``F.grid_sample(..., mode="bilinear", padding_mode="zeros", align_corners=False)``.
    Muse Glimmer 1.0 samples the grid with ``indexing="xy"`` (height and width
    swapped); Muse Glimmer 1.5 sets ``use_ij_pos_encoding=True`` and uses
    ``indexing="ij"`` (canonical height, width order).

    Pass CPU ``grid_thw`` (or a Python sequence) together with ``device`` to
    avoid GPU->CPU synchronization while keeping index/weight math on ``device``.
    """
    if device is not None:
        target_device = torch.device(device)
    elif isinstance(grid_thw, Tensor):
        target_device = grid_thw.device
    else:
        target_device = torch.device("cpu")

    grid_rows = grid_thw.tolist() if isinstance(grid_thw, Tensor) else grid_thw

    index_parts: list[list[Tensor]] = [[] for _ in range(4)]
    weight_parts: list[list[Tensor]] = [[] for _ in range(4)]
    for temporal, height, width in grid_rows:
        if use_ij_pos_encoding:
            t, h, w = int(temporal), int(height), int(width)
        else:
            t, h, w = int(temporal), int(width), int(height)
        h_grid = (torch.arange(h, device=target_device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=target_device).float() + 0.5) * (side / w) - 0.5
        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()
        h_floor_valid = (h_floor >= 0) & (h_floor < side)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil < side)
        w_floor_valid = (w_floor >= 0) & (w_floor < side)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil < side)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)
        corner_indices = (
            (h_floor[:, None] * side + w_floor[None, :]).flatten(),
            (h_floor[:, None] * side + w_ceil[None, :]).flatten(),
            (h_ceil[:, None] * side + w_floor[None, :]).flatten(),
            (h_ceil[:, None] * side + w_ceil[None, :]).flatten(),
        )
        corner_weights = (
            (
                (1 - h_frac)[:, None] * (1 - w_frac)[None, :] * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            ((1 - h_frac)[:, None] * w_frac[None, :] * (h_floor_valid[:, None] & w_ceil_valid[None, :])).flatten(),
            (h_frac[:, None] * (1 - w_frac)[None, :] * (h_ceil_valid[:, None] & w_floor_valid[None, :])).flatten(),
            (h_frac[:, None] * w_frac[None, :] * (h_ceil_valid[:, None] & w_ceil_valid[None, :])).flatten(),
        )
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))
    return (
        torch.stack([torch.cat(part) for part in index_parts]),
        torch.stack([torch.cat(part) for part in weight_parts]),
    )


__all__ = ["bilinear_indices_and_weights"]
