# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GLM-5.4 packed token positions and the two passes of its recurrent region."""

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def packed_positions(tokens: Tensor, starts: Tensor, grid: Tensor | None, image_id: int, merge: int) -> Tensor:
    """Return [tokens, 3] MRoPE coordinates. Images advance by their longest merged axis."""
    rows = torch.arange(tokens.numel(), device=tokens.device)
    if grid is None or not grid.numel():
        return (rows - starts)[:, None].expand(-1, 3)

    image = tokens.reshape(-1) == image_id
    first = image & ~F.pad(image[:-1], (1, 0))
    last = image & ~F.pad(image[1:], (0, 1))
    t, h, w = grid.long()[first.cumsum(0) - 1].unbind(-1)
    h, w = h // merge, w // merge
    offset = rows - torch.where(first, rows, 0).cummax(0).values
    coords = torch.stack((offset // (h * w), offset // w % h, offset % w), dim=-1)
    advance = torch.where(last, torch.maximum(t, torch.maximum(h, w)), (~image).long())
    base = advance.cumsum(0) - advance
    return (base - base[starts])[:, None] + torch.where(image[:, None], coords, 0)


def mrope_axes(sections: Sequence[int]) -> list[int]:
    """Interleave T/H/W pairs, advancing to the next axis once a quota is exhausted."""
    remaining = list(sections)
    axes = []
    for pair in range(sum(sections)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


def two_bank_indices(topk: Tensor, starts: Tensor, window: int, row_start: int = 0) -> Tensor:
    """Keep the sparse prefix and the current window distinct, including overlapping positions."""
    row_end = row_start + topk.size(1)
    rows = torch.arange(row_start, row_end, device=starts.device, dtype=torch.int32)
    recent = rows[:, None] + torch.arange(1 - window, 1, device=starts.device, dtype=torch.int32)
    recent = torch.where(recent >= starts[row_start:row_end, None], recent + starts.numel(), -1)
    return torch.cat((topk, recent.unsqueeze(0)), dim=-1)


def routing_columns(layer: int, start: int, count: int, depth: int) -> tuple[int, ...]:
    """Keep physical indices for pass one and append the repeated MoE calls after the coda."""
    if start <= layer < start + count:
        return layer, depth + layer - start
    return (layer,)


def run_loop(hidden: Tensor, gates: nn.ModuleList, layers: range, run: Callable) -> Tensor:
    """Each pass uses the same physical layers. Pass KV as explicit checkpoint outputs and inputs."""
    prefix = {}
    for cycle, gate in enumerate(gates):
        residual = hidden
        beta = gate(F.rms_norm(residual, (residual.shape[-1],))).sigmoid()
        for layer in layers:
            if cycle == 0:
                hidden, prefix[layer] = run(layer, hidden, None)
            else:
                hidden = run(layer, hidden, prefix.pop(layer))
        hidden = residual + beta * (hidden - residual)
    return hidden
