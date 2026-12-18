# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""SM copies between flat CUDA storage and mapped pinned host storage."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["nbytes"])
def _activation_copy_kernel(dst, src, nbytes, TILE: tl.constexpr):
    # Keep the grid small even for GiB saves. Each CTA moves multiple tiles.
    for base in range(tl.program_id(0) * TILE, nbytes, tl.num_programs(0) * TILE):
        offsets = base + tl.arange(0, TILE)
        mask = offsets < nbytes
        data = tl.load(src + offsets, mask=mask, other=0)
        tl.store(dst + offsets, data, mask=mask)


def copy_on_sm(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Launch on the worker's current stream.

    The queue owns both allocations through completion. Pass tensors so Triton
    resolves device-visible addresses.
    """
    _activation_copy_kernel[(2,)](dst.view(torch.uint8), src.view(torch.uint8), src.nbytes, TILE=4096, num_warps=8)
