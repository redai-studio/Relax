# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One temporary transport slab and one device copy per encoded batch."""

from time import perf_counter
from typing import Sequence

import numpy as np
import torch


class EncodedBatch:
    """Copy homogeneous NumPy bodies into a single owned slab.

    Element offsets describe each body's position without retaining the bodies.
    CUDA destinations use pinned staging and a nonblocking transfer on the
    caller's current stream. The slab is never inserted into the body cache.
    """

    def __init__(self, blocks: Sequence[np.ndarray], device: torch.device) -> None:
        if not blocks or any(block.dtype != blocks[0].dtype for block in blocks):
            raise ValueError("Encoded batch requires nonempty homogeneous bodies")
        dtype = torch.from_numpy(blocks[0]).dtype
        words = sum(block.size for block in blocks)
        started = perf_counter()
        host = torch.empty(words, dtype=dtype, pin_memory=device.type == "cuda")
        self.pin_seconds = perf_counter() - started
        started = perf_counter()
        host_array = host.numpy()
        offset = 0
        self.element_offsets = []
        for block in blocks:
            host_array[offset : offset + block.size].reshape(block.shape)[:] = block
            self.element_offsets.append(offset)
            offset += block.size
        self.fill_seconds = perf_counter() - started
        started = perf_counter()
        self.slab = host.to(device, non_blocking=True)
        self.h2d_seconds = perf_counter() - started
