# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fused lossless ordered-ID packing and direct local-row unpacking."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _encode(
    X,
    Y,
    ROW_STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    OUT_COL_STRIDE: tl.constexpr,
    N,
    BLOCK: tl.constexpr,
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // 1024, pos % 1024
    low = tl.load(X + row * ROW_STRIDE + (col * 2) * COL_STRIDE, pos < N, other=0).to(tl.uint32)
    high = tl.load(X + row * ROW_STRIDE + (col * 2 + 1) * COL_STRIDE, pos < N, other=0).to(tl.uint32)
    tl.store(Y + row * OUT_ROW_STRIDE + col * OUT_COL_STRIDE, (low & 65535) | ((high & 65535) << 16), pos < N)


@triton.jit
def _decode(X, Y, MAP, SOURCE, DEST, OFFSET, CONTIGUOUS: tl.constexpr, COUNT, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if CONTIGUOUS:
        source, destination = SOURCE + row, DEST + row
        offset = OFFSET
    else:
        source = tl.load(MAP + row)
        destination = tl.load(MAP + COUNT + row)
        offset = tl.load(MAP + 2 * COUNT + row)
    words = tl.load(X + source * 1024 + col // 2, col < 2048, other=0).to(tl.uint32)
    ids = (words >> ((col % 2) * 16)) & 65535
    result = tl.where(ids == 65535, -1, ids.to(tl.int32) + offset)
    tl.store(Y + destination * 2048 + col, result, col < 2048)


def encode(indices: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    output = (
        out if out is not None else torch.empty((indices.shape[0], 1024), device=indices.device, dtype=torch.int32)
    )
    if output.numel():
        _encode[(triton.cdiv(output.numel(), 1024),)](
            indices,
            output,
            indices.stride(0),
            indices.stride(1),
            output.stride(0),
            output.stride(1),
            output.numel(),
            1024,
        )
    return output


def decode_into(data, rows, destinations, key_offsets, output):
    if not len(rows):
        return
    offsets = key_offsets[destinations].numpy()
    contiguous = bool(
        np.all(np.diff(rows) == 1) and np.all(np.diff(destinations) == 1) and np.all(offsets == offsets[0])
    )
    coordinates = output  # Unused pointer for the contiguous specialization.
    if not contiguous:
        host = torch.empty((3, len(rows)), dtype=torch.long, pin_memory=True)
        host[0].numpy()[:] = rows
        host[1].numpy()[:] = destinations
        host[2].numpy()[:] = offsets
        coordinates = host.to(output.device, non_blocking=True)
    _decode[(len(rows), 4)](
        data,
        output,
        coordinates,
        int(rows[0]),
        int(destinations[0]),
        int(offsets[0]),
        contiguous,
        len(rows),
        512,
    )
