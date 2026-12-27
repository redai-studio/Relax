# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Scoped TE destinations.

The column scope must close before the row scope.
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import torch


@lru_cache(maxsize=2)
def _functions(layout: str) -> tuple[Any, Any]:
    library = ctypes.CDLL(None)
    begin = getattr(library, f"q38_nvfp4_begin_{layout}_output")
    end = getattr(library, f"q38_nvfp4_end_{layout}_output")
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    begin.argtypes = (
        [ptr, size, ptr, size, ptr, size, size]
        if layout == "row"
        else [ptr, ptr, ptr, ptr, size, size, size, size, ctypes.c_int64]
    )
    begin.restype = ctypes.c_int
    end.argtypes = []
    end.restype = ctypes.c_uint64
    return begin, end


@contextmanager
def _scope(layout: str, *args: int) -> Iterator[None]:
    begin, end = _functions(layout)
    status = begin(*args)
    if status:
        raise RuntimeError(f"Invalid or nested NVFP4 {layout} output scope ({status})")
    try:
        yield
    except BaseException:
        end()
        raise
    else:
        calls = end()
        if calls != 1:
            raise RuntimeError(f"Expected one TE cast in the {layout} output scope, got {calls}")


@contextmanager
def direct_output(
    row: tuple, column: tuple | None, ends: torch.Tensor, values: torch.Tensor, start: int, capacity: int, width: int
) -> Iterator[None]:
    """Rows write to a local slice.

    Columns need the global expert ends for swizzled scale placement.
    """
    if (
        start < 0
        or start % 256
        or capacity < 256
        or capacity % 256
        or width <= 0
        or width % 128
        or capacity * width > 2**31 - 1
    ):
        raise ValueError("Invalid TE chunk alignment or int32 extent")
    if (
        values.shape != (capacity, width)
        or not values.is_cuda
        or not values.is_contiguous()
        or values.dtype != torch.bfloat16
    ):
        raise ValueError("Expected the contiguous BF16 input chunk")
    if (
        ends.device != values.device
        or ends.dtype != torch.int32
        or not ends.is_contiguous()
        or ends.ndim != 1
        or not 1 <= ends.numel() <= 64
    ):
        raise ValueError("Expected full expert offsets on the input device")
    total, rem = divmod(row[0].numel() * 2, width)
    if rem or total % 256 or start + capacity > total:
        raise ValueError("Chunk exceeds the output extent")
    for plane in (row,) if column is None else (row, column):
        for tensor, divisor in zip(plane[:2], (2, 16), strict=True):
            if (
                tensor.numel() != total * width // divisor
                or tensor.dtype != torch.uint8
                or tensor.device != values.device
                or tensor.ndim != 1
                or not tensor.is_contiguous()
            ):
                raise ValueError("Invalid NVFP4 data or block scale allocation")
    with _scope(
        "row",
        row[0].data_ptr() + start * width // 2,
        capacity * width // 2,
        row[1].data_ptr() + start * width // 16,
        capacity * width // 16,
        values.data_ptr(),
        capacity,
        width,
    ):
        if column is None:
            yield
        else:
            with _scope(
                "column",
                column[0].data_ptr(),
                column[1].data_ptr(),
                values.data_ptr(),
                ends.data_ptr(),
                ends.numel(),
                total,
                capacity,
                width,
                start,
            ):
                yield
