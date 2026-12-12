# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Install a CUDA NaN-masked native loader slice into a CPU resident weight."""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils._python_dispatch import TorchDispatchMode


# A dense positive tile may also hold int64 nonzero results and int32 wire indices.
_TILE_ELEMENTS = 1 << 22
_NO_INDEX = object()


def _tiles(source: torch.Tensor) -> Iterator[torch.Tensor]:
    if source.numel() <= _TILE_ELEMENTS:
        yield source.reshape(-1)
        return
    axis = next(i for i, size in enumerate(source.shape) if size > 1)
    width = max(1, _TILE_ELEMENTS // math.prod(source.shape[axis + 1 :]))
    for part in source.split(width, axis):
        yield from _tiles(part)


def _download(indices: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Finish both compact D2H transfers before the CPU installs this tile."""
    host_indices = torch.empty_like(indices, device="cpu", pin_memory=True)
    host_values = torch.empty_like(values, device="cpu", pin_memory=True)
    host_indices.copy_(indices, non_blocking=True)
    host_values.copy_(values, non_blocking=True)
    torch.cuda.current_stream(values.device).record_event().synchronize()
    return host_indices, host_values


class _AdvancedIndex(TorchDispatchMode):
    """Let native indexing resolve slices, scalars and new axes without reading
    the weight."""

    def __init__(self) -> None:
        super().__init__()
        self.selection = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.index.Tensor:
            self.selection = args
            # The caller uses the resolved base view and indices for this advanced gather.
            return args[0].new_empty(0)
        return func(*args, **(kwargs or {}))


def _advanced_layout(view: torch.Tensor, indices: list) -> tuple[tuple, tuple, tuple]:
    # ATen moves separated advanced axes to the front. Adjacent axes replace
    # their original dimensions with the broadcast shape of their indices.
    selected = {}
    axis = 0
    for index in indices:
        if index is None:
            axis += 1
            continue
        if index.device.type != "cpu":
            raise IndexError("indices of a CPU resident weight must be on CPU")
        if index.dtype in (torch.bool, torch.uint8):
            if index.shape != view.shape[axis : axis + index.ndim]:
                raise IndexError("mask shape does not match indexed weight")
            for coordinate in index.nonzero(as_tuple=True):
                selected[axis] = coordinate
                axis += 1
        else:
            if index.dtype not in (torch.int64, torch.int32):
                raise IndexError("weight indices must be integer or boolean")
            size = view.size(axis)
            if index.numel() and (index.min() < -size or index.max() >= size):
                raise IndexError("weight index out of range")
            original_shape = index.shape
            index = index[tuple(slice(0, 1) if stride == 0 else slice(None) for stride in index.stride())].long()
            selected[axis] = torch.where(index < 0, index + size, index).expand(original_shape)
            axis += 1
    first, last = min(selected), max(selected)
    insert = first if last - first + 1 == len(selected) else 0
    common = torch.broadcast_shapes(*(index.shape for index in selected.values()))
    maps = []
    independent = set()
    for axis, index in selected.items():
        index = index.expand(common)
        compact = index[tuple(slice(0, 1) if stride == 0 else slice(None) for stride in index.stride())]
        axes = {dim for dim, size in enumerate(compact.shape) if size > 1}
        # Cartesian selectors can prove uniqueness one axis at a time, without
        # materializing their outer product. For long vectors prove monotonicity in tiles.
        if axes - independent:
            if compact.numel() <= _TILE_ELEMENTS:
                unique = compact.unique().numel() == compact.numel()
            elif len(axes) == 1:
                vector = compact.squeeze().reshape(-1)
                increasing = decreasing = True
                for lo in range(0, vector.numel() - 1, _TILE_ELEMENTS):
                    left = vector[lo : lo + _TILE_ELEMENTS]
                    right = vector[lo + 1 : lo + 1 + left.numel()]
                    left = left[: right.numel()]
                    increasing &= bool((right > left).all())
                    decreasing &= bool((right < left).all())
                unique = increasing or decreasing
            else:
                unique = False
            if unique:
                independent.update(axes)
        maps.append((index, view.stride(axis)))
    if math.prod(common) and any(size > 1 and dim not in independent for dim, size in enumerate(common)):
        if math.prod(common) > _TILE_ELEMENTS:
            raise ValueError("cannot verify unique advanced destinations within the sparse tile budget")
        offsets = sum(index * stride for index, stride in maps)
        if offsets.unique().numel() != offsets.numel():
            raise ValueError("sparse masked assignment requires unique advanced destinations")
    shape = [size for axis, size in enumerate(view.shape) if axis not in selected]
    strides = [stride for axis, stride in enumerate(view.stride()) if axis not in selected]
    shape[insert:insert] = common
    strides[insert:insert] = (0,) * len(common)
    return tuple(shape), tuple(strides), (slice(insert, insert + len(common)), maps)


def _overlaps(shape: tuple, strides: tuple) -> bool:
    # Ordinary transposes and slices are injective when each successive stride
    # spans all lower-stride coordinates. Interleaved views can also be injective.
    dims = sorted((stride, size - 1) for size, stride in zip(shape, strides, strict=True) if size > 1)
    if 0 in shape or not dims:
        return False
    if dims[0][0] == 0:
        return True
    span = 0
    regular = True
    for stride, limit in dims:
        regular &= stride > span
        span += stride * limit
    if regular:
        return False

    # Native copy_ accepts layouts reported TOO_HARD by PyTorch. Check small
    # irregular views exactly, and reject the evident collisions in larger
    # ones without unbounded integer search or a weight-sized offset array.
    if math.prod(shape) > span + 1:
        return True
    for i, (stride, limit) in enumerate(dims):
        for other, count in dims[:i]:
            divisor = math.gcd(stride, other)
            if other // divisor <= limit and stride // divisor <= count:
                return True
    if math.prod(shape) > _TILE_ELEMENTS:
        return False
    offsets = torch.zeros(1, dtype=torch.int64)
    for stride, limit in dims:
        offsets = (offsets[:, None] + torch.arange(limit + 1) * stride).reshape(-1)
    return offsets.unique().numel() != offsets.numel()


def _broadcast_updates(
    logical: torch.Tensor, words: torch.Tensor, compact_shape: tuple, shape: tuple
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    # One uploaded source word can fill several CPU destinations. Bound the
    # Cartesian expansion on CPU, including a scalar broadcast over a giant table.
    axes = [i for i in range(len(shape)) if compact_shape[i] != shape[i]]
    if not axes:
        yield logical, words
        return
    repeats = tuple(shape[i] for i in axes)
    count = math.prod(repeats)
    strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    base = torch.zeros_like(logical)
    for coord, stride in zip(torch.unravel_index(logical, compact_shape), strides, strict=True):
        base.add_(coord, alpha=stride)
    for start in range(0, count * logical.numel(), _TILE_ELEMENTS):
        order = torch.arange(start, min(start + _TILE_ELEMENTS, count * logical.numel()))
        item = order // count
        result = base[item]
        for axis, coord in zip(axes, torch.unravel_index(order % count, repeats), strict=True):
            result.add_(coord, alpha=strides[axis])
        yield result, words.index_select(0, item)


def copy_present_to_host(destination: torch.Tensor, source: torch.Tensor, *, index=_NO_INDEX) -> None:
    """Scatter only present GPU words into the selected CPU storage."""
    advanced = None
    if index is not _NO_INDEX:
        capture = _AdvancedIndex()
        with capture:
            view = destination[index]
        if capture.selection is None:
            destination = view
        else:
            destination, advanced = capture.selection

    if _overlaps(destination.shape, destination.stride()):
        raise RuntimeError("sparse masked assignment requires a non-overlapping resident weight view")
    shape, strides = destination.shape, destination.stride()
    offsets = None
    if advanced is not None:
        shape, strides, offsets = _advanced_layout(destination, advanced)
    if index is not _NO_INDEX:
        # Python assignment strips surplus leading unit dimensions before broadcasting.
        while source.ndim > len(shape) and source.size(0) == 1:
            source = source.squeeze(0)
    source = source.expand(shape)
    if not source.numel():
        return

    # Collapse broadcast axes on the GPU so each distinct logical source word
    # is sent once. The CPU duplicates only present words into their selected cells.
    source = source[tuple(slice(0, 1) if stride == 0 else slice(None) for stride in source.stride())]
    compact_shape = source.shape
    storage = destination.as_strided((destination.untyped_storage().nbytes() // destination.element_size(),), (1,), 0)
    if storage.element_size() == 1:
        storage = storage.view(torch.uint8)
    contiguous = offsets is None and destination.is_contiguous()
    start = 0
    for flat in _tiles(source):
        present = (~flat.isnan()).nonzero().flatten()
        if present.numel():
            # Keep source words intact until the CPU applies native destination dtype conversion.
            # Byte views also support FP8 variants lacking native indexing kernels.
            raw = flat.view(torch.uint8) if flat.element_size() == 1 else flat
            words = raw.index_select(0, present).view(flat.dtype)
            local, words = _download(present.int(), words)
            logical = local.long().add_(start)
            values = words.to(destination.dtype)
            if values.element_size() == 1:
                values = values.view(torch.uint8)
            for logical, updates in _broadcast_updates(logical, values, compact_shape, shape):
                if contiguous:
                    physical = logical.add_(destination.storage_offset())
                else:
                    coords = torch.unravel_index(logical, shape) if shape else ()
                    physical = torch.full_like(logical, destination.storage_offset())
                    for coord, stride in zip(coords, strides, strict=True):
                        if stride:
                            physical.add_(coord, alpha=stride)
                    if offsets is not None:
                        advanced_axes, maps = offsets
                        for selector, stride in maps:
                            physical.add_(selector[coords[advanced_axes]], alpha=stride)
                storage.index_copy_(0, physical, updates)
        start += flat.numel()
