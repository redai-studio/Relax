# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Wire frame encoding, coalescing, checksums, and receiver workspace
bounds."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby

import torch


WIRE_ALIGNMENT = 8
NAN_CHUNK_BYTES = 512 << 20

_DTYPES: dict[str, torch.dtype] = {
    name: getattr(torch, name)
    for name in (
        "bool",
        "uint8",
        "int8",
        "int16",
        "float16",
        "bfloat16",
        "int32",
        "float32",
        "int64",
        "float64",
    )
}
for _name in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
    if hasattr(torch, _name):
        _DTYPES[_name] = getattr(torch, _name)

_SPARSE_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})


@dataclass(frozen=True)
class DeltaWeight:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    positions: torch.Tensor | None
    values: torch.Tensor
    verify: bool = False
    atomic: bool = False
    slice_start: int | None = None

    @property
    def full(self) -> bool:
        return self.positions is None


def schema_digest(schema: dict[str, tuple]) -> str:
    return hashlib.sha256(json.dumps(sorted(schema.items()), separators=(",", ":")).encode()).hexdigest()


def checksum(positions: torch.Tensor, values: torch.Tensor) -> int:
    """Fast GPU/CPU wire-corruption check using ``torch.hash_tensor``."""
    p = int(torch.hash_tensor(positions).item()) if positions.numel() else 0
    if values.element_size() == 1 and values.is_floating_point():
        values = values.view(torch.uint8)
    v = int(torch.hash_tensor(values).item()) if values.numel() else 0
    return p ^ (v << 1)


def _aligned(size: int) -> int:
    return (size + WIRE_ALIGNMENT - 1) // WIRE_ALIGNMENT * WIRE_ALIGNMENT


def _flush_bounds(size: int, pos_bytes: int, val_bytes: int, limit: int) -> tuple[int, int, int]:
    begin = _aligned(size)
    value_offset = _aligned(begin + pos_bytes)
    end = value_offset + val_bytes
    if end > limit:
        raise ValueError(f"Wire frame ({end} B) exceeds admitted staging budget ({limit} B)")
    return begin, value_offset, end


def encode(
    weights: Iterable[DeltaWeight],
    *,
    max_bytes: int,
    atomic: bool = False,
    dense_max_bytes: int | None = None,
) -> tuple[dict, torch.Tensor]:
    """Encode dense or int32-sparse ``DeltaWeight`` items into one contiguous
    uint8 wire slab plus its JSON-serializable directory."""
    items = list(weights)
    if not items:
        raise ValueError("A wire frame requires at least one tensor")
    if atomic:
        if any(not w.full or w.slice_start is not None or w.dtype != items[0].dtype for w in items) or len(
            {w.name for w in items}
        ) != len(items):
            raise ValueError("An atomic loader group requires unique, same-dtype dense weights")
    all_dense = all(w.full for w in items)
    frame_limit = max(max_bytes, dense_max_bytes) if all_dense and dense_max_bytes is not None else max_bytes

    slots: list[dict] = []
    flushes: list[dict] = []
    parts: list[torch.Tensor] = []
    size = 0

    for (dtype, dense), group in groupby(items, key=lambda w: (w.dtype, w.full)):
        start = len(slots)
        entries: list[dict] = []
        indices: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        count = pos_bytes = 0
        dtype_str = str(dtype).removeprefix("torch.")
        for w in group:
            if w.values.dtype != dtype or w.values.ndim != 1:
                raise ValueError(f"Invalid delta values for {w.name}")
            nnz = w.values.numel()
            if not dense:
                pos = w.positions
                if (
                    math.prod(w.shape) >= 1 << 31
                    or dtype not in _SPARSE_DTYPES
                    or pos is None
                    or pos.dtype != torch.int32
                    or pos.ndim != 1
                    or pos.numel() != nnz
                    or pos.device != w.values.device
                ):
                    raise ValueError(f"Invalid int32 positions or sparse dtype for {w.name}")
                indices.append(pos)
            elif w.slice_start is not None:
                total = math.prod(w.shape)
                if type(w.slice_start) is not int or w.slice_start < 0 or nnz <= 0 or w.slice_start + nnz > total:
                    raise ValueError(f"Invalid dense slice bounds for {w.name}: start={w.slice_start} nnz={nnz}")
            elif nnz != math.prod(w.shape):
                raise ValueError(f"Incomplete dense weight for {w.name}")
            stop = pos_bytes if dense else pos_bytes + 4 * nnz
            entry = dict(
                name=w.name,
                dtype=dtype_str,
                shape=list(w.shape),
                pos_start=pos_bytes,
                pos_end=stop,
                val_start=count,
                val_end=count + nnz,
                full=dense,
                count=nnz,
            )
            if w.slice_start is not None:
                entry["slice_start"] = w.slice_start
                entry["slice_end"] = w.slice_start + nnz
            entries.append(entry)
            values.append(w.values)
            count += nnz
            pos_bytes = stop

        begin, value_offset, end = _flush_bounds(size, pos_bytes, count * dtype.itemsize, frame_limit)
        vals = torch.cat(values).contiguous()
        pos_blob = (
            torch.cat(indices).contiguous().view(torch.uint8) if indices else vals.new_empty(0, dtype=torch.uint8)
        )
        for pad_len, block in ((begin - size, pos_blob), (value_offset - begin - pos_bytes, vals.view(torch.uint8))):
            if pad_len:
                parts.append(pos_blob.new_zeros(pad_len))
            parts.append(block)
        slots.extend(entries)
        flushes.append(
            dict(
                start=start,
                stop=len(slots),
                offset=begin,
                value_offset=value_offset,
                end=end,
                encoding="dense" if dense else "indices",
                checksum=checksum(pos_blob, vals),
                atomic=atomic,
            )
        )
        size = end

    directory = dict(bytes=size, tensors=slots, flushes=flushes)
    if any(w.verify for w in items):
        directory["verify"] = True
    return directory, torch.cat(parts) if parts else items[0].values.new_empty(0, dtype=torch.uint8)


def receiver_workspace_bytes(
    entries: list[dict], *, chunk_bytes: int = NAN_CHUNK_BYTES, flushes: list[dict] | None = None
) -> int:
    """Unified upper bound for receiver NaN expansion and fusion scratch."""
    sizes = [math.prod(e["shape"]) * _DTYPES[e["dtype"]].itemsize for e in entries]
    atomic_bytes = max((sum(sizes[f["start"] : f["stop"]]) for f in flushes or () if f.get("atomic")), default=0)
    return (
        min(sum(sizes), chunk_bytes)
        + 4 * max(max(sizes, default=0), atomic_bytes)
        + 8 * max((e["count"] for e in entries if not e["full"]), default=0)
    )


def frame_flushes(directory: dict, raw: torch.Tensor) -> Iterator[tuple[dict, torch.Tensor, torch.Tensor]]:
    """Slice a received uint8 wire slab into per-flush ``(spec, positions,
    values)`` views."""
    slots = directory["tensors"]
    for flush in directory["flushes"]:
        entries = slots[flush["start"] : flush["stop"]]
        dtype = _DTYPES[entries[0]["dtype"]]
        pos_bytes = entries[-1]["pos_end"]
        positions = raw[flush["offset"] : flush["offset"] + pos_bytes]
        values = raw[flush["value_offset"] : flush["end"]].view(dtype)
        spec = dict(
            encoding=flush["encoding"],
            checksum=flush["checksum"],
            atomic=bool(flush.get("atomic", False)),
            params=entries,
        )
        yield spec, positions, values


class WireBucket:
    """Coalesce complete, independently checksummed frames within staging and
    workspace budgets."""

    def __init__(
        self,
        limit: int,
        *,
        coalesce: bool = True,
        workspace_budget_bytes: int | None = None,
        dense_limit: int | None = None,
    ) -> None:
        self.limit = limit
        self.dense_limit = max(limit, dense_limit) if dense_limit is not None else limit
        self.coalesce = coalesce
        self.workspace_budget_bytes = workspace_budget_bytes
        self.peak_coalesced_bytes = 0
        self.frames: list[tuple[int, dict, torch.Tensor]] = []
        self.size = 0
        self.entries = 0

    def offer(self, directory: dict, raw: torch.Tensor) -> tuple[dict, torch.Tensor] | None:
        has_sparse = any(not e["full"] for e in directory["tensors"])
        frame_limit = self.limit if has_sparse else self.dense_limit
        if raw.numel() > frame_limit:
            raise ValueError("Single frame exceeds wire bucket limit")
        if (
            has_sparse
            and self.workspace_budget_bytes is not None
            and receiver_workspace_bytes(directory["tensors"], flushes=directory["flushes"])
            > self.workspace_budget_bytes
        ):
            raise ValueError("Single frame exceeds receiver workspace budget")
        if not self.coalesce or (not has_sparse and raw.numel() > self.limit):
            if self.frames:
                emit = self.finish()
                self.frames.append((0, directory, raw))
                self.size = raw.numel()
                self.entries = len(directory["tensors"])
                return emit
            return directory, raw

        count = len(directory["tensors"])
        combined = _aligned(self.size) + raw.numel()
        workspace_exceeded = False
        if self.frames and self.workspace_budget_bytes is not None:
            entries, flushes = [], []
            for current in [d for _, d, _ in self.frames] + [directory]:
                flushes.extend(
                    dict(f, start=f["start"] + len(entries), stop=f["stop"] + len(entries)) for f in current["flushes"]
                )
                entries.extend(current["tensors"])
            workspace_exceeded = receiver_workspace_bytes(entries, flushes=flushes) > self.workspace_budget_bytes

        emit = None
        if self.frames and (
            combined > self.limit
            or self.entries + count > 4096
            or self.frames[0][1].get("verify", False) != directory.get("verify", False)
            or workspace_exceeded
        ):
            emit = self.finish()

        self.frames.append((_aligned(self.size), directory, raw))
        self.size = _aligned(self.size) + raw.numel()
        self.entries += count
        return emit

    def finish(self) -> tuple[dict, torch.Tensor] | None:
        if not self.frames:
            return None
        frames, size = self.frames, self.size
        self.frames, self.size, self.entries = [], 0, 0
        if len(frames) == 1:
            return frames[0][1], frames[0][2]
        slots: list[dict] = []
        flushes: list[dict] = []
        raw = frames[0][2].new_empty(size)
        self.peak_coalesced_bytes = max(self.peak_coalesced_bytes, size)
        end = 0
        for offset, directory, slab in frames:
            if offset > end:
                raw[end:offset].zero_()
            end = offset + slab.numel()
            raw[offset:end].copy_(slab)
            for f in directory["flushes"]:
                flushes.append(
                    dict(
                        f,
                        start=f["start"] + len(slots),
                        stop=f["stop"] + len(slots),
                        offset=f["offset"] + offset,
                        value_offset=f["value_offset"] + offset,
                        end=f["end"] + offset,
                    )
                )
            slots.extend(directory["tensors"])
        merged = dict(bytes=size, tensors=slots, flushes=flushes)
        if frames[0][1].get("verify"):
            merged["verify"] = True
        return merged, raw
