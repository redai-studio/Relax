# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Carry verl's positions, typed values and per-flush manifest in one CUDA IPC
allocation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby

import torch


@dataclass(frozen=True)
class DeltaWeight:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    positions: torch.Tensor | None
    values: torch.Tensor
    verify: bool = False
    atomic: bool = False

    @property
    def full(self) -> bool:
        return self.positions is None


@dataclass
class DeltaParam:
    """Per-parameter manifest entry for a single chunk / bucket.

    Offsets are byte offsets into the surrounding ``__positions__`` blob and
    element offsets into the surrounding ``__values__`` tensor.
    """

    name: str
    dtype: str
    shape: list[int]
    pos_start: int
    pos_end: int
    pos_width: int  # 4 for absolute int32; 0 for a word32 bitmap
    val_start: int
    val_end: int


def hash_with_flags(tensor: torch.Tensor, flags: torch.Tensor) -> tuple[int, list[int]]:
    """Read one hash and its device-side admission predicates in one fence."""
    if flags.device != tensor.device:
        raise ValueError("Hash predicates must share their payload device")
    digest = torch.hash_tensor(tensor).reshape(1).view(torch.int64)
    packed = torch.cat((digest, flags.to(dtype=torch.int64).reshape(-1)))
    result = packed.cpu().tolist()
    return int(result[0]) & ((1 << 64) - 1), result[1:]


def checksum(
    positions: torch.Tensor,
    values: torch.Tensor,
    *,
    value_hash: int | None = None,
    checks: torch.Tensor | None = None,
) -> int:
    """Wire-corruption check; sender computes pre-flush, receiver post-recv.

    Uses ``torch.hash_tensor`` (XOR-reduce over uint64 bitcast); one reduction
    plus one ``.item()`` sync per argument.
    """
    if checks is None:
        p = int(torch.hash_tensor(positions).item()) if positions.numel() else 0
    else:
        p, valid = hash_with_flags(positions, checks)
        if not all(valid):
            raise ValueError("Invalid bitmap position count or tail bits")
    # PyTorch exposes the float8 storage but has no xor reduction for it.
    # Hash the encoded byte, including E8M0, without a numerical conversion.
    if values.element_size() == 1 and values.is_floating_point():
        values = values.view(torch.uint8)
    if value_hash is None:
        value_hash = int(torch.hash_tensor(values).item()) if values.numel() else 0
    v = value_hash
    return p ^ (v << 1)


_DTYPES = {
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
# Low-precision checkpoint words are opaque dense payloads. NaN masking
# applies only to numeric formats for which the receiver supports scatter.
_SPARSE_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
for _name in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
    if hasattr(torch, _name):
        _DTYPES[_name] = getattr(torch, _name)
WIRE_ALIGNMENT = 8
NAN_CHUNK_BYTES = 512 << 20
_FIELDS = {"name", "shape", "dtype", "pos_start", "pos_end", "pos_width", "val_start", "val_end", "full", "count"}


def schema_digest(schema: dict[str, tuple]) -> str:
    return hashlib.sha256(json.dumps(list(schema.items()), separators=(",", ":")).encode()).hexdigest()


def _aligned(size: int) -> int:
    return (size + WIRE_ALIGNMENT - 1) // WIRE_ALIGNMENT * WIRE_ALIGNMENT


def _flush_bounds(size: int, pos_bytes: int, val_bytes: int, limit: int) -> tuple[int, int, int]:
    begin = _aligned(size)
    value_offset = _aligned(begin + pos_bytes)
    end = value_offset + val_bytes
    if end > limit:
        raise ValueError("Complete loader group exceeds the admitted wire frame budget")
    return begin, value_offset, end


def _weight_flushes(
    weights: Iterable, limit: int, *, compact_positions: bool = False, scratch_budget_bytes: int = 0
) -> Iterator[tuple]:
    size = 0
    for (dtype, dense), group in groupby(weights, key=lambda row: (row[2], row[3] is None)):
        entries, indices, values = [], [], []
        count = pos_bytes = 0
        for name, shape, _, positions, tensor in group:
            if tensor.dtype != dtype or tensor.ndim != 1:
                raise ValueError("Invalid verl values")
            nnz = tensor.numel()
            if not dense:
                if (
                    math.prod(shape) >= 1 << 31
                    or dtype not in _SPARSE_DTYPES
                    or positions.dtype != torch.int32
                    or positions.ndim != 1
                    or positions.numel() != nnz
                    or positions.device != tensor.device
                ):
                    raise ValueError("Invalid verl int32 positions or sparse storage dtype")
                indices.append(positions)
            elif nnz != math.prod(shape):
                raise ValueError("Incomplete native FULL weight")
            stop = pos_bytes if dense else pos_bytes + 4 * nnz
            param = DeltaParam(
                name, str(dtype).removeprefix("torch."), list(shape), pos_bytes, stop, 4, count, count + nnz
            )
            entries.append(dict(vars(param), full=dense, count=nnz))
            values.append(tensor)
            count += nnz
            pos_bytes = stop
        # Admit the complete group before allocating either concatenation.
        _, _, size = _flush_bounds(size, pos_bytes, count * values[0].element_size(), limit)
        vals = torch.cat(values)
        pos = torch.cat(indices).contiguous().view(torch.uint8) if indices else vals.new_empty(0, dtype=torch.uint8)
        if compact_positions and not dense:
            from . import bitmap_codec

            if (
                any(bitmap_codec.candidate(e) for e in entries)
                and bitmap_codec.source_workspace_bytes(entries) <= scratch_budget_bytes
            ):
                eligible, flags = bitmap_codec.prepare(entries, pos, vals)
                value_hash, accepted = hash_with_flags(vals, flags)
                pos = bitmap_codec.compact(entries, pos, eligible, accepted)
                yield entries, pos, vals, value_hash
                continue
        yield entries, pos, vals


def encode(
    weights: Iterable,
    *,
    max_bytes: int,
    compact_positions: bool = False,
    scratch_budget_bytes: int = 0,
    atomic: bool = False,
) -> tuple[dict, torch.Tensor]:
    if atomic:
        weights = list(weights)
        if (
            not weights
            or any(row[3] is not None or row[2] != weights[0][2] for row in weights)
            or len({row[0] for row in weights}) != len(weights)
        ):
            raise ValueError("An atomic loader group requires unique, same-dtype dense weights")
    directory, raw = encode_flushes(
        _weight_flushes(
            weights, max_bytes, compact_positions=compact_positions, scratch_budget_bytes=scratch_budget_bytes
        ),
        max_bytes=max_bytes,
    )
    if atomic:
        directory["flushes"][0]["atomic"] = True
    return directory, raw


def encode_flushes(
    groups: Iterable[tuple[list[dict], torch.Tensor, torch.Tensor]], *, max_bytes: int
) -> tuple[dict, torch.Tensor]:
    """Encode typed verl flushes.

    Each pair of packed buffers can describe many slots and must stay immutable
    until the wire frame is assembled.
    """
    slots, flushes, parts = [], [], []
    size = 0
    for entries, pos, vals, *cached in groups:
        start = len(slots)
        if (
            not entries
            or pos.dtype != torch.uint8
            or pos.ndim != 1
            or vals.ndim != 1
            or vals.dtype != _DTYPES.get(entries[0]["dtype"])
            or pos.device != vals.device
            or not pos.is_contiguous()
            or not vals.is_contiguous()
        ):
            raise ValueError("Invalid packed verl positions or values")
        if len(cached) > 1 or (cached and type(cached[0]) is not int):
            raise ValueError("Invalid prepared value checksum")
        pos_bytes = entries[-1]["pos_end"]
        if pos.numel() != pos_bytes or vals.numel() != entries[-1]["val_end"]:
            raise ValueError("Packed verl data differs from its slot offsets")
        begin, value_offset, end = _flush_bounds(size, pos_bytes, vals.nbytes, max_bytes)
        for length, block in ((begin - size, pos), (value_offset - begin - pos_bytes, vals.view(torch.uint8))):
            if length:
                parts.append(pos.new_zeros(length))
            parts.append(block)
        slots.extend(entries)
        flushes.append(
            dict(
                start=start,
                stop=len(slots),
                offset=begin,
                value_offset=value_offset,
                end=end,
                encoding="dense"
                if entries[0]["full"]
                else "sparse"
                if any(e["pos_width"] == 0 for e in entries)
                else "indices",
                checksum=checksum(pos, vals, value_hash=cached[0]) if cached else checksum(pos, vals),
            )
        )
        size = end
    if not flushes:
        raise ValueError("A wire frame requires at least one tensor")
    directory = dict(
        format=3 if any(f["encoding"] == "sparse" for f in flushes) else 2, bytes=size, tensors=slots, flushes=flushes
    )
    validate_directory(directory, max_bytes=max_bytes)
    return directory, torch.cat(parts)


def arena_decode_bytes(entries: list[dict]) -> int:
    """Use an idle part of the existing proxy arena for oversized sparse
    slots."""
    largest = max(
        (
            math.prod(entry["shape"]) * getattr(torch, entry["dtype"]).itemsize
            for entry in entries
            if not entry["full"]
        ),
        default=0,
    )
    return largest if largest > NAN_CHUNK_BYTES else 0


def receiver_workspace_bytes(
    entries: list[dict], *, chunk_bytes: int = NAN_CHUNK_BYTES, flushes: list[dict] | None = None
) -> int:
    """Use one bound at source coalescing and actual scheduler admission."""
    sizes = [math.prod(e["shape"]) * getattr(torch, e["dtype"]).itemsize for e in entries]
    atomic_bytes = max((sum(sizes[f["start"] : f["stop"]]) for f in flushes or () if f.get("atomic")), default=0)
    bitmap_scratch = 0
    if any(e.get("pos_width", 4) == 0 for e in entries):
        from .bitmap_codec import decode_workspace_bytes

        bitmap_scratch = decode_workspace_bytes(entries)
    return (
        min(sum(sizes), chunk_bytes)
        # Native fusion can materialize the entire dependency group at once.
        + 4 * max(max(sizes, default=0), atomic_bytes)
        + 8 * max((e["count"] for e in entries if not e["full"]), default=0)
        + bitmap_scratch
    )


class WireBucket:
    """Batch complete, independently checksummed verl flushes within the proxy
    budget."""

    def __init__(
        self, limit: int, *, arena_bytes: int = 0, coalesce: bool = True, workspace_budget_bytes: int | None = None
    ) -> None:
        self.limit = limit
        self.arena_bytes = arena_bytes
        self.coalesce = coalesce
        self.workspace_budget_bytes = workspace_budget_bytes
        self.peak_coalesced_bytes = 0
        self.decode_bytes = 0
        self.frames = []
        self.size = self.entries = 0

    def offer(self, directory: dict, raw: torch.Tensor) -> tuple | None:
        if raw.numel() > self.limit:
            raise ValueError("Single frame exceeds the wire bucket limit")
        if (
            self.workspace_budget_bytes is not None
            and receiver_workspace_bytes(directory["tensors"], flushes=directory["flushes"])
            > self.workspace_budget_bytes
        ):
            raise ValueError("Single frame exceeds the receiver workspace budget")
        if not self.coalesce:
            # Each encoded input already contains complete native loader groups.
            # Publish its existing storage without retaining or copying another slab.
            return directory, raw
        count = len(directory["tensors"])
        # Keep room for the largest sparse input. An indivisible native group
        # that cannot borrow this much stays alone, leaving other frames eligible.
        decode = arena_decode_bytes(directory["tensors"]) if self.arena_bytes else 0
        combined = _aligned(self.size) + raw.numel()
        largest = max(self.decode_bytes, decode)
        workspace_exceeded = False
        if self.frames and self.workspace_budget_bytes is not None:
            entries, flushes = [], []
            for current in [old for _, old, _ in self.frames] + [directory]:
                flushes.extend(
                    dict(f, start=f["start"] + len(entries), stop=f["stop"] + len(entries)) for f in current["flushes"]
                )
                entries.extend(current["tensors"])
            workspace_exceeded = receiver_workspace_bytes(entries, flushes=flushes) > self.workspace_budget_bytes
        emit = None
        if self.frames and (
            combined > self.limit
            or (largest and _aligned(combined) + largest > self.arena_bytes)
            or self.entries + count > 4096
            or self.frames[0][1].get("verify") != directory.get("verify")
            or workspace_exceeded
        ):
            emit = self.finish()
        self.frames.append((_aligned(self.size), directory, raw))
        self.size = _aligned(self.size) + raw.numel()
        self.entries += count
        self.decode_bytes = max(self.decode_bytes, decode)
        return emit

    def finish(self) -> tuple | None:
        if not self.frames:
            return None
        frames, size = self.frames, self.size
        self.frames, self.size, self.entries, self.decode_bytes = [], 0, 0, 0
        if len(frames) == 1:
            return frames[0][1:]
        slots, groups = [], []
        raw = frames[0][2].new_empty(size)
        self.peak_coalesced_bytes = max(self.peak_coalesced_bytes, size)
        end = 0
        for offset, directory, slab in frames:
            raw[end:offset].zero_()
            end = offset + slab.numel()
            raw[offset:end].copy_(slab)
            for f in directory["flushes"]:
                groups.append(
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
        directory = dict(format=max(d["format"] for _, d, _ in frames), bytes=size, tensors=slots, flushes=groups)
        if frames[0][1].get("verify"):
            directory["verify"] = True
        return directory, raw


def validate_directory(meta: dict, *, max_bytes: int) -> None:
    if (
        not isinstance(meta, dict)
        or meta.keys() - {"verify"} != {"format", "bytes", "tensors", "flushes"}
        or meta["format"] not in (2, 3)
        or ("verify" in meta and meta["verify"] is not True)
    ):
        raise ValueError("Invalid verl wire directory")
    size, entries, groups = meta["bytes"], meta["tensors"], meta["flushes"]
    if (
        type(size) is not int
        or not 0 <= size <= max_bytes
        or not isinstance(entries, list)
        or not 0 < len(entries) <= 65536
        or not isinstance(groups, list)
        or not 0 < len(groups) <= len(entries)
    ):
        raise ValueError("Invalid verl frame bounds")
    cursor = offset = 0
    for group in groups:
        if set(group) - {"atomic"} != {"start", "stop", "offset", "value_offset", "end", "encoding", "checksum"} or (
            "atomic" in group and (group["atomic"] is not True or group["encoding"] != "dense")
        ):
            raise ValueError("Invalid verl flush metadata")
        stop = group["stop"]
        if (
            type(stop) is not int
            or not cursor < stop <= len(entries)
            or group["start"] != cursor
            or group["offset"] != _aligned(offset)
            or type(group["checksum"]) is not int
            or group["encoding"]
            not in (("dense", "indices") if meta["format"] == 2 else ("dense", "indices", "sparse"))
        ):
            raise ValueError("Invalid verl flush boundaries")
        dtype = entries[cursor]["dtype"]
        dense = group["encoding"] == "dense"
        if meta.get("verify") and not dense:
            raise ValueError("Invalid purpose for a verl flush")
        pos = val = 0
        for slot in entries[cursor:stop]:
            if (
                slot.keys() != _FIELDS
                or type(slot["name"]) is not str
                or not slot["name"]
                or len(slot["name"]) > 4096
                or dtype not in _DTYPES
                or slot["dtype"] != dtype
                or slot["full"] is not dense
                or not isinstance(slot["shape"], list)
                or len(slot["shape"]) > 16
                or any(type(x) is not int or x < 0 for x in slot["shape"])
            ):
                raise ValueError("Invalid verl named slot")
            count = slot["count"]
            volume = math.prod(slot["shape"])
            if (
                type(count) is not int
                or not 0 <= count <= volume
                or (dense and count != volume)
                or (not dense and (volume >= 1 << 31 or _DTYPES[dtype] not in _SPARSE_DTYPES))
                or slot["pos_width"] not in ((0, 4) if group["encoding"] == "sparse" else (4,))
                or slot["pos_start"] != pos
                or slot["val_start"] != val
            ):
                raise ValueError("Invalid verl slot coordinates")
            if not dense and slot["pos_width"] == 0:
                from .bitmap_codec import bitmap_bytes

                if not count or not volume:
                    raise ValueError("A bitmap slot requires nonempty positions")
                pos += bitmap_bytes(volume)
            else:
                pos += 0 if dense else 4 * count
            val += count
            if slot["pos_end"] != pos or slot["val_end"] != val:
                raise ValueError("Invalid verl payload offsets")
        base = _aligned(group["offset"] + pos)
        if group["encoding"] == "sparse" and not any(e["pos_width"] == 0 for e in entries[cursor:stop]):
            raise ValueError("A compact sparse flush requires a bitmap slot")
        offset = base + val * _DTYPES[dtype].itemsize
        if group["value_offset"] != base or group["end"] != offset or offset > size:
            raise ValueError("Invalid verl storage ranges")
        cursor = stop
    if cursor != len(entries) or offset != size:
        raise ValueError("Incomplete verl frame directory")


def frame_flushes(metadata: dict, raw: torch.Tensor) -> Iterator[tuple[dict, torch.Tensor, torch.Tensor]]:
    """Expose the two contiguous upstream blobs directly from the proxy-owned
    IPC slab."""
    for group in metadata["flushes"]:
        params = metadata["tensors"][group["start"] : group["stop"]]
        pos = raw[group["offset"] : group["offset"] + params[-1]["pos_end"]]
        vals = raw[group["value_offset"] : group["end"]].view(_DTYPES[params[0]["dtype"]])
        spec = dict(encoding=group["encoding"], checksum=group["checksum"], params=params)
        if group.get("atomic"):
            spec["atomic"] = True
        yield spec, pos, vals
