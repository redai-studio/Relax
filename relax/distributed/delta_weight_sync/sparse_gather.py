# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from verl, Copyright 2025 Bytedance Ltd. and/or its affiliates, Apache-2.0.

"""Bitwise shard differencing and bounded-round sparse gather to rank 0."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import groupby

import torch
import torch.distributed as dist


_DTYPE_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def changed_words(local_new: torch.Tensor, local_snap: torch.Tensor) -> torch.Tensor:
    """Bitwise raw-word inequality (captures +0.0 vs -0.0 and NaN changes)."""
    int_dtype = _DTYPE_INT.get(local_new.element_size())
    if int_dtype is None:
        raise ValueError(f"Unsupported element size: {local_new.element_size()}")
    return local_new.view(int_dtype) != local_snap.view(int_dtype)


def shard_delta_indices(
    local_new: torch.Tensor,
    local_snap: torch.Tensor,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (global_int64_indices, changed_values) for differing raw
    words."""
    mask = changed_words(local_new, local_snap)
    local_idx = mask.nonzero(as_tuple=False).view(-1)
    values = local_new[local_idx]
    global_idx = local_idx.to(torch.int64) + offset
    return global_idx, values


@contextmanager
def agree_on_sparse_work(group, flag: torch.Tensor, phase: str = "projection before sparse gather") -> Iterator[None]:
    """Share local preparation/consumer errors across the group before entering
    the next collective."""
    error: Exception | None = None
    try:
        yield
    except Exception as exc:
        error = exc
    world = dist.get_world_size(group)
    if world == 1:
        if error is not None:
            raise error
        return
    flag.fill_(int(error is not None))
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    if flag.item():
        errors: list[str | None] = [None] * world
        message = f"{type(error).__name__}: {error}" if error is not None else None
        dist.all_gather_object(errors, message, group=group)
        raise RuntimeError(f"Source {phase} failed: {errors}") from error


def _gather_rounds(
    counts: list[list[int]], capacity: int
) -> Iterator[tuple[list[tuple[int, int, int, int]], list[int]]]:
    used = [0] * len(counts)
    pieces: list[tuple[int, int, int, int]] = []
    for slot, sizes in enumerate(zip(*counts, strict=True)):
        for rank, size in enumerate(sizes):
            while size:
                if used[rank] == capacity:
                    yield pieces, used
                    pieces, used = [], [0] * len(counts)
                amount = min(size, capacity - used[rank])
                pieces.append((slot, rank, used[rank], amount))
                used[rank] += amount
                size -= amount
    if pieces:
        yield pieces, used


def gather_slot_entries_to_rank0(
    idx_concat: torch.Tensor,
    val_concat: torch.Tensor,
    counts: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    max_round_bytes: int | None = None,
    *,
    consume: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    control: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """Gather final HF coordinates and typed values to rank 0 in bounded-memory
    rounds."""
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    dst = dist.get_global_rank(group, 0) if group is not None else 0
    if control is None:
        control = torch.zeros(1, dtype=torch.int32, device=idx_concat.device)
    with agree_on_sparse_work(group, control, "sparse count preparation"):
        counts = counts.to(idx_concat.device)
        counts_all = [torch.empty_like(counts) for _ in range(world)]
    dist.all_gather(counts_all, counts, group=group)
    with agree_on_sparse_work(group, control, "sparse count materialization"):
        counts_cpu = torch.stack(counts_all).cpu().tolist()
        result: list[list[tuple[torch.Tensor, torch.Tensor]]] | None = (
            [[] for _ in range(counts.numel())] if rank == 0 and consume is None else None
        )

    width = idx_concat.element_size() + val_concat.element_size()
    longest = max(map(sum, counts_cpu))
    capacity = longest if max_round_bytes is None else max_round_bytes // (world * width)
    if longest and capacity < 1:
        raise ValueError("Sparse gather budget cannot hold one index and value per process-group rank")

    local_start = 0
    for pieces, sizes in _gather_rounds(counts_cpu, capacity):
        padded = max(sizes)
        size = sizes[rank]
        prepared = []
        with agree_on_sparse_work(group, control, "sparse payload preparation"):
            for data in (idx_concat, val_concat):
                local = data.narrow(0, local_start, size)
                if size < padded:
                    local = torch.nn.functional.pad(local, (0, padded - size))
                outputs = [torch.empty_like(local) for _ in range(world)] if rank == 0 else None
                prepared.append((local, outputs))
        for local, outputs in prepared:
            dist.gather(local, outputs, dst=dst, group=group)
        with agree_on_sparse_work(group, control, "sparse payload consumption"):
            if rank == 0:
                packed = [
                    torch.cat([outputs[r].narrow(0, start, n) for _, r, start, n in pieces]) for _, outputs in prepared
                ]
                offset = 0
                for slot, parts in groupby(pieces, key=lambda p: p[0]):
                    amount = sum(p[3] for p in parts)
                    idx, values = (tensor.narrow(0, offset, amount) for tensor in packed)
                    if consume is not None:
                        consume(slot, idx, values)
                    else:
                        result[slot].append((idx, values))
                    offset += amount
        del prepared, local, outputs
        local_start += size

    merged = None
    with agree_on_sparse_work(group, control, "sparse result merge"):
        if result is not None:
            merged = []
            for parts in result:
                if not parts:
                    merged.append((idx_concat[:0], val_concat[:0]))
                elif len(parts) == 1:
                    merged.append(parts[0])
                else:
                    merged.append(tuple(torch.cat(group) for group in zip(*parts, strict=True)))
    return merged


class GatherQueue:
    """Batch sparse projections across a directory window before running
    collectives."""

    def __init__(self, max_round_bytes: int, is_root: bool, consume: Callable) -> None:
        self.max_round_bytes = max_round_bytes
        self.is_root = is_root
        self._consume = consume
        self._queues: dict[tuple, list] = {}
        self._prepared: dict[tuple, tuple] = {}

    def put(self, pg, slots: list, dtype_str: str, counts: torch.Tensor, idx: torch.Tensor, val: torch.Tensor) -> None:
        if len(slots) != counts.numel() or idx.numel() != val.numel():
            raise ValueError("Invalid sparse projection lengths")
        if (
            pg is not None
            and idx.numel()
            and self.max_round_bytes < pg.size() * (idx.element_size() + val.element_size())
        ):
            raise ValueError("Sparse gather budget cannot hold one index and value per process-group rank")
        self._queues.setdefault((pg, dtype_str), []).append((slots, counts, idx, val))

    def prepare(self) -> None:
        self._prepared = {}
        for (pg, dtype_str), batch in self._queues.items():
            if pg is None:
                continue
            slots = [slot for row, *_ in batch for slot in row]
            counts = torch.cat([row[1] for row in batch])
            idx = torch.cat([row[2] for row in batch])
            val = torch.cat([row[3] for row in batch])
            batch.clear()
            control = torch.zeros(1, dtype=torch.int32, device=idx.device)
            self._prepared[pg, dtype_str] = (slots, counts, idx, val, control)

    def flush_all(self) -> None:
        error: Exception | None = None
        for (pg, dtype_str), batch in self._queues.items():
            try:
                if pg is None:
                    if self.is_root:
                        for slots, counts, idx, val in batch:
                            off = 0
                            for (name, shape), count in zip(slots, counts.tolist(), strict=True):
                                self._consume(name, dtype_str, shape, idx[off : off + count], val[off : off + count])
                                off += count
                    batch.clear()
                    continue
                slots, counts, idx, val, control = self._prepared.pop((pg, dtype_str))

                def deliver(slot: int, indices: torch.Tensor, values: torch.Tensor) -> None:
                    name, shape = slots[slot]
                    self._consume(name, dtype_str, shape, indices, values)

                gather_slot_entries_to_rank0(
                    idx,
                    val,
                    counts,
                    group=pg,
                    max_round_bytes=self.max_round_bytes,
                    consume=deliver,
                    control=control,
                )
            except Exception as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error
