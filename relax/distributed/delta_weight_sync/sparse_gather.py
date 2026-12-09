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
"""Bitwise shard differences and batched sparse gathering from verl
delta_sharded."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby

import torch
import torch.distributed as dist


_DTYPE_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def changed_words(local_new: torch.Tensor, local_snap: torch.Tensor) -> torch.Tensor:
    int_dtype = _DTYPE_INT.get(local_new.element_size())
    if int_dtype is None:
        raise ValueError(f"unsupported element size {local_new.element_size()}")
    return local_new.view(int_dtype) != local_snap.view(int_dtype)


def shard_delta_indices(
    local_new: torch.Tensor,
    local_snap: torch.Tensor,
    offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Byte-diff a local shard against its snapshot; return (global_positions,
    values).

    Positions are int64 indices into the *full flattened parameter* (offset +
    local index). Dtype-agnostic, bytewise (view-as-int), no arithmetic --
    matches ``bytewise_diff_mask``.
    """
    mask = changed_words(local_new, local_snap)
    local_idx = mask.nonzero(as_tuple=False).view(-1)
    values = local_new[local_idx]
    global_idx = local_idx.to(torch.int64) + offset
    return global_idx, values


@dataclass
class SparseGatherTraffic:
    count_exchanges: int = 0
    local_count_input_bytes: int = 0
    local_count_received_bytes: int = 0
    payload_rounds: int = 0
    local_gather_index_bytes: int = 0
    local_gather_value_bytes: int = 0
    local_padding_index_bytes: int = 0
    local_padding_value_bytes: int = 0
    peak_root_padded_bytes: int = 0


def _gather_rounds(counts: list[list[int]], capacity: int) -> Iterator[tuple[list, list]]:
    """Pack slot-major, rank-major pieces up to the per-rank capacity,
    including within a single slot."""
    used = [0] * len(counts)
    pieces = []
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


@contextmanager
def agree_on_sparse_work(group, flag: torch.Tensor, phase: str = "projection before sparse gather") -> Iterator[None]:
    """Keep local allocation/consumer failures out of subsequent
    collectives."""
    error = None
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
        errors = [None] * world
        message = f"{type(error).__name__}: {error}" if error is not None else None
        dist.all_gather_object(errors, message, group=group)
        raise RuntimeError(f"Source {phase} failed: {errors}") from error


def gather_slot_entries_to_rank0(
    idx_concat: torch.Tensor,
    val_concat: torch.Tensor,
    counts: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    max_round_bytes: int | None = None,
    *,
    consume: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    traffic: SparseGatherTraffic | None = None,
    control: torch.Tensor | None = None,
) -> list | None:
    """Gather final HF coordinates and typed values in deterministic bounded
    rounds.

    Exchange slot counts once. The total padded receive slabs for both data
    gathers fit the root's round budget. A slot may span rounds. The optional
    consumer receives those pieces in their original slot and rank order,
    without allocating a full oversized slot on the publisher.
    """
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
        result = [[] for _ in range(counts.numel())] if rank == 0 and consume is None else None
    if traffic is not None:
        traffic.count_exchanges += 1
        traffic.local_count_input_bytes += counts.nbytes
        traffic.local_count_received_bytes += counts.nbytes * (world - 1)

    width = idx_concat.element_size() + val_concat.element_size()
    longest = max(map(sum, counts_cpu))
    capacity = longest if max_round_bytes is None else max_round_bytes // (world * width)
    if longest and capacity < 1:
        raise ValueError("Sparse gather budget cannot hold one index and value per process-group rank")

    local_start = 0
    for pieces, sizes in _gather_rounds(counts_cpu, capacity):
        padded = max(sizes)
        size = sizes[rank]
        if traffic is not None:
            traffic.payload_rounds += 1
            traffic.local_gather_index_bytes += size * idx_concat.element_size()
            traffic.local_gather_value_bytes += size * val_concat.element_size()
            traffic.local_padding_index_bytes += (padded - size) * idx_concat.element_size()
            traffic.local_padding_value_bytes += (padded - size) * val_concat.element_size()
            traffic.peak_root_padded_bytes = max(traffic.peak_root_padded_bytes, padded * width * world)

        # Prepare BOTH payloads before either collective. Otherwise allocation
        # of values can fail after peers already entered the second gather.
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
                # Compact views before handing them to consumers so padded
                # receive buffers do not outlive this round.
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


class _GatherQueue:
    """Hold one source batch's projections until every rank votes to start its
    data collectives."""

    def __init__(self, max_round_bytes: int, is_r0: bool, consume, traffic):
        self.max_round_bytes = max_round_bytes
        self.is_r0 = is_r0
        self._consume = consume
        self._traffic = traffic
        self._queues: dict[tuple, list] = {}

    def put(self, pg, slots: list, dtype_str: str, counts: torch.Tensor, idx: torch.Tensor, val: torch.Tensor):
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
        # Runs under the source-wide preparation vote, including concatenation
        # allocations on ranks outside the publishing TP/EP subgroup.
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
            self._prepared[pg, dtype_str] = slots, counts, idx, val, control

    def flush_all(self) -> None:
        error = None
        for (pg, dtype_str), batch in self._queues.items():
            try:
                if pg is None:
                    if self.is_r0:
                        for slots, counts, idx, val in batch:
                            off = 0
                            for (name, shape), count in zip(slots, counts.tolist(), strict=True):
                                self._consume(name, dtype_str, shape, idx[off : off + count], val[off : off + count])
                                off += count
                    batch.clear()
                    continue
                slots, counts, idx, val, control = self._prepared.pop((pg, dtype_str))

                def deliver(slot, indices, values):
                    name, shape = slots[slot]
                    self._consume(name, dtype_str, shape, indices, values)

                gather_slot_entries_to_rank0(
                    idx,
                    val,
                    counts,
                    group=pg,
                    max_round_bytes=self.max_round_bytes,
                    consume=deliver,
                    traffic=self._traffic[pg],
                    control=control,
                )
            except Exception as exc:
                # Other TP/EP subgroups may already be waiting for this rank.
                # Drain their matched collectives before the source-wide vote.
                if error is None:
                    error = exc
        if error is not None:
            raise error
