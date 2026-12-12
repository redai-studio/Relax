# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded 512 MiB pinned host snapshots and double-buffered H2D prefetch."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from time import perf_counter
from typing import Any, NamedTuple

import torch

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def raw_shard(tensor: torch.Tensor) -> torch.Tensor:
    """View bool as uint8 so copies preserve exact bit patterns."""
    tensor = tensor.detach()
    return tensor.view(torch.uint8) if tensor.dtype == torch.bool else tensor


def shard_layout(items: Iterable[tuple[str, torch.Tensor]]) -> tuple[list[tuple[str, torch.Tensor, int, int]], int]:
    """Compute element-aligned byte offsets for a sequence of shards."""
    entries: list[tuple[str, torch.Tensor, int, int]] = []
    size = 0
    for name, tensor in items:
        width = tensor.element_size()
        offset = (size + width - 1) // width * width
        length = tensor.numel() * width
        entries.append((name, tensor, offset, length))
        size = offset + length
    return entries, size


class SlabLayout(NamedTuple):
    entries: list[tuple[str, torch.Tensor, int, int]]
    capacity: int


def shard_bank_layout(items: Iterable[tuple[str, torch.Tensor]], bucket_bytes: int) -> tuple[list[SlabLayout], int]:
    """Pack shards into power-of-two bounded slabs (default <= 512 MiB) to
    avoid PyTorch's CachingHostAllocator doubling a single huge allocation."""
    entries, total = shard_layout(items)
    if not entries:
        return [], 0
    limit = 1 << (max(1, min(total, bucket_bytes)).bit_length() - 1)
    slabs: list[SlabLayout] = []
    group: list[tuple[str, torch.Tensor, int, int]] = []
    size = 0
    for name, tensor, _, length in entries:
        width = tensor.element_size()
        offset = (size + width - 1) // width * width
        if size and length and offset + length > limit:
            slabs.append(SlabLayout(group, 1 << (size - 1).bit_length()))
            group, offset = [], 0
        group.append((name, tensor, offset, length))
        size = offset + length
    if group:
        slabs.append(SlabLayout(group, 1 << (size - 1).bit_length() if size else 0))
    charged = sum(slab.capacity for slab in slabs)
    single = 1 << (total - 1).bit_length() if total else 0
    if charged > single:
        return [SlabLayout(entries, single)], single
    return slabs, charged


def _view(storage: torch.Tensor, tensor: torch.Tensor, offset: int, length: int) -> torch.Tensor:
    return storage.narrow(0, offset, length).view(tensor.dtype).view(tensor.shape)


class PinnedShardBank:
    """Host slabs backing a complete rank-local snapshot."""

    def __init__(self, sizes: tuple[int, ...], *, pin_memory: bool = True, spare: bool = False) -> None:
        self.sizes = sizes
        self.pin_memory = pin_memory
        self.nbytes = sum(sizes)
        started = perf_counter()
        self.slabs = tuple(
            torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=pin_memory and size > 0) for size in sizes
        )
        self.by_address = {slab.data_ptr(): slab for slab in self.slabs if slab.numel()}
        logger.info(
            "Host shard bank allocated: bytes=%d pinned=%s spare=%s elapsed_s=%.4f",
            self.nbytes,
            pin_memory,
            spare,
            perf_counter() - started,
        )


def preallocate_spare_bank(
    sizes: tuple[int, ...], device: torch.device, *, pin_memory: bool = True
) -> PinnedShardBank | None:
    try:
        if device.type == "cuda":
            with torch.cuda.device(device):
                return PinnedShardBank(sizes, pin_memory=pin_memory, spare=True)
        return PinnedShardBank(sizes, pin_memory=False, spare=True)
    except (MemoryError, RuntimeError) as exc:
        if not isinstance(exc, (MemoryError, torch.OutOfMemoryError)) and not any(
            text in str(exc).lower() for text in ("out of memory", "cannot allocate memory", "can't allocate memory")
        ):
            raise
        logger.warning("Could not preallocate %d host shard bytes: %s", sum(sizes), exc)
        return None


def _copy_bank_slices(bank: PinnedShardBank, slot: torch.Tensor, layout: list) -> None:
    """Coalesce adjacent slices within the same host slab into one DMA."""
    slab = None
    src = dst = end = 0
    for _, host, offset, length in layout:
        if not length:
            continue
        start = host.storage_offset() * host.element_size()
        storage = bank.by_address[host.data_ptr() - start]
        if storage is not slab or start - src != offset - dst:
            if end > dst:
                slot[dst:end].copy_(slab[src : src + end - dst], non_blocking=True)
            slab, src, dst = storage, start, offset
        end = offset + length
    if end > dst:
        slot[dst:end].copy_(slab[src : src + end - dst], non_blocking=True)


class ShardBackup:
    """Snapshot local shards into a host bank (async CUDA D2H stream or CPU
    clone)."""

    def __init__(
        self,
        entries: list[SlabLayout],
        size: int,
        spare: PinnedShardBank | None,
        budget: int,
        bucket_bytes: int,
    ) -> None:
        if size > budget:
            raise ValueError(f"Aligned shard banks ({size} B) exceed host budget ({budget} B)")
        first_tensor = next((t for slab in entries for _, t, _, _ in slab.entries), None)
        is_cuda = first_tensor is not None and first_tensor.is_cuda
        sizes = tuple(slab.capacity for slab in entries)
        if spare is not None and spare.sizes == sizes and spare.pin_memory == is_cuda:
            self.storage = spare
        else:
            self.storage = PinnedShardBank(sizes, pin_memory=is_cuda)
        self.targets: dict[str, torch.Tensor] = {}
        self.stream: Any = None
        self.events: list[Any] = []
        if not entries:
            return
        if is_cuda:
            device = first_tensor.device
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
            try:
                with torch.cuda.stream(self.stream):
                    copied = 0
                    for (group, _), slab in zip(entries, self.storage.slabs, strict=True):
                        for name, source, offset, length in group:
                            if copied and copied + length > bucket_bytes:
                                self.events.append(self.stream.record_event())
                                copied = 0
                            target = _view(slab, source, offset, length)
                            raw_shard(target).copy_(raw_shard(source), non_blocking=True)
                            self.targets[name] = target
                            copied += length
                    self.events.append(self.stream.record_event())
            except BaseException:
                self.stream.synchronize()
                raise
        else:
            for (group, _), slab in zip(entries, self.storage.slabs, strict=True):
                for name, source, offset, length in group:
                    target = _view(slab, source, offset, length)
                    raw_shard(target).copy_(raw_shard(source))
                    self.targets[name] = target

    def finish(self) -> None:
        if self.events:
            self.events[-1].synchronize()


class CudaShardInputs(Mapping[str, torch.Tensor]):
    """Privately owned device inputs for Bridge conversion with optional
    double-buffered H2D prefetch."""

    def __init__(
        self,
        shards: Mapping[str, torch.Tensor],
        device: torch.device,
        slot_bytes: int = 0,
        *,
        bank: PinnedShardBank | None = None,
    ) -> None:
        self.shards = shards
        self.device = device
        self.slot_bytes = slot_bytes if device.type == "cuda" else 0
        self._bank = bank
        self.active: dict[str, torch.Tensor] = {}
        self._slots: list[torch.Tensor | None] = [None, None]
        self._slot_capacity = [0, 0]
        self._copies: Any = None

    def __len__(self) -> int:
        return len(self.shards)

    def __iter__(self) -> Iterator[str]:
        return iter(self.shards)

    def __getitem__(self, name: str) -> torch.Tensor:
        value = self.active.get(name, self.shards[name])
        if value.device == self.device:
            return raw_shard(value).clone().view(value.dtype)
        return raw_shard(value).to(self.device, non_blocking=True).view(value.dtype)

    def join_prefetch(self, compute: Any) -> None:
        if self._copies is not None:
            compute.wait_stream(self._copies)

    def _prefetch_bucket(self, index: int, group: Sequence[Any], vanilla: Mapping[Any, str], rank: int) -> tuple:
        items = [(vanilla[i.name], self.shards[vanilla[i.name]]) for i in group if i.src_rank == rank]
        if self._bank is not None:
            items.sort(key=lambda item: item[1].data_ptr())
        elif not all(t.is_pinned() for _, t in items):
            return {}, None
        layout, size = shard_layout(items)
        if not size or size > self.slot_bytes:
            return {}, None
        slot = index % 2
        capacity = self._slot_capacity[slot]
        with torch.cuda.stream(self._copies):
            buf = self._slots[slot]
            if buf is not None and capacity != buf.numel():
                self._slots[slot] = buf = None
            if buf is None:
                try:
                    self._slots[slot] = buf = torch.empty(capacity, dtype=torch.uint8, device=self.device)
                except torch.OutOfMemoryError:
                    return {}, None
            views = {name: _view(buf, host, offset, length) for name, host, offset, length in layout}
            if self._bank is None:
                for name, host, _, _ in layout:
                    raw_shard(views[name]).copy_(raw_shard(host), non_blocking=True)
            else:
                _copy_bank_slices(self._bank, buf, layout)
            return views, self._copies.record_event()

    def prefetch(self, buckets: Sequence[Sequence[Any]], vanilla: Mapping[Any, str], rank: int) -> Iterator:
        if not self.slot_bytes or not buckets:
            yield from buckets
            return
        compute = torch.cuda.current_stream(self.device)
        if self._copies is None:
            self._copies = torch.cuda.Stream(device=self.device)
        self._slot_capacity = [0, 0]
        for i, group in enumerate(buckets):
            local = [self.shards[vanilla[info.name]] for info in group if info.src_rank == rank]
            size = sum(t.nbytes for t in local)
            if 0 < size <= self.slot_bytes:
                alignment = sum(t.element_size() - 1 for t in local)
                capacity = min(size + alignment, self.slot_bytes)
                self._slot_capacity[i % 2] = max(self._slot_capacity[i % 2], capacity)
        current = self._prefetch_bucket(0, buckets[0], vanilla, rank)
        for i, group in enumerate(buckets):
            following = self._prefetch_bucket(i + 1, buckets[i + 1], vanilla, rank) if i + 1 < len(buckets) else None
            self.active, ready = current
            if ready is not None:
                compute.wait_event(ready)
            try:
                yield group
            finally:
                self.active = {}
                if ready is not None:
                    self._copies.wait_stream(compute)
            current = following
