# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Nonblocking forward placement and event-protected H2D leases."""

from __future__ import annotations

from threading import Lock

import torch

from relax.backends.megatron.s1_policy import PAGE, align


class Pool:
    def __init__(self, capacity: int, device: torch.device) -> None:
        self.buffer = torch.empty(capacity, device=device, dtype=torch.uint8)
        self.capacity = capacity
        self.lock = Lock()
        self.active = {}
        self.fences = []

    def take(self, size: int, stream: torch.cuda.Stream | None = None) -> int | None:
        """Forward never queues a wait.

        Only the prefetch stream may wait on old readers.
        """
        with self.lock:
            self.fences = [(a, b, ev) for a, b, ev in self.fences if not ev.query()]
            occupied = list(self.active.items())
            if stream is None:
                occupied.extend((a, b) for a, b, _ in self.fences)
            start = 0
            for a, b in sorted(occupied):
                if a >= start + size:
                    break
                start = max(start, b)
            if start + size > self.capacity:
                return None
            if stream is not None:
                for a, b, event in self.fences:
                    if a < start + size and start < b:
                        stream.wait_event(event)
            self.active[start] = start + size
            return start

    def retire(self, start: int, events: list[torch.cuda.Event]) -> None:
        with self.lock:
            end = self.active.pop(start)
            self.fences.extend((start, end, event) for event in events)


class Lease:
    def __init__(self, pool: Pool) -> None:
        self.pool = pool
        self.busy = False
        self.start = None
        self.size = 0

    def allocate(self, size: int) -> bool:
        self.size = align(size)
        if self.size * 2 > self.pool.capacity:
            return False
        self.start = self.pool.take(self.size)
        return self.start is not None

    def view(self, offset: int, count: int, dtype: torch.dtype) -> torch.Tensor:
        if self.start is None or offset + count * dtype.itemsize > self.size:
            raise RuntimeError("S1 activation outside its pool lease")
        view = torch.empty(0, dtype=dtype, device=self.pool.buffer.device)
        return view.set_(self.pool.buffer.untyped_storage(), (self.start + offset) // dtype.itemsize, (count,), (1,))

    def written(self, event: torch.cuda.Event) -> None:
        self.pool.retire(self.start, [event])
        self.start = None

    def acquire(self, stream: torch.cuda.Stream) -> None:
        # In PP1 backward only the current QSA and the next prefetch are live.
        # Reserve uniform halves so a smaller previous lease cannot fragment the arena.
        half = (self.pool.capacity // (2 * PAGE)) * PAGE
        self.start = self.pool.take(half, stream)
        if self.start is None:
            raise RuntimeError("Unexpected extra live activation in PP1 backward")

    def release(self, consumers: set, ready: torch.cuda.Event) -> None:
        fences = [ready]
        for sid, dev, kind in consumers:
            stream = torch.cuda.Stream(stream_id=sid, device_index=dev, device_type=kind)
            fences.append(stream.record_event())
        self.pool.retire(self.start, fences)
        self.start = None
