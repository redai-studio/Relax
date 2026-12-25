# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Contiguous FIFO ring for activation staging and event-protected buffer
reuse."""

from __future__ import annotations

from collections import deque
from threading import Lock

import torch


PAGE = 2 << 20


def align(size: int) -> int:
    return ((size + PAGE - 1) // PAGE) * PAGE


class Pool:
    def __init__(self, capacity: int, device: torch.device) -> None:
        self.buffer = torch.empty(capacity, device=device, dtype=torch.uint8)
        self.capacity = capacity
        self.lock = Lock()
        self.active = {}
        self.pending = deque()
        self.fences = {}
        self.tail = 0
        self.waits = 0

    def take(self, size: int, stream: torch.cuda.Stream | None = None, *, reserve: int = 0) -> int | None:
        """FIFO byte ring. Absolute positions charge wrap padding until the
        head passes it.

        Optional copies never wait. Only a preplanned collective or a prefetch
        may order reuse after an unfinished DMA on the same device.
        """
        if size <= 0 or reserve < 0 or size + reserve > self.capacity:
            return None
        with self.lock:
            while self.pending:
                head = self.pending[0]
                events = self.fences.get(head)
                if events is None or any(not e.query() for e in events):
                    break
                self.pending.popleft()
                del self.fences[head]

            start = self.tail if self.pending else 0
            pos = start % self.capacity
            if pos + size > self.capacity:
                start += self.capacity - pos
                pos = 0
            end = start + size
            # Leave room for the next mandatory allocation even if it must wrap.
            available = end + reserve
            if end % self.capacity + reserve > self.capacity:
                available += self.capacity - end % self.capacity
            while self.pending and available - self.pending[0] > self.capacity:
                head = self.pending[0]
                if stream is None or head not in self.fences:
                    return None
                for event in self.fences.pop(head):
                    stream.wait_event(event)
                    self.waits += 1
                self.pending.popleft()
            self.pending.append(start)
            self.active[pos] = start
            self.tail = end
            return pos

    def retire(self, start: int, events: list[torch.cuda.Event]) -> None:
        with self.lock:
            self.fences[self.active.pop(start)] = events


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
            raise RuntimeError("Activation outside its pool lease")
        view = torch.empty(0, dtype=dtype, device=self.pool.buffer.device)
        return view.set_(self.pool.buffer.untyped_storage(), (self.start + offset) // dtype.itemsize, (count,), (1,))

    def written(self, event: torch.cuda.Event) -> None:
        self.pool.retire(self.start, [event])
        self.start = None

    def acquire(self, stream: torch.cuda.Stream) -> None:
        # In PP1 backward only the current window and the next prefetch are live.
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
