# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bound the number of outstanding activation DMAs on a single copy stream."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import torch


CHUNK_BYTES = 16 << 20
MAX_IN_FLIGHT = 2


class PendingCopy:
    """Fence for a transfer whose final event may not have been recorded yet."""

    def __init__(self, submitted: Future[torch.cuda.Event]) -> None:
        self.submitted = submitted

    def query(self) -> bool:
        return self.submitted.done() and self.submitted.result().query()

    def wait(self, stream: torch.cuda.Stream) -> None:
        # Waiting on an unrecorded CUDA event would silently do nothing.
        stream.wait_event(self.submitted.result())


class ChunkedDMA:
    """One producer per direction. Only the producer waits for DMA credits."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self.stream = stream
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="activation-dma")
        self.credits = deque()
        self.tail: PendingCopy | None = None

    def submit(self, dst, src, samples, dependency: PendingCopy | None = None) -> PendingCopy:
        # Capture the producer on the caller. CUDA stream state is thread-local.
        producer = torch.cuda.current_stream().record_event()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples.append((start, end))
        job = self.worker.submit(self._copy, dst, src, producer, start, end, dependency, self.tail)
        self.tail = PendingCopy(job)
        return self.tail

    def _copy(self, dst, src, producer, start, end, dependency, previous):
        if previous is not None:
            previous.submitted.result()  # Propagate earlier submission failures.
        with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
            if dependency is not None:
                dependency.wait(self.stream)
            self.stream.wait_event(producer)
            self.stream.record_event(start)
            for offset in range(0, src.numel(), CHUNK_BYTES):
                if len(self.credits) == MAX_IN_FLIGHT:
                    event = self.credits.popleft()
                    event.synchronize()
                else:
                    event = torch.cuda.Event()
                region = slice(offset, offset + CHUNK_BYTES)
                dst[region].copy_(src[region], non_blocking=True)
                self.credits.append(self.stream.record_event(event))
            return self.stream.record_event(end)

    def flush(self) -> None:
        if self.tail is not None:
            self.tail.submitted.result()
