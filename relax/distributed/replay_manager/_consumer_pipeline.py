# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded, ordered lookahead for immutable consumer sources.

The budget covers queued decoded results, including running producers. Results
already handed to attention/tape and the separate encoded-body cache retain
their own lifetimes. One worker serializes cache mutation and CUDA submission.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any, Callable, Sequence


class OrderedPrefetch:
    def __init__(
        self,
        sources: Sequence[Any],
        load: Callable,
        *,
        size_of: Callable[[Any], int],
        capacity_bytes: int,
        max_sources: int = 4,
    ) -> None:
        if capacity_bytes <= 0 or max_sources <= 0 or not sources:
            raise ValueError("Consumer lookahead requires sources and positive budgets")
        self.sources = tuple(sources)
        self.load = load
        self.capacity_bytes = capacity_bytes
        self.max_sources = max_sources
        self.sizes = tuple(size_of(source) for source in sources)
        if min(self.sizes) < 0:
            raise ValueError("Consumer result sizes must be nonnegative")
        if max(self.sizes) > capacity_bytes:
            raise BufferError("One decoded consumer source exceeds the ready queue budget")
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-consumer-ready")
        self.queue = deque()
        self.epoch = self.consume_cursor = self.schedule_cursor = 0
        self.reserved_bytes = self.peak_bytes = self.peak_sources = 0
        self.wait_seconds = 0.0
        self.closed = False
        self._fill()

    def _fill(self) -> None:
        while self.schedule_cursor < len(self.sources) and len(self.queue) < self.max_sources:
            index = self.schedule_cursor
            size = self.sizes[index]
            if self.reserved_bytes + size > self.capacity_bytes:
                break
            future = self.executor.submit(self.load, self.sources[index])
            self.queue.append((self.epoch, index, size, future))
            self.schedule_cursor += 1
            self.reserved_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.reserved_bytes)
            self.peak_sources = max(self.peak_sources, len(self.queue))

    def take(self, source: Any) -> Any:
        if self.closed:
            raise RuntimeError("Consumer lookahead is closed")
        if self.consume_cursor == len(self.sources):
            if self.queue or self.reserved_bytes:
                raise RuntimeError("Consumer lookahead retained a consumed epoch")
            if source is not self.sources[0]:
                raise RuntimeError("Consumer lookahead epoch must restart at its first source")
            self.epoch += 1
            self.consume_cursor = self.schedule_cursor = 0
            self._fill()
        if source is not self.sources[self.consume_cursor]:
            raise RuntimeError("Consumer lookahead source consumption order changed")
        epoch, index, size, future = self.queue[0]
        if (epoch, index) != (self.epoch, self.consume_cursor):
            raise RuntimeError("Consumer lookahead returned a stale epoch")
        started = perf_counter()
        try:
            result = future.result()
        finally:
            self.wait_seconds += perf_counter() - started
        self.queue.popleft()
        self.reserved_bytes -= size
        self.consume_cursor += 1
        self._fill()
        return result

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        error = None
        try:
            for _, _, _, future in self.queue:
                try:
                    future.result()
                except BaseException as exc:
                    error = error or exc
        finally:
            self.executor.shutdown(wait=True)
            self.queue.clear()
            self.reserved_bytes = 0
            self.sources = ()
            self.load = None
        if error is not None:
            raise error


class CudaConsumerPipeline:
    """Produce tensor tuples on one stream; drain before consumer leases are
    released.

    The caller supplies source order, result size, and materialization.
    Returned tensors are ordinary autograd-compatible tensors, not inference
    tensors.
    """

    def __init__(
        self,
        sources: Sequence[Any],
        load: Callable,
        *,
        device: Any,
        size_of: Callable[[Any], int],
        capacity_bytes: int,
        max_sources: int = 4,
    ) -> None:
        import torch

        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.wait_events = []
        self.stats = {}

        def produce(source):
            with torch.cuda.device(device), torch.cuda.stream(self.stream), torch.no_grad():
                result = load(source)
                ready = torch.cuda.Event()
                ready.record(self.stream)
                return result, ready

        self.queue = OrderedPrefetch(
            sources, produce, size_of=size_of, capacity_bytes=capacity_bytes, max_sources=max_sources
        )

    @property
    def closed(self) -> bool:
        return self.queue.closed

    def take(self, source: Any) -> Any:
        import torch

        stream = torch.cuda.current_stream(self.device)
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before.record(stream)
        result, ready = self.queue.take(source)
        stream.wait_event(ready)
        after.record(stream)
        self.wait_events.append((before, after))
        for tensor in result:
            tensor.record_stream(stream)
        return result

    def close(self) -> None:
        if self.closed:
            return
        try:
            self.queue.close()
        finally:
            self.stream.synchronize()
            wait_ms = 0.0
            for before, after in self.wait_events:
                after.synchronize()
                wait_ms += before.elapsed_time(after)
            self.stats.update(
                ready_queue_peak_bytes=self.queue.peak_bytes,
                ready_queue_peak_sources=self.queue.peak_sources,
                pipeline_consumer_wait_seconds=self.queue.wait_seconds,
                pipeline_gpu_stream_wait_seconds=wait_ms / 1000,
                pipeline_reads=len(self.wait_events),
            )
            self.wait_events.clear()
