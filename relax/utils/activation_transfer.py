# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded, host-scheduled activation copies on one CUDA stream."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Condition, Lock, Thread
from time import sleep
from typing import Callable, ContextManager, Iterator, Literal
from weakref import WeakValueDictionary

import torch


class Transfer(Future[torch.cuda.Event]):
    """The future resolves only after the completion event has been
    recorded."""

    def query(self) -> bool:
        return self.done() and self.result().query()


@dataclass(eq=False)
class TransferRequest:
    dst: torch.Tensor | Callable[[], torch.Tensor]
    src: torch.Tensor
    chunk_bytes: int
    dependencies: tuple[torch.cuda.Event | Transfer, ...]
    label: str
    ticket: Transfer = field(default_factory=Transfer)
    offset: int = 0


Direction = Literal["d2h", "h2d"]
_queues: WeakValueDictionary[tuple[int, Direction], TransferQueue] = WeakValueDictionary()
_queues_lock = Lock()


def priority_transfers(
    device: torch.device,
    direction: Direction,
    completion: Callable[[], torch.cuda.Event | None] | None = None,
) -> ContextManager[None]:
    """Pause new activation chunks while a native critical copy issues.

    Synchronous callers can leave on return. Async callers supply an event
    recorded after the native copy on its actual stream. Queues are discovered
    by device so autograd and input-prefetch threads see the same scheduler.
    """
    if not _queues or device.type != "cuda":
        return nullcontext()
    index = torch.cuda.current_device() if device.index is None else device.index
    with _queues_lock:
        queue = _queues.get((index, direction))
    return nullcontext() if queue is None else queue.priority(completion)


class TransferQueue:
    """One background stream and one in-flight chunk per CUDA device and
    direction in this process."""

    @classmethod
    def for_device(cls, device: torch.device, direction: Direction) -> TransferQueue:
        """Share admission across decoder instances, including concurrent first
        use."""
        if device.type != "cuda":
            raise ValueError("Activation transfers require a CUDA device")
        index = torch.cuda.current_device() if device.index is None else device.index
        key = (index, direction)
        with _queues_lock:
            queue = _queues.get(key)
            if queue is None:
                queue = cls(torch.cuda.Stream(device=index), direction)
                _queues[key] = queue
            return queue

    def __init__(self, stream: torch.cuda.Stream, direction: Direction):
        self.stream = stream
        self.cv = Condition()
        self.pending: deque[TransferRequest] = deque()
        self.priority_depth = 0
        self.fences: list[torch.cuda.Event] = []
        self.running = False
        self.error: Exception | None = None
        self.direction = direction

    def deferred_bytes(self) -> int:
        """Count queued destinations that the CUDA allocator cannot see yet."""
        with self.cv:
            return sum(job.src.nbytes for job in self.pending if not isinstance(job.dst, torch.Tensor))

    def submit(
        self,
        dst: torch.Tensor | Callable[[], torch.Tensor],
        src: torch.Tensor,
        chunk_bytes: int,
        dependencies: tuple[torch.cuda.Event | Transfer, ...],
        label: str,
    ) -> Transfer:
        request = TransferRequest(dst, src, chunk_bytes, dependencies, label)
        with self.cv:
            if self.error is not None:
                raise RuntimeError("Activation copy worker failed") from self.error
            self.pending.append(request)
            if not self.running:
                self.running = True
                try:
                    name = f"activation-{self.direction}-{self.stream.device.index}"
                    Thread(target=self._run, name=name, daemon=True).start()
                except Exception as exc:
                    self._fail(exc)
                    raise
            self.cv.notify_all()
        return request.ticket

    def _fail(self, exc: Exception) -> None:
        self.error = exc
        for job in self.pending:
            job.ticket.set_exception(exc)
        self.pending.clear()
        self.running = False
        self.cv.notify_all()

    def promote(self, ticket: Transfer) -> None:
        with self.cv:
            for copy in self.pending:
                if copy.ticket is ticket:
                    self.pending.remove(copy)
                    self.pending.appendleft(copy)
                    self.cv.notify_all()
                    break

    @contextmanager
    def priority(self, completion: Callable[[], torch.cuda.Event | None] | None = None) -> Iterator[None]:
        """Let native metadata issue on its original stream before admitting
        more bulk copies."""
        with self.cv:
            self.priority_depth += 1
        fence = None
        try:
            yield
        finally:
            try:
                if completion is not None:
                    fence = completion()
            finally:
                with self.cv:
                    self.priority_depth -= 1
                    if fence is not None:
                        self.fences = [e for e in self.fences if not e.query()]
                        self.fences.append(fence)
                    self.cv.notify_all()

    def _run(self) -> None:
        # A worker retires on idle. No model reference or CUDA context lives in a permanent service thread.
        try:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream), torch.no_grad():
                while True:
                    with self.cv:
                        if not self.cv.wait_for(lambda: self.pending, timeout=0.5):
                            self.running = False
                            return
                        self.fences = [event for event in self.fences if not event.query()]
                        job = None
                        if not self.priority_depth and not self.fences:
                            job = next((j for j in self.pending if all(d.query() for d in j.dependencies)), None)
                        if job is None:
                            self.cv.wait(timeout=0.0002)
                            continue
                        # Reserve one slot. Native submissions never wait for the CUDA call or a DMA.
                        start = job.offset
                        end = min(start + max(1, job.chunk_bytes // job.src.element_size()), job.src.numel())
                    with torch.profiler.record_function(job.label):
                        if start == 0 and job.src.is_cuda:
                            # The pending request owns the source until this stream
                            # is registered, including time spent waiting for a gate.
                            job.src.record_stream(self.stream)
                        if not isinstance(job.dst, torch.Tensor):
                            job.dst = job.dst()
                        job.dst[start:end].copy_(job.src[start:end], non_blocking=True)
                        event = self.stream.record_event()
                    with self.cv:
                        job.offset = end
                        if end == job.src.numel():
                            self.pending.remove(job)
                            job.ticket.set_result(event)
                    del job
                    # Yield the worker while polling and once after completion.
                    # Other streams can submit copies without a module-specific hook.
                    finished = False
                    while not finished:
                        finished = event.query()
                        sleep(0)
        except Exception as exc:
            with self.cv:
                self._fail(exc)
