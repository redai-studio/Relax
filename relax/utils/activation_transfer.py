# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded, host-scheduled activation copies on one CUDA stream."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Condition, Lock, Thread
from typing import Callable, ContextManager, Iterator, Literal
from weakref import WeakSet

import torch


class Transfer(Future[torch.cuda.Event]):
    """The future resolves only after the completion event has been
    recorded."""

    start: torch.cuda.Event | None = None

    def query(self) -> bool:
        return self.done() and self.result().query()


@dataclass(eq=False)
class TransferRequest:
    dst: torch.Tensor
    src: torch.Tensor
    chunk_bytes: int
    dependencies: tuple[torch.cuda.Event | Transfer, ...]
    label: str
    ticket: Transfer = field(default_factory=Transfer)
    offset: int = 0


Direction = Literal["d2h", "h2d"]
_queues: WeakSet[TransferQueue] = WeakSet()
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
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    with _queues_lock:
        queues = [q for q in _queues if q.stream.device == device and q.direction == direction]
    if not queues:
        return nullcontext()

    @contextmanager
    def hold() -> Iterator[None]:
        fence = None
        with ExitStack() as stack:
            for queue in queues:
                stack.enter_context(queue.priority(lambda: fence))
            try:
                yield
            finally:
                if completion is not None:
                    fence = completion()

    return hold()


def priority_scalar(value: torch.Tensor) -> bool | int | float | complex:
    """Read a native control scalar with priority over background D2H."""
    with priority_transfers(value.device, "d2h"):
        return value.item()


class TransferQueue:
    """Admit one chunk at a time in one direction, outside the training
    thread."""

    def __init__(self, stream: torch.cuda.Stream, direction: Direction | None = None):
        self.stream = stream
        self.cv = Condition()
        self.pending: deque[TransferRequest] = deque()
        self.priority_depth = 0
        self.fences: list[torch.cuda.Event] = []
        self.running = False
        self.error: Exception | None = None
        self.direction = direction
        if direction is not None:
            with _queues_lock:
                _queues.add(self)

    def submit(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        chunk_bytes: int,
        dependencies: tuple[torch.cuda.Event | Transfer, ...],
        label: str,
    ) -> Transfer:
        request = TransferRequest(dst, src, chunk_bytes, dependencies, label)
        self.submit_many([request])
        return request.ticket

    def submit_many(self, requests: list[TransferRequest]) -> None:
        if not requests:
            return
        with self.cv:
            if self.error is not None:
                for request in requests:
                    request.ticket.set_exception(self.error)
                raise RuntimeError("Activation copy worker failed") from self.error
            self.pending.extend(requests)
            if not self.running:
                self.running = True
                try:
                    Thread(target=self._run, name=f"activation-copy-{self.stream.device.index}", daemon=True).start()
                except Exception as exc:
                    self._fail(exc)
                    raise
            self.cv.notify_all()

    @contextmanager
    def batch(self) -> Iterator[list[TransferRequest]]:
        """Publish a layer once.

        Every prepared ticket must eventually resolve.
        """
        requests: list[TransferRequest] = []
        try:
            yield requests
        finally:
            # Even if packing a later save raises, earlier saves already own
            # tickets and buffer leases. Let their transfers finish normally.
            self.submit_many(requests)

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
    def priority(self, completion: Callable[[], torch.cuda.Event | None]) -> Iterator[None]:
        """Let native metadata issue on its original stream before admitting
        more bulk copies."""
        with self.cv:
            self.priority_depth += 1
        fence = None
        try:
            yield
        finally:
            try:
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
                inflight: torch.cuda.Event | None = None
                while True:
                    with self.cv:
                        if not self.pending:
                            if not self.cv.wait_for(lambda: self.pending, timeout=0.5):
                                # Preserve the in-flight bound across worker retirement and restart.
                                if inflight is not None and not inflight.query():
                                    continue
                                self.running = False
                                return
                        if inflight is not None and inflight.query():
                            inflight = None
                        self.fences = [event for event in self.fences if not event.query()]
                        job = None
                        if not self.priority_depth and not self.fences and inflight is None:
                            job = next((j for j in self.pending if all(d.query() for d in j.dependencies)), None)
                        if job is None:
                            self.cv.wait(timeout=0.0002)
                            continue
                        # Reserve one slot. Native submissions never wait for the CUDA call or a DMA.
                        start = job.offset
                        end = min(start + job.chunk_bytes // job.src.element_size(), job.src.numel())
                    with torch.profiler.record_function(job.label):
                        if start == 0 and job.src.is_cuda:
                            # The pending request owns the source until this stream
                            # is registered, including time spent waiting for a gate.
                            job.src.record_stream(self.stream)
                        if start == 0 and job.dst.is_cuda:
                            job.dst.record_stream(self.stream)
                        if start == 0 and job.src.nbytes >= 1 << 20:
                            job.ticket.start = torch.cuda.Event(enable_timing=True)
                            job.ticket.start.record(self.stream)
                        job.dst[start:end].copy_(job.src[start:end], non_blocking=True)
                        event = torch.cuda.Event(enable_timing=job.ticket.start is not None and end == job.src.numel())
                        event.record(self.stream)
                    inflight = event
                    with self.cv:
                        job.offset = end
                        if end == job.src.numel():
                            self.pending.remove(job)
                            job.ticket.set_result(event)
                    del job
        except Exception as exc:
            with self.cv:
                self._fail(exc)
