# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded, host-scheduled activation copies on one CUDA stream."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Condition, Lock, Thread
from time import perf_counter_ns, sleep
from typing import Callable, ContextManager, Iterator, Literal
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch


def _sm_copy_for(dst: torch.Tensor, src: torch.Tensor) -> Callable[[torch.Tensor, torch.Tensor], None] | None:
    """Only flat, byte-preserving CPU/CUDA transfers can bypass the copy
    engine."""
    if not torch.version.cuda or src.is_cuda == dst.is_cuda:
        return None
    host = dst if src.is_cuda else src
    if host.device.type != "cpu" or not host.is_pinned() or src.dtype != dst.dtype:
        return None
    if src.is_conj() or dst.is_conj() or src.is_neg() or dst.is_neg():
        return None
    if src.ndim != 1 or src.shape != dst.shape or src.stride() != (1,) or dst.stride() != (1,):
        return None
    try:
        from relax.utils.activation_copy import copy_on_sm
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        return None
    return copy_on_sm


class Transfer(Future[torch.cuda.Event]):
    """The future resolves only after the completion event has been
    recorded."""

    # Publishing the last event permits stream waits, not host buffer reuse.
    # Only the worker polls CUDA. A withdrawn copy may never launch.
    _in_flight = False

    def host_reusable(self) -> bool:
        return self.done() and not self._in_flight and self.exception() is None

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
    last_event: torch.cuda.Event | None = None
    issuing: bool = False
    reclaimed: bool = False
    sm_copy: Callable[[torch.Tensor, torch.Tensor], None] | None = None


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
        self._priority_epoch = 0
        self.prefetch_lock = Lock()
        # Count both queued and completed speculative reloads until the save
        # dies. A device queue must never keep a decoder's autograd graph alive.
        self.prefetched: WeakKeyDictionary[object, int] = WeakKeyDictionary()
        self.running = False
        self.error: Exception | None = None
        self.direction = direction
        # Feedback is local to one device and direction, owned by its single worker.
        self._slice_bytes = 16 << 20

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
                    self._priority_epoch += 1
                    self.cv.notify_all()
                    break

    def reclaim_source(self, ticket: Transfer) -> torch.Tensor | None:
        """Withdraw an unfinished private D2H save before scheduling its
        restore.

        The sole consumer must discard the host copy. The ticket now fences the
        producer or the last issued chunk, including a concurrent launch. The
        worker never waits for a native priority scope to finish a withdrawal.
        """
        if self.direction != "d2h" or ticket.done():
            return None
        with self.cv:
            for job in self.pending:
                if job.ticket is not ticket or job.reclaimed:
                    continue
                if len(job.dependencies) != 1 or isinstance(job.dependencies[0], Transfer):
                    return None
                job.reclaimed = True
                if not job.issuing:
                    self.pending.remove(job)
                    ticket.set_result(job.last_event if job.last_event is not None else job.dependencies[0])
                return job.src
        return None

    @contextmanager
    def priority(self, completion: Callable[[], torch.cuda.Event | None] | None = None) -> Iterator[None]:
        """Let native metadata issue on its original stream before admitting
        more bulk copies."""
        with self.cv:
            self.priority_depth += 1
            self._priority_epoch += 1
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
                        self.fences.append(fence)
                    self.cv.notify_all()

    def _next_request(self) -> TransferRequest | None:
        # CUDA queries can block in the driver. Never hold the submission
        # lock while polling them or a native copy cannot enter its scope.
        while True:
            with self.cv:
                if not self.cv.wait_for(lambda: self.pending, timeout=0.5):
                    self.running = False
                    return None
                self.cv.wait_for(lambda: not self.priority_depth)
                epoch = self._priority_epoch
                fences, self.fences = self.fences, []
                candidates = tuple(self.pending)
            fences = [e for e in fences if not e.query()]
            selected = None
            if not fences:
                selected = next((job for job in candidates if all(d.query() for d in job.dependencies)), None)
            del candidates
            with self.cv:
                self.fences.extend(fences)
                if selected is None:
                    self.cv.wait(timeout=0.0002)
                elif epoch == self._priority_epoch and not selected.reclaimed:
                    # Re-check priority after allocating a CPU or GPU destination.
                    selected.issuing = isinstance(selected.dst, torch.Tensor)
                    selected.ticket._in_flight = selected.issuing
                    return selected
            del selected

    def _run(self) -> None:
        # A worker retires on idle. No model reference or CUDA context lives in a permanent service thread.
        try:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream), torch.no_grad():
                while True:
                    job = self._next_request()
                    if job is None:
                        return
                    if not job.issuing:
                        job.dst = job.dst()
                        del job
                        continue
                    start = job.offset
                    if start == 0:
                        job.sm_copy = _sm_copy_for(job.dst, job.src)
                    size = job.src.element_size()
                    cap = job.chunk_bytes
                    limit = min(cap, self._slice_bytes)
                    end = min(start + max(1, limit // size), job.src.numel())
                    full = (end - start) * size >= self._slice_bytes
                    with torch.profiler.record_function(job.label):
                        if start == 0 and job.src.is_cuda:
                            # The pending request owns the source until this stream
                            # is registered, including time spent waiting for a gate.
                            job.src.record_stream(self.stream)
                        started = perf_counter_ns()
                        if job.sm_copy is None:
                            job.dst[start:end].copy_(job.src[start:end], non_blocking=True)
                        else:
                            job.sm_copy(job.dst[start:end], job.src[start:end])
                        event = self.stream.record_event()
                    with self.cv:
                        job.issuing = False
                        job.offset = end
                        job.last_event = event
                        if job.reclaimed or end == job.src.numel():
                            self.pending.remove(job)
                            job.ticket.set_result(event)
                    # A custom kernel bypasses PyTorch's pinned allocator event
                    # tracking. Keep both endpoints alive until the GPU is done.
                    while not event.query():
                        sleep(0)
                    job.ticket._in_flight = False
                    del job
                    # Use observed service time, including host scheduling. Short tails
                    # and smaller caller limits do not measure a full scheduling slice.
                    if full:
                        elapsed = perf_counter_ns() - started
                        if elapsed > 1_000_000:
                            self._slice_bytes = max(4 << 20, self._slice_bytes // 2)
                        elif elapsed < 400_000:
                            self._slice_bytes = min(cap, self._slice_bytes * 2)
                    sleep(0)
        except Exception as exc:
            with self.cv:
                self._fail(exc)
