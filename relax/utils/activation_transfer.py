# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded, host-scheduled activation copies on one CUDA stream."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Condition, Lock, Thread
from time import sleep
from typing import Callable, ContextManager, Iterator, Literal
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch


class Transfer(Future[torch.cuda.Event]):
    """Publish the CUDA event before its storage is safe to reuse."""

    _in_flight = False

    def host_reusable(self) -> bool:
        return self.done() and not self._in_flight and self.exception() is None


@dataclass(eq=False)
class TransferRequest:
    dst: torch.Tensor | Callable[[], torch.Tensor]
    src: torch.Tensor
    after: torch.cuda.Event | None
    label: str
    admit: Callable[[], bool] | None
    ticket: Transfer = field(default_factory=Transfer)


Direction = Literal["d2h", "h2d"]
_queues: WeakValueDictionary[tuple[int, Direction], TransferQueue] = WeakValueDictionary()
_queues_lock = Lock()


def priority_transfers(
    device: torch.device,
    direction: Direction,
    completion: Callable[[], torch.cuda.Event | None] | None = None,
) -> ContextManager[None]:
    """Pause admission through a native copy or its async completion fence."""
    if not _queues or device.type != "cuda":
        return nullcontext()
    index = torch.cuda.current_device() if device.index is None else device.index
    with _queues_lock:
        queue = _queues.get((index, direction))
    return nullcontext() if queue is None else queue.priority(completion)


class TransferQueue:
    """One in-flight DMA per device and direction within a process."""

    @classmethod
    def for_device(cls, device: torch.device, direction: Direction) -> TransferQueue:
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
        self.pending: OrderedDict[Transfer, TransferRequest] = OrderedDict()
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

    def deferred_bytes(self) -> int:
        """Count queued destinations that the CUDA allocator cannot see yet."""
        with self.cv:
            return sum(job.src.nbytes for job in self.pending.values() if callable(job.dst))

    def submit(
        self,
        dst: torch.Tensor | Callable[[], torch.Tensor],
        src: torch.Tensor,
        after: torch.cuda.Event | None,
        label: str,
        *,
        admit: Callable[[], bool] | None = None,
    ) -> Transfer:
        if admit is not None and (self.direction != "d2h" or after is None):
            raise ValueError("Only a D2H save with a producer event can decline a transfer")
        request = TransferRequest(dst, src, after, label, admit)
        with self.cv:
            if self.error is not None:
                raise RuntimeError("Activation copy worker failed") from self.error
            self.pending[request.ticket] = request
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
        for ticket in self.pending:
            ticket.set_exception(exc)
        self.pending.clear()
        self.running = False
        self.cv.notify_all()

    def promote(self, ticket: Transfer) -> None:
        with self.cv:
            if ticket in self.pending:
                self.pending.move_to_end(ticket, last=False)
                self._priority_epoch += 1
                self.cv.notify_all()

    def reclaim_source(self, ticket: Transfer) -> torch.Tensor | None:
        """Recover the device source with its producer or DMA fence."""
        with self.cv:
            job = self.pending.get(ticket)
            if job is None or self.direction != "d2h" or job.after is None:
                return None
            if not ticket._in_flight:
                del self.pending[ticket]
                ticket.set_result(job.after)
            return job.src

    @contextmanager
    def priority(self, completion: Callable[[], torch.cuda.Event | None] | None = None) -> Iterator[None]:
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
                candidates = tuple(self.pending.values())
            fences = [e for e in fences if not e.query()]
            selected = None
            if not fences:
                selected = next((job for job in candidates if job.after is None or job.after.query()), None)
            del candidates
            # Allocation and the window query can both yield to a native request.
            # Check its epoch after both operations, outside any CUDA driver call.
            if selected is not None and callable(selected.dst):
                selected.dst = selected.dst()
            declined = selected is not None and selected.admit is not None and not selected.admit()
            with self.cv:
                self.fences.extend(fences)
                if selected is None:
                    self.cv.wait(timeout=0.0002)
                elif selected.ticket in self.pending:
                    if declined:
                        # The original source and producer fence remain valid.
                        assert selected.after is not None
                        del self.pending[selected.ticket]
                        selected.ticket.set_result(selected.after)
                    elif epoch == self._priority_epoch:
                        selected.ticket._in_flight = True
                        return selected
            del selected

    def _issue(self, job: TransferRequest) -> None:
        assert isinstance(job.dst, torch.Tensor)
        with torch.profiler.record_function(job.label):
            if job.src.is_cuda:
                job.src.record_stream(self.stream)
            job.dst.copy_(job.src, non_blocking=True)
            event = self.stream.record_event()
        with self.cv:
            del self.pending[job.ticket]
            job.ticket.set_result(event)
        # The consumer can enqueue a wait now. Hold both endpoints through DMA.
        while not event.query():
            sleep(0)
        job.ticket._in_flight = False

    def _run(self) -> None:
        try:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream), torch.no_grad():
                while (job := self._next_request()) is not None:
                    self._issue(job)
                    del job
        except Exception as exc:
            with self.cv:
                self._fail(exc)
