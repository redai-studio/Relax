# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded, host-scheduled activation copies on one CUDA stream."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Thread
from typing import Callable, Iterator

import torch


class Transfer(Future[torch.cuda.Event]):
    """The future resolves only after the completion event has been
    recorded."""

    def query(self) -> bool:
        return self.done() and self.result().query()


@dataclass(eq=False)
class _Copy:
    dst: torch.Tensor
    src: torch.Tensor
    stride: int
    dependencies: tuple[torch.cuda.Event | Transfer, ...]
    label: str
    ticket: Transfer
    offset: int = 0


class TransferQueue:
    """Submit at most two chunks ahead in one direction, outside the training
    thread."""

    def __init__(self, stream: torch.cuda.Stream):
        self.stream = stream
        self.cv = Condition()
        self.pending: deque[_Copy] = deque()
        self.priority_depth = 0
        self.fences: list[torch.cuda.Event] = []
        self.running = False
        self.error: Exception | None = None

    def submit(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        chunk_bytes: int,
        dependencies: tuple[torch.cuda.Event | Transfer, ...],
        label: str,
    ) -> Transfer:
        ticket = Transfer()
        with self.cv:
            if self.error is not None:
                raise RuntimeError("Activation copy worker failed") from self.error
            self.pending.append(_Copy(dst, src, chunk_bytes // src.element_size(), dependencies, label, ticket))
            if not self.running:
                self.running = True
                Thread(target=self._run, name=f"activation-copy-{self.stream.device.index}", daemon=True).start()
            self.cv.notify_all()
        return ticket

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
                inflight: deque[torch.cuda.Event] = deque()
                while True:
                    with self.cv:
                        if not self.pending:
                            if not self.cv.wait_for(lambda: self.pending, timeout=0.5):
                                # Preserve the in-flight bound across worker retirement and restart.
                                if inflight and not inflight[-1].query():
                                    continue
                                self.running = False
                                return
                        while inflight and inflight[0].query():
                            inflight.popleft()
                        self.fences = [event for event in self.fences if not event.query()]
                        job = None
                        if not self.priority_depth and not self.fences and len(inflight) < 2:
                            job = next((j for j in self.pending if all(d.query() for d in j.dependencies)), None)
                        if job is None:
                            self.cv.wait(timeout=0.0002)
                            continue
                        # Reserve one slot. Native submissions never wait for the CUDA call or a DMA.
                        start = job.offset
                        end = min(start + job.stride, job.src.numel())
                    with torch.profiler.record_function(job.label):
                        job.dst[start:end].copy_(job.src[start:end], non_blocking=True)
                        event = self.stream.record_event()
                    inflight.append(event)
                    with self.cv:
                        job.offset = end
                        if end == job.src.numel():
                            self.pending.remove(job)
                            job.ticket.set_result(event)
                    del job
        except Exception as exc:
            with self.cv:
                self.error = exc
                for job in self.pending:
                    job.ticket.set_exception(exc)
                self.pending.clear()
                self.running = False
                self.cv.notify_all()
