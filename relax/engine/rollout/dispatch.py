# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission for native rollout requests during a planned pool change."""

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar


class RolloutDispatchGate:
    """Owned by the generation loop, including pause and resume calls."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._paused = False
        self._ready = asyncio.Event()
        self._ready.set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._in_flight = 0
        self.worker_abort_lock = asyncio.Lock()
        self._owns_worker_abort_lock = False

    def _refresh(self) -> None:
        if not self._paused and self._in_flight < self.capacity:
            self._ready.set()
        else:
            self._ready.clear()

    async def acquire(self, aborted: asyncio.Event | None) -> bool:
        while not self._ready.is_set():
            if aborted is None:
                await self._ready.wait()
                continue
            if aborted.is_set():
                return False
            waits = [asyncio.create_task(event.wait()) for event in (self._ready, aborted)]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in waits:
                    task.cancel()
                await asyncio.gather(*waits, return_exceptions=True)
        if aborted is not None and aborted.is_set():
            return False
        self._in_flight += 1
        self._idle.clear()
        self._refresh()
        return True

    def release(self) -> None:
        self._in_flight -= 1
        if self._in_flight == 0:
            self._idle.set()
        self._refresh()

    async def pause(self, timeout: float) -> None:
        self._paused = True
        self._refresh()
        await asyncio.wait_for(self._drain(), timeout)

    async def _drain(self) -> None:
        await self._idle.wait()
        if not self._owns_worker_abort_lock:
            await self.worker_abort_lock.acquire()
            self._owns_worker_abort_lock = True

    async def resume(self) -> None:
        if self._owns_worker_abort_lock:
            self._owns_worker_abort_lock = False
            self.worker_abort_lock.release()
        self._paused = False
        self._refresh()

    async def resize(self, capacity: int) -> None:
        self.capacity = capacity
        self._refresh()


rollout_dispatch_gate: ContextVar[RolloutDispatchGate | None] = ContextVar("rollout_dispatch_gate", default=None)
abort_rollout_workers: ContextVar[Callable[[], Awaitable[None]] | None] = ContextVar(
    "abort_rollout_workers", default=None
)
