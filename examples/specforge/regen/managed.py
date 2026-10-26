# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Async ownership boundary for the shared Ray/SGLang engine lifecycle."""

from __future__ import annotations

import asyncio
import math
import threading
from dataclasses import dataclass
from typing import Any

from examples.specforge.regen.config import GenerationConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class GenerationServerError(RuntimeError):
    """Infrastructure failure: leave unfinished events available for resume."""


@dataclass(frozen=True)
class ServerConfig:
    tp_size: int
    nnodes: int = 1
    ray_address: str = "local"
    startup_timeout: float = 1800
    shutdown_timeout: float = 30
    mem_fraction_static: float = 0.85
    chunked_prefill_size: int = 4096
    moe_runner_backend: str | None = None
    num_replicas: int = 1

    def __post_init__(self) -> None:
        if self.tp_size < 1 or self.nnodes < 1 or self.tp_size % self.nnodes:
            raise ValueError("tp_size must be positive and divisible by nnodes")
        if not 1 <= self.num_replicas <= 3333:
            raise ValueError("num_replicas must be between 1 and 3333 (bounded engine port range)")
        if not self.ray_address.strip() or (self.ray_address == "local" and self.nnodes != 1):
            raise ValueError("Multiple nodes require an explicit Ray cluster address")
        if not all(math.isfinite(v) and v > 0 for v in (self.startup_timeout, self.shutdown_timeout)):
            raise ValueError("Startup and shutdown timeouts must be finite and positive")
        if not 0 < self.mem_fraction_static < 1 or self.chunked_prefill_size < 1:
            raise ValueError("Invalid memory fraction or chunked prefill size")


async def finish_thread(task: asyncio.Task, *, propagate_cancel: bool = True) -> Any:
    """Retain ownership across repeated cancellation until a thread
    finishes."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
        except BaseException:
            break  # Retrieve the worker exception through task.result() below.
    if cancelled and propagate_cancel:
        if not task.cancelled():
            task.exception()  # Consume a concurrent worker failure.
        raise asyncio.CancelledError
    return task.result()


class ManagedGeneration:
    def __init__(self, generation: GenerationConfig, config: ServerConfig, concurrency: int) -> None:
        self.generation = generation
        self.config = config
        self.concurrency = concurrency
        self.cancel = threading.Event()
        self.manager = None

    async def __aenter__(self) -> ManagedGeneration:
        # Delay heavy optional imports and Ray initialization until the ledger
        # has been validated and there is actual generation work.
        from examples.specforge.regen.manager import RegenManager

        self.manager = RegenManager(self.generation, self.config, self.concurrency, self.cancel)
        startup = asyncio.create_task(asyncio.to_thread(self.manager.start))
        try:
            self.url = await asyncio.shield(startup)
            self.urls = self.manager.urls
            self.headers = self.manager.headers
            return self
        except BaseException:
            self.cancel.set()
            try:
                await finish_thread(startup, propagate_cancel=False)
            except BaseException:
                pass  # Preserve the original startup failure or cancellation.
            try:
                await finish_thread(asyncio.create_task(asyncio.to_thread(self.manager.close)), propagate_cancel=False)
            except Exception:
                logger.exception("Target cleanup failed after startup failure or cancellation")
            raise

    async def __aexit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.cancel.set()
        try:
            await finish_thread(asyncio.create_task(asyncio.to_thread(self.manager.close)))
        except Exception:
            if exc_type is None:
                raise
            logger.exception("Target cleanup failed while handling a generation failure")

    async def check_health(self) -> None:
        await finish_thread(asyncio.create_task(asyncio.to_thread(self.manager.check_health)))

    async def monitor(self) -> None:
        while True:
            await self.check_health()
            await asyncio.sleep(2)
