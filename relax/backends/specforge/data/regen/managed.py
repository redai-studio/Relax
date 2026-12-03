# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Async ownership boundary for the shared Ray/SGLang engine lifecycle."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from relax.backends.specforge.data.regen.config import GenerationConfig
from relax.backends.specforge.schema import GenerationServerError as GenerationServerError
from relax.backends.specforge.schema import ServerConfig
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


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
        from relax.backends.specforge.data.regen.manager import RegenManager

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
