# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Async ownership boundary for the shared Ray/SGLang engine lifecycle."""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING

from examples.specforge.config import GenerationServerError as GenerationServerError
from examples.specforge.data.regen.async_state import finish_operation
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from typing_extensions import Self

    from examples.specforge.config import ServerConfig
    from examples.specforge.data.regen.config import GenerationConfig


logger = get_logger(__name__)


class ManagedGeneration:
    def __init__(self, generation: GenerationConfig, config: ServerConfig, concurrency: int) -> None:
        self.generation = generation
        self.config = config
        self.concurrency = concurrency
        self.cancel = threading.Event()
        self.manager = None

    async def __aenter__(self) -> Self:
        # Delay heavy optional imports and Ray initialization until the ledger
        # has been validated and there is actual generation work.
        from examples.specforge.relax_adapter.target_pool import TargetEnginePool

        self.manager = TargetEnginePool(
            self.generation.target_model_path,
            self.generation.seed,
            self.config,
            self.concurrency,
            self.cancel,
            overrides={
                "context_length": self.generation.max_length,
                "trust_remote_code": self.generation.trust_remote_code,
                "moe_runner_backend": self.config.moe_runner_backend
                or ("marlin" if self.generation.profile == "deepseek-v4-dspark" else "auto"),
            },
        )
        startup = asyncio.create_task(asyncio.to_thread(self.manager.start))
        try:
            self.url = await asyncio.shield(startup)
            self.urls = self.manager.urls
            self.headers = self.manager.headers
            return self
        except BaseException:
            self.cancel.set()
            try:
                await finish_operation(startup, propagate_cancel=False)
            except BaseException:
                pass  # Preserve the original startup failure or cancellation.
            try:
                await finish_operation(
                    asyncio.create_task(asyncio.to_thread(self.manager.close)), propagate_cancel=False
                )
            except Exception:
                logger.exception("Target cleanup failed after startup failure or cancellation")
            raise

    async def __aexit__(self, exc_type: type[BaseException] | None, _exc: object, _tb: object) -> None:
        self.cancel.set()
        try:
            await finish_operation(asyncio.create_task(asyncio.to_thread(self.manager.close)))
        except Exception:
            if exc_type is None:
                raise
            logger.exception("Target cleanup failed while handling a generation failure")

    async def check_health(self) -> None:
        await finish_operation(asyncio.create_task(asyncio.to_thread(self.manager.check_health)))

    async def monitor(self) -> None:
        while True:
            await self.check_health()
            await asyncio.sleep(2)
