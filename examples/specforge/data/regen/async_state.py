# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run the durable ledger on its own SQLite-owning thread."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, TypeVar

from examples.specforge.data.regen.state import RunState
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from typing_extensions import Self

    from examples.specforge.data.regen.config import GenerationConfig


logger = get_logger(__name__)
T = TypeVar("T")


async def finish_operation(future: asyncio.Future[T], *, propagate_cancel: bool = True) -> T:
    """Wait for owned I/O even when the caller is cancelled repeatedly."""
    cancelled = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
        except BaseException:
            break
    if cancelled and propagate_cancel:
        if not future.cancelled():
            future.exception()
        raise asyncio.CancelledError
    return future.result()


class AsyncRunState:
    def __init__(
        self,
        output_dir: Path,
        manifest: dict,
        *,
        resume: bool,
        rendered_path: Path | None = None,
        input_path: Path | None = None,
    ) -> None:
        self.output_dir = output_dir / "regen_state"
        self.rendered_path = rendered_path or self.output_dir / "rendered.jsonl"
        self._root = output_dir
        self._manifest = manifest
        self._resume = resume
        self._requested_rendered_path = rendered_path
        self._input_path = input_path
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="specforge-ledger")
        self._state: RunState | None = None
        self._open_future: asyncio.Future | None = None
        self._close_future: asyncio.Future | None = None
        self._closed = False

    def _submit(self, name: str, operation: Callable[[], T]) -> asyncio.Future[T]:
        queued = time.monotonic()

        def execute() -> T:
            started = time.monotonic()
            try:
                return operation()
            finally:
                elapsed = time.monotonic() - started
                queue_seconds = started - queued
                if elapsed >= 1 or queue_seconds >= 1:
                    logger.warning(
                        f"Slow regeneration ledger operation={name} "
                        f"queue_seconds={queue_seconds:.3f} elapsed_seconds={elapsed:.3f}"
                    )

        return asyncio.get_running_loop().run_in_executor(self._executor, execute)

    def _get_state(self) -> RunState:
        if self._state is None:
            raise RuntimeError("Regeneration ledger is not open")
        return self._state

    async def _call(self, name: str, operation: Callable[[], T]) -> T:
        if self._closed or self._close_future is not None:
            raise RuntimeError("Regeneration ledger is closing or closed")
        if self._open_future is None:
            raise RuntimeError("Regeneration ledger is not open")
        return await finish_operation(self._submit(name, operation))

    def _open(self) -> None:
        self._state = RunState(
            self._root,
            self._manifest,
            resume=self._resume,
            rendered_path=self._requested_rendered_path,
            input_path=self._input_path,
        )

    async def open(self) -> Self:
        if self._closed or self._close_future is not None:
            raise RuntimeError("Regeneration ledger is closing or closed")
        if self._open_future is None:
            self._open_future = self._submit("open", self._open)
        try:
            await finish_operation(self._open_future)
        except BaseException:
            # A cancelled constructor may already hold the file locks. Close on
            # the same thread before returning control to the caller.
            try:
                await finish_operation(asyncio.create_task(self.close()), propagate_cancel=False)
            except Exception:
                logger.exception("Failed to close regeneration ledger after opening failed")
            raise
        return self

    async def __aenter__(self) -> Self:
        return await self.open()

    async def __aexit__(self, exc_type: type[BaseException] | None, _exc: object, _tb: object) -> None:
        await self.close()

    def _close(self) -> None:
        if self._state is not None:
            try:
                self._state.close()
            finally:
                self._state = None

    async def close(self) -> None:
        if self._closed:
            return
        if self._close_future is None:
            # FIFO submission drains all earlier writes before releasing locks.
            self._close_future = self._submit("close", self._close)
        try:
            await finish_operation(self._close_future)
        finally:
            self._closed = True
            # The queue is drained, so joining does not wait for storage I/O.
            self._executor.shutdown(wait=True)

    async def import_sources(self, path: Path, config: GenerationConfig) -> None:
        await self._call("import_sources", lambda: self._get_state().import_sources(path, config))

    async def invalidate_report(self) -> None:
        await self._call("invalidate_report", lambda: (self.output_dir / "report.json").unlink(missing_ok=True))

    async def retry_errors(self) -> None:
        await self._call("retry_errors", lambda: self._get_state().retry_errors())

    async def has_pending(self) -> bool:
        return await self._call(
            "has_pending",
            lambda: (
                self._get_state().db.execute("SELECT 1 FROM events WHERE status='pending' LIMIT 1").fetchone()
                is not None
            ),
        )

    async def claim(self) -> tuple[str, dict] | None:
        return await self._call("claim", lambda: self._get_state().claim())

    async def attempted(self, event_id: str) -> None:
        await self._call("attempted", lambda: self._get_state().attempted(event_id))

    async def finish(
        self, event_id: str, status: str, *, result: dict | None = None, error: str | None = None
    ) -> None:
        await self._call("finish", lambda: self._get_state().finish(event_id, status, result=result, error=error))

    async def counts(self) -> dict[str, int]:
        return await self._call(
            "counts", lambda: dict(self._get_state().db.execute("SELECT status, COUNT(*) FROM events GROUP BY status"))
        )

    async def export(self) -> dict[str, Any]:
        return await self._call("export", lambda: self._get_state().export())
