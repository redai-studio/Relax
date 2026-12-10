# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bound physical Harbor execution without changing logical Group semantics."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from pathlib import Path

from examples.claude_code_harbor.resource_release import ResourceReleaseGuard
from examples.claude_code_harbor.session_pool import SessionPool


def _report_startup(phase: str) -> None:
    """Publish the executor phase to this Session's startup watchdog."""
    if ready_path := os.environ.get("RELAX_AGENT_STARTUP_READY_PATH"):
        ready = Path(ready_path)
        temporary = ready.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "session_id": os.environ["RELAX_SESSION_ID"],
                    "nonce": os.environ["RELAX_AGENT_STARTUP_NONCE"],
                    "phase": phase,
                    "at_monotonic": time.monotonic(),
                }
            )
        )
        temporary.replace(ready)


async def main_async() -> None:
    pool = SessionPool.from_environment()
    if pool is None:
        from examples.claude_code_harbor.agent import main_async as run_agent

        await run_agent()
        return

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for value in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(value, stop.set)
    parent_pid = os.getppid()

    async def watch_parent() -> None:
        while os.getppid() == parent_pid:
            await asyncio.sleep(0.2)
        stop.set()

    watcher = asyncio.create_task(watch_parent(), name=f"harbor-pool-parent:{parent_pid}")
    previous: dict[str, str | None] = {}
    require_resource_release = os.environ.get("RELAX_REQUIRE_RESOURCE_RELEASE") == "1"
    entered_agent = False
    never_started_attempted = False

    def restore_environment() -> None:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def finish_never_started() -> None:
        nonlocal never_started_attempted
        if require_resource_release and not entered_agent and not never_started_attempted:
            never_started_attempted = True
            restore_environment()
            ResourceReleaseGuard().finish()

    try:
        _report_startup("queued")
        async with pool.acquire(
            os.environ["RELAX_SESSION_ID"], Path(os.environ["RELAX_SESSION_IO_DIR"]), stop
        ) as lease:
            try:
                if stop.is_set():
                    raise asyncio.CancelledError
                _report_startup("acquired")
                from examples.claude_code_harbor.agent import main_async as run_agent

                environment = lease.arm()
                previous = {key: os.environ.get(key) for key in environment}
                os.environ.update(environment)
                # The existing agent owns the trial, signal handling and physical stop.
                # It returns only after Harbor's cleanup path; the pool checks its proof.
                entered_agent = True
                await run_agent()
            finally:
                # Publish before lease.__aexit__ checks the receipt and returns
                # the slot; IPC may remove the proof directory after joining us.
                finish_never_started()
    finally:
        try:
            restore_environment()
            # An acquisition cancelled before yielding has no lease body.
            finish_never_started()
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
