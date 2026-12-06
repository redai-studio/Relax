# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run workload scoring through the task's shared GPU coordinator."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from relax.engine.inference.phase_plans import (
    PHASE_GENERATE,
    placement_phase,
)


async def _switch(args: Any, phase: str) -> None:
    task = asyncio.ensure_future(args._inference_phase_coordinator.switch.remote(phase))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


@asynccontextmanager
async def async_inference_phase(args: Any, phase: str) -> AsyncIterator[bool]:
    if placement_phase(args, phase) == PHASE_GENERATE:
        yield False
        return
    try:
        await _switch(args, phase)
    except asyncio.CancelledError:
        await _switch(args, PHASE_GENERATE)
        raise
    try:
        yield True
    finally:
        await _switch(args, PHASE_GENERATE)
