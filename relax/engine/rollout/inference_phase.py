# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Run workload scoring through the task's shared GPU coordinator."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from relax.engine.inference.phase_plans import (
    PHASE_GENERATE,
    placement_phase,
)
from relax.utils.async_utils import finish_before_cancellation


async def _switch(args: Any, phase: str) -> None:
    await finish_before_cancellation(args._inference_phase_coordinator.switch.remote(phase), f"switch-{phase}")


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
