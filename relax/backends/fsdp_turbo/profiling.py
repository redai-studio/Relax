# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Drive the native Turbo profiler from Relax actor training steps."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

import torch.distributed as dist

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import ProfileConfig


logger = get_logger(__name__)


class TurboTrainProfiler:
    """Keep one native profile schedule per worker across actor calls."""

    def __init__(self, config: ProfileConfig) -> None:
        self.enabled = config.enabled
        self._config = config
        self._pending = self.enabled and (config.ranks is None or bool(config.ranks))
        self._context = ExitStack()
        self._profiler = None
        self._steps = 0
        self._end_step = None
        if self._pending and config.repeat:
            cycle = config.wait_steps + config.warmup_steps + config.active_steps
            self._end_step = config.skip_first + config.repeat * cycle

    def start_step(self) -> None:
        """Start profiling lazily, after the training process group exists."""
        if not self._pending:
            return

        from fsdp_turbo.training.profiler import create_profiler

        self._pending = False
        self._profiler = self._context.enter_context(create_profiler(self._config))
        if self._profiler is not None:
            rank = dist.get_rank(group=dist.group.WORLD) if dist.is_initialized() else 0
            logger.info("FSDPTurbo profiling enabled on global rank %d, output=%s", rank, self._config.output_dir)

    def finish_step(self, *, last_step: bool) -> None:
        """Advance once after each actor update."""
        if self._profiler is None:
            return
        if last_step:
            # Exiting flushes the final step without opening a new recording window.
            self.close()
            return
        self._profiler.step()
        self._steps += 1
        if self._steps == self._end_step:
            self.close()

    def close(self) -> None:
        """Flush active traces and disarm profiling for later actor calls."""
        self._pending = False
        self._profiler = None
        self._context.close()
