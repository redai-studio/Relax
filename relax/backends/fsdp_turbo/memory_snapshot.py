# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Drive Turbo's allocator tracker once per complete Relax training step."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import MemorySnapshotConfig


logger = get_logger(__name__)


class TurboTrainMemorySnapshot:
    def __init__(self, config: MemorySnapshotConfig, output_dir: str) -> None:
        self._config = config
        self._output_dir = output_dir
        self._tracker = None
        self._active = False
        self._closed = False

    def start_step(self, step: int) -> None:
        """Use the absolute, zero-based rollout ID, including after resume."""
        if self._closed:
            return
        if self._config.end_step is not None and step > self._config.end_step:
            self.close()
            return
        if not (self._config.enable or self._config.mem_info or os.environ.get("OOM_SNAPSHOT_ENABLE")):
            return
        if self._tracker is None:
            from fsdp_turbo.training.memory_snapshot import build_memory_snapshot_tracker

            self._tracker = build_memory_snapshot_tracker(self._config, self._output_dir)
            self._tracker.micro_step = step
            self._tracker.on_train_begin()
            logger.info("[memory_snapshot] step unit=complete Relax train step; index=zero-based rollout_id")
        # Turbo names this counter micro_step. Only the outer actor update
        # drives it here: never advance it inside the accumulation loop.
        self._tracker.micro_step = step
        self._active = True
        self._tracker.on_step_start()

    def finish_step(self, step: int) -> None:
        if self._active:
            self._tracker.on_step_end(step)
            self._active = False

    def on_error(self, step: int, error: BaseException) -> None:
        if self._active:
            try:
                self._tracker.on_error(step, error)
            except Exception:
                logger.warning("Memory snapshot error handler failed", exc_info=True)

    def close(self) -> None:
        """Stop unbounded/unfinished recording without inventing an end
        dump."""
        self._closed = True
        self._active = False
        tracker = self._tracker
        if tracker is not None and tracker._history_state == "recording":
            # Turbo currently exposes no public close method. Reuse its own
            # backend-specific stop implementation rather than duplicating it.
            try:
                tracker._stop_memory_history()
                tracker._history_state = "stopped"
            except Exception:
                logger.warning("Stopping memory snapshot history failed", exc_info=True)
