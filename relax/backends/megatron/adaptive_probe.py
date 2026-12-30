# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Runtime probes for PP1 activation offload."""

from __future__ import annotations

import gc
import time

import torch.distributed as dist

from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


_gc_start = 0
_long_gc = []


def _measure_gc(phase, info):
    global _gc_start
    if phase == "start":
        _gc_start = time.time_ns()
    elif _gc_start:
        elapsed_ms = (time.time_ns() - _gc_start) // 1_000_000
        if elapsed_ms >= 50:
            _long_gc.append((_gc_start // 1_000_000, elapsed_ms, info["generation"]))


def record_gc(step):
    if _measure_gc not in gc.callbacks:
        gc.callbacks.append(_measure_gc)
    elif _long_gc:
        logger.info(
            "GC_PAUSE rank=%s after_step=%s records=%s", dist.get_rank(group=dist.group.WORLD), step, list(_long_gc)
        )
        _long_gc.clear()


_previous_thresholds = None


def align_full_gc(step):
    """Run generation 2 at aligned step boundaries after calibration.

    Leave generations 0/1 alone.
    """
    global _previous_thresholds
    if step < 3 or (step - 3) % 2:
        return
    if _previous_thresholds is None:
        _previous_thresholds = gc.get_threshold()
        gc.set_threshold(*_previous_thresholds[:2], 1 << 30)
    try:
        dist.barrier(group=get_gloo_group())
        gc.collect(2)
    except BaseException:
        restore_gc()
        raise


def restore_gc():
    global _previous_thresholds
    if _previous_thresholds is not None:
        gc.set_threshold(*_previous_thresholds)
        _previous_thresholds = None
    if _measure_gc in gc.callbacks:
        gc.callbacks.remove(_measure_gc)
