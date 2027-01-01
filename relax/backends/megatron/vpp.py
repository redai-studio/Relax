# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-update microbatch grouping for dynamic interleaved schedules."""

from typing import Any


def min_vp_group_size(config: Any, num_microbatches: int) -> int:
    """Return the shortest legal warmup group size, allowing a final group of at least PP."""
    pp_size = config.pipeline_model_parallel_size
    if num_microbatches < pp_size:
        raise ValueError(f"Interleaving requires at least {pp_size} microbatches, got {num_microbatches}")
    return next(
        g for g in range(pp_size, num_microbatches + 1) if num_microbatches % g == 0 or num_microbatches % g >= pp_size
    )


def set_min_vp_group(config: Any, num_microbatches: int) -> None:
    """Update ``microbatch_group_size_per_vp_stage`` when dynamic min-group scheduling is enabled."""
    if getattr(config, "relax_min_vp_group", False) is not True:
        return
    config.microbatch_group_size_per_vp_stage = min_vp_group_size(config, num_microbatches)
