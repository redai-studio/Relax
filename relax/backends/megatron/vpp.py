# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-update microbatch grouping for dynamic interleaved schedules."""

from typing import Any


def set_min_vp_group(config: Any, num_microbatches: int) -> None:
    """Use the shortest legal warmup, allowing a final group of at least PP."""
    if getattr(config, "relax_min_vp_group", False) is not True:
        return
    pp_size = config.pipeline_model_parallel_size
    if num_microbatches < pp_size:
        raise ValueError(f"Interleaving requires at least {pp_size} microbatches, got {num_microbatches}")
    config.microbatch_group_size_per_vp_stage = next(
        g for g in range(pp_size, num_microbatches + 1) if num_microbatches % g == 0 or num_microbatches % g >= pp_size
    )
