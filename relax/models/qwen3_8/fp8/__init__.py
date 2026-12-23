# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Qwen3.8 FP8 attention projections and routed experts."""

from argparse import Namespace


def local_mtp_layer_count(args: Namespace, *, post_process: bool | None = None) -> int:
    """Count physical MTP layers on this pipeline stage."""
    if not getattr(args, "enable_mtp_training", False):
        return 0

    if post_process is None:
        from megatron.core import parallel_state

        post_process = parallel_state.is_pipeline_last_stage()
    if not post_process:
        return 0
    depth = args.mtp_num_layers or 0
    return 1 if depth > 0 and getattr(args, "mtp_use_repeated_layer", False) else depth
