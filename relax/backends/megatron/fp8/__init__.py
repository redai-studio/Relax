# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Module-level FP8 for Megatron Bridge attention projections and MoK routed
experts."""

from argparse import Namespace


def local_mtp_layer_count(args: Namespace, language: object | None = None, *, post_process: bool | None = None) -> int:
    """Count physical MTP layers on this pipeline stage."""
    if not getattr(args, "enable_mtp_training", False):
        return 0

    # An explicit pipeline layout may place MTP and the loss on different chunks.
    mtp_process = getattr(language, "mtp_process", post_process)
    if mtp_process is None:
        from megatron.core import parallel_state

        mtp_process = parallel_state.is_pipeline_last_stage()
    if not mtp_process:
        return 0
    depth = args.mtp_num_layers or 0
    return 1 if depth > 0 and getattr(args, "mtp_use_repeated_layer", False) else depth
