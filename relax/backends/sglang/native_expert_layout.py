# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Read the native expert loader's actual ownership without reading weights."""


def static_expert_layout():
    """Return the native loader and ownership map when they stay fixed across
    updates."""
    try:
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.runtime_context import get_exec, get_parallel
    except ImportError:
        return None

    moe, parallel = get_exec().moe, get_parallel()
    required = dict(
        enable_eplb=False,
        ep_num_redundant_experts=0,
        init_expert_location="trivial",
        elastic_ep_backend=None,
        ep_join_mode=None,
        enable_waterfill=False,
    )
    if any(not hasattr(moe, key) or getattr(moe, key) != value for key, value in required.items()):
        return None
    if parallel.elastic_ep_initial_size is not None or parallel.ep_join_rank_offset != 0:
        return None
    return FusedMoE, get_global_expert_location_metadata()
