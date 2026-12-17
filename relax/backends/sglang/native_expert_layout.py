# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Read the native expert loader's actual ownership without reading weights."""

from __future__ import annotations

import hashlib
from typing import Any

import torch


def static_expert_layout():
    """Return the native loader and current expert ownership map.

    Supports both static trivial layouts and EPLB / redundant-expert layouts
    (`enable_eplb=True`, `ep_num_redundant_experts >= 0`, non-trivial
    `init_expert_location`). Elastic EP and waterfill rank-topology changes
    stay on native fallback.
    """
    try:
        from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.runtime_context import get_exec, get_parallel

        moe, parallel = get_exec().moe, get_parallel()
    except (ImportError, ValueError, RuntimeError):
        return None
    required = dict(
        elastic_ep_backend=None,
        ep_join_mode=None,
        enable_waterfill=False,
    )
    if any(not hasattr(moe, key) or getattr(moe, key) != value for key, value in required.items()):
        return None
    if parallel.elastic_ep_initial_size is not None or parallel.ep_join_rank_offset != 0:
        return None
    locations = get_global_expert_location_metadata()
    if bool(getattr(moe, "enable_eplb", False)) and locations is None:
        return None
    return FusedMoE, locations


def is_eplb_dynamic() -> bool:
    """Return True when SGLang EPLB can rebalance expert placement across
    steps."""
    try:
        from sglang.srt.runtime_context import get_exec

        return bool(getattr(get_exec().moe, "enable_eplb", False))
    except (ImportError, ValueError, RuntimeError):
        return False


def expert_location_fingerprint(locations: Any = None) -> str:
    """Fast (<0.05 ms) content digest of SGLang's current logical-to-physical
    expert placement map (`physical_to_logical_map`).

    Returns ``""`` when no global expert location metadata exists (dense models
    or non-EPLB unit test stubs).
    """
    if locations is None:
        try:
            from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

            locations = get_global_expert_location_metadata()
        except Exception:
            return ""
    if locations is None:
        return ""
    p2l = getattr(locations, "physical_to_logical_map_cpu", None)
    if p2l is None:
        p2l = getattr(locations, "physical_to_logical_map", None)
    if p2l is None:
        return ""
    cpu_t = p2l.detach().to("cpu", non_blocking=False).contiguous()
    h = hashlib.blake2b(digest_size=16)
    ep_size = int(getattr(locations, "ep_size", 1))
    h.update(f"ep={ep_size};shape={tuple(cpu_t.shape)};dtype={cpu_t.dtype};".encode())
    h.update(cpu_t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
