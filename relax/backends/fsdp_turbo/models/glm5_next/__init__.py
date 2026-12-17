# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GLM-5.3-Flash multimodal SFT adapter for FSDPTurbo."""

from .adapter import (
    build_glm5_next_optimizer_param_groups,
    build_glm5_next_turbo,
    ensure_glm5_kda_backend,
    glm5_next_grad_norm_breakdown,
    glm5_next_measure_update_probe,
    glm5_next_snapshot_update_probe,
    glm5_next_token_nll,
    is_glm5_next,
    is_glm5_next_audit_enabled,
    is_glm5_next_no_decay_param,
    normalize_glm5_next_layer_types,
    resolve_fsdp_turbo_optimizer_params,
    resolve_glm5_ce_chunk_rows,
)
from .weights import load_glm5_next_shards


__all__ = [
    "build_glm5_next_optimizer_param_groups",
    "build_glm5_next_turbo",
    "ensure_glm5_kda_backend",
    "glm5_next_grad_norm_breakdown",
    "glm5_next_measure_update_probe",
    "glm5_next_snapshot_update_probe",
    "glm5_next_token_nll",
    "is_glm5_next",
    "is_glm5_next_audit_enabled",
    "is_glm5_next_no_decay_param",
    "load_glm5_next_shards",
    "normalize_glm5_next_layer_types",
    "resolve_fsdp_turbo_optimizer_params",
    "resolve_glm5_ce_chunk_rows",
]
