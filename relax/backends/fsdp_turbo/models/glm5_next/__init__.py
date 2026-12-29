# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GLM-5.3-Flash (glm5_next) FSDPTurbo SFT and RL support package."""

from .adapter import (
    build_glm5_next_turbo,
    glm5_next_token_nll,
    is_glm5_next,
    normalize_glm5_next_layer_types,
    resolve_glm5_ce_chunk_rows,
)
from .kda import ensure_glm5_kda_backend
from .weights import (
    Glm5NextExportPart,
    Glm5NextExportSpec,
    build_glm5_next_weight_exporter,
    describe_glm5_next_export,
    export_glm5_next_weight,
    glm5_mla_pair_key,
    is_glm5_next_fp32_sync_param,
    load_glm5_next_shards,
    resolve_glm5_split_sizes,
    unwrap_local_and_global_slices,
)


__all__ = [
    "Glm5NextExportPart",
    "Glm5NextExportSpec",
    "build_glm5_next_turbo",
    "build_glm5_next_weight_exporter",
    "describe_glm5_next_export",
    "ensure_glm5_kda_backend",
    "export_glm5_next_weight",
    "glm5_mla_pair_key",
    "glm5_next_token_nll",
    "is_glm5_next",
    "is_glm5_next_fp32_sync_param",
    "load_glm5_next_shards",
    "normalize_glm5_next_layer_types",
    "resolve_glm5_ce_chunk_rows",
    "resolve_glm5_split_sizes",
    "unwrap_local_and_global_slices",
]
