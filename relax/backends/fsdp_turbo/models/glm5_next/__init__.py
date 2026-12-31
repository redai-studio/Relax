# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GLM-5.3-Flash (glm5_next) FSDPTurbo SFT support package."""

from .adapter import (
    build_glm5_next_turbo,
    glm5_next_packed_token_nll,
    glm5_next_token_nll,
    is_glm5_next,
    normalize_glm5_next_layer_types,
    resolve_glm5_ce_chunk_rows,
)
from .kda import ensure_glm5_kda_backend
from .packing import install_glm5_next_packing
from .weights import load_glm5_next_shards, unwrap_local_and_global_slices


__all__ = [
    "build_glm5_next_turbo",
    "ensure_glm5_kda_backend",
    "glm5_next_packed_token_nll",
    "glm5_next_token_nll",
    "install_glm5_next_packing",
    "is_glm5_next",
    "load_glm5_next_shards",
    "normalize_glm5_next_layer_types",
    "resolve_glm5_ce_chunk_rows",
    "unwrap_local_and_global_slices",
]
