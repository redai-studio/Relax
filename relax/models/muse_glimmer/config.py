# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax configuration extensions for Muse Glimmer (1.0 and 1.5)."""

from __future__ import annotations

from dataclasses import dataclass, field

from megatron.bridge.models.muse_glimmer.muse_glimmer_config import (
    MuseGlimmerModelConfig as _BaseMuseGlimmerModelConfig,
)
from megatron.bridge.models.muse_glimmer.muse_glimmer_config import (
    MuseGlimmerTransformerConfig,
)
from megatron.bridge.models.muse_glimmer.muse_glimmer_config import (
    MuseGlimmerVisionModelConfig as _BaseMuseGlimmerVisionModelConfig,
)


@dataclass
class MuseGlimmerVisionConfig(_BaseMuseGlimmerVisionModelConfig):
    """Vision config adding Muse Glimmer 1.5 fields while remaining 1.0-compatible."""

    use_ij_pos_encoding: bool = False
    video_compression_ratio: int = 1

    def __post_init__(self) -> None:
        ratio = int(self.video_compression_ratio)
        if ratio < 1:
            raise ValueError(f"video_compression_ratio must be >= 1, got {ratio}.")
        self.video_compression_ratio = ratio
        self.use_ij_pos_encoding = bool(self.use_ij_pos_encoding)


@dataclass(kw_only=True)
class MuseGlimmerModelConfig(_BaseMuseGlimmerModelConfig):
    """ModelConfig using Relax's 1.5-capable Muse Glimmer vision config."""

    vision: MuseGlimmerVisionConfig = field(default_factory=MuseGlimmerVisionConfig)


__all__ = [
    "MuseGlimmerTransformerConfig",
    "MuseGlimmerModelConfig",
    "MuseGlimmerVisionConfig",
]
