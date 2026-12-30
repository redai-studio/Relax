# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax support for Meta Muse Glimmer 1.0 and 1.5.

Keep top-level imports dependency-free so relax.models.muse_glimmer.sglang
can be loaded inside SGLang inference workers without Megatron installed.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MuseGlimmerBridge": (".bridge", "MuseGlimmerBridge"),
    "MuseGlimmerModelConfig": (".config", "MuseGlimmerModelConfig"),
    "MuseGlimmerTransformerConfig": (".config", "MuseGlimmerTransformerConfig"),
    "MuseGlimmerVisionConfig": (".config", "MuseGlimmerVisionConfig"),
    "estimate_muse_glimmer_flops": (".flops", "estimate_muse_glimmer_flops"),
    "MuseGlimmerModel": (".model", "MuseGlimmerModel"),
    "MuseGlimmerVisionModel": (".model", "MuseGlimmerVisionModel"),
    "MuseGlimmerModelProvider": (".provider", "MuseGlimmerModelProvider"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    return getattr(import_module(module_name, __name__), attr)
