# Copyright (c) 2026 Relax Authors. All Rights Reserved.

__all__ = [
    "Gemma4DenseBridge",
]


def __getattr__(name: str):
    # Submodules like `attention` have no Megatron-Bridge dependency and are
    # imported by weight-update / CPU test paths without the full bridge tree.
    if name == "Gemma4DenseBridge":
        from relax.models.gemma4.gemma4_bridge import Gemma4DenseBridge

        return Gemma4DenseBridge
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
