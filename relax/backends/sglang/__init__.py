# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from importlib import import_module
from types import ModuleType

from relax.utils.model_assets import get_local_model_assets, iter_model_assets


def model_launch_adapters(*checkpoints: str) -> tuple[ModuleType, ...]:
    """Find adapters for the supplied checkpoints, or all registered adapters
    for CLI and environment setup."""
    if checkpoints:
        assets = (get_local_model_assets(path)[0] for path in dict.fromkeys(checkpoints))
    else:
        assets = iter_model_assets()
    modules = dict.fromkeys(getattr(asset, "SGLANG_LAUNCH_ADAPTER", None) for asset in assets)
    return tuple(import_module(module) for module in modules if module)
