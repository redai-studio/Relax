# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType


_MODELS_PATH = Path(__file__).resolve().parents[1] / "models"


@cache
def load_model_assets(model: str, module: str = "assets") -> ModuleType:
    """Load a model's checkpoint schema without importing the training
    bridges."""
    path = _MODELS_PATH / model / f"{module}.py"
    spec = spec_from_file_location(f"_relax_{model}_{module}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load checkpoint schema from {path}")
    metadata = module_from_spec(spec)
    spec.loader.exec_module(metadata)
    return metadata


@cache
def iter_model_assets() -> tuple[ModuleType, ...]:
    """Discover trusted model metadata shipped with Relax without importing
    training bridges."""
    return tuple(load_model_assets(path.parent.name) for path in sorted(_MODELS_PATH.glob("*/assets.py")))


def get_model_assets(model_type: str | None) -> ModuleType | None:
    """Look up a local model's optional adapters by its HF model type."""
    return next((assets for assets in iter_model_assets() if model_type in getattr(assets, "MODEL_TYPES", ())), None)


def checkpoint_base_requirements(*, exclude: ModuleType | None = None) -> dict[str, str]:
    """Collect DCP markers that require a different model's original frozen
    base."""
    return {
        marker: requirement
        for assets in iter_model_assets()
        if assets is not exclude
        for marker, requirement in getattr(assets, "CHECKPOINT_BASE_REQUIREMENTS", {}).items()
    }


def get_local_model_assets(model_path: str | None) -> tuple[ModuleType | None, dict]:
    """Resolve model-owned hooks from a local HF config before loading the
    model."""
    config_path = Path(model_path) / "config.json" if model_path else None
    if config_path is None or not config_path.is_file():
        return None, {}
    try:
        with config_path.open() as stream:
            config = json.load(stream)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, {}
    if not isinstance(config, dict):
        return None, {}
    return get_model_assets(config.get("model_type")), config
