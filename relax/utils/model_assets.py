# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType


_MODELS_PATH = Path(__file__).resolve().parents[1] / "models"


@cache
def load_model_assets(model: str, module: str = "assets") -> ModuleType:
    """Load a model's checkpoint schema without importing the training bridges."""
    path = _MODELS_PATH / model / f"{module}.py"
    spec = spec_from_file_location(f"_relax_{model}_{module}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load checkpoint schema from {path}")
    metadata = module_from_spec(spec)
    spec.loader.exec_module(metadata)
    return metadata


@cache
def iter_model_assets() -> tuple[ModuleType, ...]:
    """Discover trusted model metadata shipped with Relax without importing training bridges."""
    return tuple(load_model_assets(path.parent.name) for path in sorted(_MODELS_PATH.glob("*/assets.py")))


def get_model_assets(model_type: str | None) -> ModuleType | None:
    """Look up a local model's optional adapters by its HF model type."""
    return next((assets for assets in iter_model_assets() if model_type in getattr(assets, "MODEL_TYPES", ())), None)
