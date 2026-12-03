# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType


@cache
def load_model_assets(model: str) -> ModuleType:
    """Read an offline checkpoint schema without running training bridge registration."""
    import relax

    path = Path(relax.__file__).parent / "models" / model / "assets.py"
    spec = spec_from_file_location(f"_relax_{model}_assets", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load checkpoint schema from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
