# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Locate installed SGLang source without importing its GPU kernels."""

import importlib.util
from pathlib import Path

import pytest


def sglang_source_path(relative: str) -> Path:
    spec = importlib.util.find_spec("sglang")
    if spec is None:
        pytest.skip("Requires installed SGLang")
    path = Path(spec.origin).parent / relative
    if not path.exists():
        pytest.skip(f"Requires a SGLang version with {relative}")
    return path
