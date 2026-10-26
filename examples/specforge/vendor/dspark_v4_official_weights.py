#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point for the relocated vendored weight helpers."""

import os
import runpy
import sys
from pathlib import Path


_script = Path(__file__).resolve().parents[1] / "train/vendor/dspark_v4_official_weights.py"
if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(_script), *sys.argv[1:]])
else:
    globals().update(runpy.run_path(str(_script), run_name=__name__))
