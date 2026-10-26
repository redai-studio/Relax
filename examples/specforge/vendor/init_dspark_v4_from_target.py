#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility CLI; use
examples/specforge/train/vendor/init_dspark_v4_from_target.py."""

import os
import sys
from pathlib import Path


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "train/vendor/init_dspark_v4_from_target.py"
    os.execv(sys.executable, [sys.executable, str(script), *sys.argv[1:]])
