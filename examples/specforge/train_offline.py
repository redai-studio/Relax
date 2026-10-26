# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point; use examples.specforge.train.cli."""

import sys

from examples.specforge.train import cli as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
