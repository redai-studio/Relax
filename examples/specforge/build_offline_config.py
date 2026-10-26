# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point; use
examples.specforge.train.build_offline_config."""

import sys

from examples.specforge.train import build_offline_config as _implementation


if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
