# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point; use examples.specforge.train.workflow."""

import sys

from examples.specforge.train import workflow as _implementation


sys.modules[__name__] = _implementation
