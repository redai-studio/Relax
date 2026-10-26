# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility entry point; use examples.specforge.common.corpus."""

import sys

from examples.specforge.common import corpus as _implementation


sys.modules[__name__] = _implementation
