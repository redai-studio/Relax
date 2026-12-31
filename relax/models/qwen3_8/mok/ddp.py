# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Compatibility imports for existing Qwen4 DDP recipes."""

from relax.backends.megatron.mok_nvfp4.ddp import before_step
from relax.models.qwen4.precision import configure_nvfp4 as configure


__all__ = ["before_step", "configure"]
