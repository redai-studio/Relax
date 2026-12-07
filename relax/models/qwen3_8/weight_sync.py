# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compatibility exports for the shared frozen PLE eligibility check."""

from relax.backends.megatron.weight_update.ple_filter import PLE_TABLE_PATTERN, frozen_ple_skip_pattern


__all__ = ["PLE_TABLE_PATTERN", "frozen_ple_skip_pattern"]
