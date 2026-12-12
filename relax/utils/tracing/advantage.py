# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public advantage tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._advantage import (
        record_cpu_advantage_results,
        record_custom_advantage_results,
        record_megatron_advantage_results,
    )
else:
    from . import fallback as _fallback

    record_megatron_advantage_results = record_cpu_advantage_results = record_custom_advantage_results = (
        _fallback._noop
    )


__all__ = [
    "record_megatron_advantage_results",
    "record_cpu_advantage_results",
    "record_custom_advantage_results",
]
