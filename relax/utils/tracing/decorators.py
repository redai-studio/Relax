# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public decorators tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._decorators import (
        trace_filter_function,
        trace_reward,
        trace_transfer,
    )
else:
    from . import fallback as _fallback

    trace_reward = trace_transfer = _fallback._decorator
    trace_filter_function = _fallback._identity


__all__ = [
    "trace_reward",
    "trace_filter_function",
    "trace_transfer",
]
