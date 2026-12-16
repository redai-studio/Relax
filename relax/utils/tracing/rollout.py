# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public rollout tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._rollout import record_sample_mode, trace_rollout_sample
else:
    from . import fallback as _fallback

    trace_rollout_sample = _fallback._decorator
    record_sample_mode = _fallback._noop


__all__ = [
    "trace_rollout_sample",
    "record_sample_mode",
]
