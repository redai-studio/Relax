# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public train tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._train import (
        record_optimizer_result,
        record_samples,
        record_update,
        trace_log_probs,
        trace_model_train,
        trace_train_rank,
    )
else:
    from . import fallback as _fallback

    record_samples = record_optimizer_result = _fallback._noop
    trace_log_probs = trace_model_train = _fallback._decorator
    trace_train_rank = _fallback._identity
    record_update = _fallback._context


__all__ = [
    "trace_log_probs",
    "trace_train_rank",
    "trace_model_train",
    "record_update",
    "record_samples",
    "record_optimizer_result",
]
