# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Service initialization tracing, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._service import trace_service_init
else:
    from .fallback import _identity as trace_service_init


__all__ = ["trace_service_init"]
