# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public agentic tracing adapters, optional when RL Lens is unavailable."""

from . import _SDK_AVAILABLE


if _SDK_AVAILABLE:
    from ._agentic import (
        SessionTrace,
    )
else:
    from . import fallback as _fallback

    SessionTrace = _fallback.SessionTrace


__all__ = [
    "SessionTrace",
]
