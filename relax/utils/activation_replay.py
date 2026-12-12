# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Optional result reuse inside a reentrant checkpoint.

Only deterministic, local operations with no side effects may opt in. Autograd
functions must call this *inside* forward and save their normal backward state
on both paths. The callback receives True when extra replay state is needed.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Callable

import torch


Values = tuple[torch.Tensor | None, ...]
Compute = Callable[[bool], Values]
Replay = Callable[[str, tuple, Compute, int], Values]
active_replay: ContextVar[Replay | None] = ContextVar("activation_replay", default=None)


def replay_or_run(name: str, signature: tuple, compute: Compute, *, required_bytes: int = 0) -> Values:
    replay = active_replay.get()
    if replay is None or torch.is_grad_enabled():
        return compute(False)
    return replay(name, signature, compute, required_bytes)
