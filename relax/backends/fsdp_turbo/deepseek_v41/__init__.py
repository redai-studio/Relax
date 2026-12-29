# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DeepSeek V4.1 Flash for FSDPTurbo."""

from .adapter import (
    PAD_MULTIPLE,
    build_model,
    forward_nll,
    forward_policy_log_probs,
    install_policy_replay,
    model_options,
)
from .weights import load_weights


__all__ = [
    "PAD_MULTIPLE",
    "build_model",
    "forward_nll",
    "forward_policy_log_probs",
    "install_policy_replay",
    "load_weights",
    "model_options",
]
