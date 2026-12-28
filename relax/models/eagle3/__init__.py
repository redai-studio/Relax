# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""EAGLE-3 draft model public API."""

from relax.models.eagle3.config import Eagle3DraftConfig, default_eagle3_aux_layer_ids
from relax.models.eagle3.loss import Eagle3TTTModel, left_shift_sequences
from relax.models.eagle3.model import Eagle3DraftModel


__all__ = [
    "Eagle3DraftConfig",
    "Eagle3DraftModel",
    "Eagle3TTTModel",
    "default_eagle3_aux_layer_ids",
    "left_shift_sequences",
]
