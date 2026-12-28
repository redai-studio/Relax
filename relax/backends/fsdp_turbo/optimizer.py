# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Optimizer parameter grouping helpers for the FSDPTurbo backend."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def is_megatron_no_decay_param(name: str, unsharded_shape: Sequence[int]) -> bool:
    """Match Megatron standard weight-decay skipping on the unsharded
    parameter."""
    return len(unsharded_shape) == 1 or name.endswith(".bias")


def _lookup_unsharded_shape(
    name: str,
    param: torch.Tensor,
    unsharded_shapes: Mapping[str, tuple[int, ...]],
) -> tuple[tuple[int, ...], bool]:
    shape = unsharded_shapes.get(name)
    if shape is None and name.startswith("model."):
        shape = unsharded_shapes.get(name[len("model.") :])
    if shape is None:
        return tuple(param.shape), False
    return shape, True


def build_megatron_decay_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    unsharded_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build Megatron-aligned AdamW parameter groups for FSDPTurbo models.

    Uses original unsharded shapes so 1D parameters and ``*.bias`` skip weight
    decay (``weight_decay=0.0``), remaining trainable parameters receive
    ``weight_decay``, and frozen parameters are excluded from the optimizer.
    """
    inner = getattr(model, "model", model)
    resolved_shapes = (
        unsharded_shapes if unsharded_shapes is not None else getattr(inner, "_relax_unsharded_param_shapes", {})
    )
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    frozen_count = 0
    missing_shape_names: list[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            frozen_count += 1
            continue
        shape, matched = _lookup_unsharded_shape(name, param, resolved_shapes)
        if resolved_shapes and not matched:
            missing_shape_names.append(name)
        if is_megatron_no_decay_param(name, shape):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    if missing_shape_names:
        logger.warning(
            "[fsdp_turbo] %d trainable parameters missing from unsharded shape map (falling back to live shape): %s",
            len(missing_shape_names),
            missing_shape_names[:5],
        )

    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    stats = {
        "decay": len(decay_params),
        "no_decay": len(no_decay_params),
        "excluded_frozen": frozen_count,
    }
    return param_groups, stats
