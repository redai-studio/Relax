# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Megatron parameter scopes for optimizer groups and FLOPs accounting."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist

from .weight_update.qwen_ple_filter import is_bridge_ple_table


if TYPE_CHECKING:
    from relax.utils.training.flops_counter import FlopsCounter


_VIT_PARAMETER_REGIONS = frozenset({"image_encoder", "vision_model", "vision_tower", "visual", "vit"})
_VISION_PROJECTION_REGIONS = frozenset({"merger", "multi_modal_projector", "projector", "projection"})


def vision_parameter_scope(name: str) -> Literal["tower", "projection"] | None:
    """Classify a wrapped parameter, including mergers nested inside the ViT decoder."""
    regions = name.split(".")
    for index, region in enumerate(regions):
        if region not in _VIT_PARAMETER_REGIONS:
            continue
        next_region = regions[index + 1] if index + 1 < len(regions) else None
        if next_region in _VISION_PROJECTION_REGIONS or "deepstack_merger_list" in regions:
            return "projection"
        return "tower"
    return None


def _freeze_state(frozen: int, trainable: int) -> bool | None:
    # A mixed or unobserved scope cannot be priced as a whole.
    if frozen == trainable:
        return None
    return bool(frozen)


def configure_qwen38_flops_counter(
    counter: "FlopsCounter", model: Sequence[torch.nn.Module], group: dist.ProcessGroup
) -> None:
    """Share the actual freeze policy with the last PP stage, which logs MFU.

    Scan all VPP chunks once after model construction. Neither the vision model
    nor the PLE layers need to reside on the rank that reports the metrics.
    """
    if getattr(counter.config, "model_type", None) not in ("qwen4_exp", "qwen4_moe"):
        return

    # Each row records the presence of frozen and trainable parameters, respectively.
    vision = {"tower": [0, 0], "projection": [0, 0]}
    ple_table, ple_projections = [0, 0], [0, 0]
    for chunk in model:
        for name, param in chunk.named_parameters():
            scope = vision_parameter_scope(name)
            if scope is not None:
                vision[scope][int(param.requires_grad)] = 1
            elif ".ple." in name or ".per_layer_embedding." in name:
                bucket = ple_table if is_bridge_ple_table(name) else ple_projections
                bucket[int(param.requires_grad)] = 1

    # All ranks participate, including those with only language layers.
    flags = torch.tensor(
        [vision["tower"], vision["projection"], ple_table, ple_projections], device="cpu", dtype=torch.int32
    )
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group)
    tower, projection, table, projections = flags.tolist()
    if any(tower) or any(projection):
        counter.vision_freeze_state = (_freeze_state(*tower), _freeze_state(*projection))
    # Only override the estimator for an observed Bridge table and its projections.
    # CPU-offloaded tables may be buffers rather than parameters.
    if any(table) and any(projections):
        counter.ple_freeze_state = (_freeze_state(*table), _freeze_state(*projections))
