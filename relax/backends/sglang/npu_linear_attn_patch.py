# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Refresh Ascend NPU linear-attention ``_conv_weights_t`` caches on online
weight updates.

Problem
-------
SGLang's Ascend KDA and GDN backends (``AscendKDABackend._get_conv_weights_t``
and ``AscendGDNBackend._get_conv_weights_t``) lazily transpose and cast
``RadixLinearAttention.conv_weights`` on the first forward pass and stash the
result in ``layer._conv_weights_t``. Under ``--load-format dummy`` (used by
colocated RL rollouts), SGLang's startup/health prefill runs before the first
weight sync, freezing random dummy conv weights in ``layer._conv_weights_t``.
Models whose ``load_weights`` does not explicitly refresh ``_conv_weights_t``
(such as GLM-5.3-Flash / ``Glm5NextForConditionalGeneration``) then execute all
KDA layers with permanently stale conv weights across every rollout round.

Solution
--------
Wrap ``WeightUpdater.end_weight_update`` inside the SGLang scheduler subprocess
on NPU engines so every module carrying both ``conv_weights`` and
``_conv_weights_t`` refreshes its cached transposed tensor in place (preserving
storage addresses for captured graphs) immediately after each weight-update
session completes.
"""

from __future__ import annotations

from typing import Any

import torch

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_PATCH_MARKER = "_relax_npu_conv_cache_patched"


def refresh_npu_linear_attn_conv_cache(model: Any) -> int:
    """Refresh cached ``_conv_weights_t`` tensors on *model* in place.

    Returns the number of linear-attention modules refreshed.
    """
    if model is None or not hasattr(model, "modules"):
        return 0
    refreshed = 0
    with torch.no_grad():
        for module in model.modules():
            cached = getattr(module, "_conv_weights_t", None)
            conv_weights = getattr(module, "conv_weights", None)
            if not isinstance(cached, torch.Tensor) or not isinstance(conv_weights, torch.Tensor):
                continue
            if conv_weights.ndim != 2:
                continue
            transposed = (
                conv_weights.detach().transpose(0, 1).contiguous().to(dtype=cached.dtype, device=cached.device)
            )
            if cached.shape == transposed.shape:
                cached.copy_(transposed)
            else:
                module._conv_weights_t = transposed
            refreshed += 1
    return refreshed


def apply_patch() -> bool:
    """Wrap ``WeightUpdater.end_weight_update`` to refresh NPU conv caches.

    Must be called inside the SGLang scheduler subprocess before serving
    weight-update sessions. Idempotent across repeated calls.
    """
    try:
        from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    except ImportError:
        logger.debug("SGLang WeightUpdater unavailable; skipping NPU conv-weight cache refresh patch.")
        return False

    orig_end = getattr(WeightUpdater, "end_weight_update", None)
    if orig_end is None:
        return False
    if getattr(orig_end, _PATCH_MARKER, False):
        return True

    def _wrapped_end_weight_update(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_end(self, *args, **kwargs)
        refreshed = refresh_npu_linear_attn_conv_cache(self.get_model())
        if refreshed > 0:
            logger.info("Refreshed NPU linear-attention _conv_weights_t cache on %d layer(s).", refreshed)
        return result

    setattr(_wrapped_end_weight_update, _PATCH_MARKER, True)
    WeightUpdater.end_weight_update = _wrapped_end_weight_update
    logger.info("Installed NPU linear-attention _conv_weights_t refresh hook on WeightUpdater.end_weight_update.")
    return True
