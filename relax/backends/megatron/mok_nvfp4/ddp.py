# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DDP reuses packed MoK weights within one optimizer update."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from argparse import Namespace

    from torch import Tensor
    from torch.nn import Module


logger = get_logger(__name__)


def routed_forward(module: Module, x: Tensor, prob: Tensor, top: Tensor, *params: Tensor) -> Tensor:
    import torch

    from .runtime import RoutedNVFP4

    return RoutedNVFP4.apply(module, x, prob, top, torch.is_grad_enabled(), *params)


def before_step(
    args: Namespace, rollout_id: int, step_id: int, model: Any, optimizer: Any, opt_param_scheduler: Any
) -> Callable[[], None]:
    """Limit packed matrices to the microbatches of one optimizer update."""
    import torch

    from .runtime import GemmChecks

    modules = getattr(optimizer, "_ddp_nvfp4_layers", None)
    if modules is None:
        modules = [m for chunk in model for m in chunk.modules() if getattr(m, "ddp_nvfp4_compute", False)]
        if not modules:
            raise RuntimeError("No DDP NVFP4 experts registered")
        optimizer._ddp_nvfp4_layers = modules
        side = torch.cuda.Stream()
        for module in modules:
            module._nvfp4_dx_stream = side
            module._nvfp4_checks = GemmChecks()
    elif modules[0]._nvfp4_checks is not None:
        calls = modules[0]._nvfp4_checks.calls
        micro = calls["fc1_wgrad"]
        if not micro or any(
            m._nvfp4_checks.calls != calls or m._x_replay_stats["used_column"] != micro for m in modules
        ):
            raise RuntimeError(f"Inconsistent packed MoK execution across layers: {calls}")
        logger.info("DDP NVFP4 verified %d layers with per-layer GEMMs %s", len(modules), calls)
        for module in modules:
            module._nvfp4_checks = None
    for module in modules:
        module._routed_weight_view_cache = None
        module._x_replay_stats = {"used_column": 0}

    def release() -> None:
        for module in modules:
            module._routed_weight_view_cache = None

    return release
