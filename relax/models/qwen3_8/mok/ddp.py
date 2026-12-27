# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Qwen4 DDP retains BF16 parameters and reuses packed MoK weights within an update."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from argparse import Namespace

    from torch import Tensor
    from torch.nn import Module


logger = get_logger(__name__)


def _routed_forward(module: Module, x: Tensor, prob: Tensor, top: Tensor, *params: Tensor) -> Tensor:
    import torch

    from relax.backends.megatron.mok_nvfp4.runtime import RoutedNVFP4

    return RoutedNVFP4.apply(module, x, prob, top, torch.is_grad_enabled(), *params)


def configure(model: Module, args: Namespace) -> dict[str, str]:
    """Bind only language decoder and MTP projections and routed experts."""
    import torch
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    from relax.backends.megatron.fp8 import local_mtp_layer_count
    from relax.backends.megatron.fp8.precision import configure_projections

    from ..precision import install_fp8_packing, is_qwen4_moe

    language = getattr(model, "language_model", model)
    options = args.moe_megakernel_backend_config or {}
    if not (
        is_qwen4_moe(model)
        and torch.cuda.get_device_capability() == (10, 3)
        and args.moe_megakernel_backend == "mok"
        and options.get("shared_expert_mode") == "native"
        and args.use_distributed_optimizer
        and args.gradient_accumulation_fusion
        and args.tensor_model_parallel_size == args.pipeline_model_parallel_size == args.context_parallel_size == 1
        and args.expert_model_parallel_size == 8
        and args.moe_router_topk == 8
        and args.recompute_granularity == "full"
        and args.recompute_method == "uniform"
    ):
        raise ValueError(
            "Qwen4 MoK requires SM103, BF16 DDP, EP8, native shared experts and full uniform recomputation"
        )
    if (
        args.use_megatron_fsdp
        or getattr(args, "moe_enable_ultraep", False)
        or getattr(args, "fp8_target_modules", None)
    ):
        raise ValueError("DDP NVFP4 MoK is incompatible with MFSDP, UltraEP or separate FP8 targets")
    if args.custom_megatron_before_train_step_hook_path != f"{__name__}.before_step":
        raise ValueError("DDP NVFP4 MoK requires its before_step hook to refresh packed weights")
    depth = len(language.decoder.layers) + local_mtp_layer_count(args, language)
    routed = {}
    for name, module in model.named_modules():
        if isinstance(module, MoKMegakernel):
            if not (
                (module.hidden_size, module.intermediate_size, module.num_local_experts) == (2048, 512, 32)
                and module.swiglu_limit is None
                and module.situ_beta is None
                and not module.fsdp_bf16
                and module.ultra_ep is None
                and not module.native_single_grouped_weights
                and module._relax_routed_forward is None
                and all(p.dtype == torch.bfloat16 and p.requires_grad for p in module.autograd_routed_parameters)
            ):
                raise ValueError(f"Expected independent trainable Qwen4 BF16 expert matrices at {name}")
            routed[name] = module
    if len(routed) != depth or depth == 0:
        raise ValueError(f"Expected {depth} Qwen4 MoK blocks, found {len(routed)}")
    plan = configure_projections(model, args, install_packing=install_fp8_packing)
    for name, module in routed.items():
        module.ddp_nvfp4_compute = True
        module._relax_routed_forward = _routed_forward
        plan[name] = "nvfp4_mok"
    logger.info("Qwen4 enabled %d NVFP4 MoK blocks with FP8 HYBRID attention", depth)
    return plan


def before_step(
    args: Namespace, rollout_id: int, step_id: int, model: Any, optimizer: Any, opt_param_scheduler: Any
) -> Callable[[], None]:
    """Limit packed matrices to the microbatches of one optimizer update."""
    import torch

    from relax.backends.megatron.mok_nvfp4.runtime import GemmChecks

    modules = getattr(optimizer, "_qwen4_nvfp4_layers", None)
    if modules is None:
        modules = [m for chunk in model for m in chunk.modules() if getattr(m, "ddp_nvfp4_compute", False)]
        if not modules:
            raise RuntimeError("No DDP NVFP4 experts registered")
        optimizer._qwen4_nvfp4_layers = modules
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
        logger.info("Qwen4 NVFP4 verified %d layers with per-layer GEMMs %s", len(modules), calls)
        for module in modules:
            module._nvfp4_checks = None
    for module in modules:
        module._routed_weight_view_cache = None
        module._x_replay_stats = {"used_column": 0}

    def release() -> None:
        for module in modules:
            module._routed_weight_view_cache = None

    return release
