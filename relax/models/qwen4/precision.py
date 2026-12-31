# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Qwen4 MoE projection layouts and DDP routed-expert policy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from relax.backends.megatron.fp8 import local_mtp_layer_count
from relax.backends.megatron.fp8.precision import ProjectionLayout, configure_projections
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from argparse import Namespace

    from torch.nn import Module


logger = get_logger(__name__)
FP8_LAYOUT = ProjectionLayout(
    hidden_size=2048,
    tp_size=1,
    gdn=(8192, 4096, 32, 32),
    qsa=(2048, 2048, 256, 256),
    qsa_groups=2,
    reuse_qsa_output_proj_input=False,
)
NVFP4_STEP_HOOKS = (
    "relax.backends.megatron.mok_nvfp4.ddp.before_step",
    "relax.models.qwen3_8.mok.ddp.before_step",
)


def is_qwen4_moe(model: Module) -> bool:
    """Identify the language model even inside a multimodal Bridge wrapper."""
    config = getattr(getattr(model, "language_model", model), "config", None)
    return getattr(getattr(config, "hf_text_config", None), "model_type", None) == "qwen4_moe_text"


def install_fp8_packing(
    args: Namespace,
    layers: Sequence[Module],
    modules: dict[str, Module],
    targets: dict[str, Module],
) -> None:
    """Qwen4 DDP packs two local KV groups. MFSDP uses native TE projections."""
    FP8_LAYOUT.validate(args)
    if targets and not args.use_megatron_fsdp:
        from relax.backends.megatron.fp8.projection_join import install

        install(modules, targets, layout=FP8_LAYOUT)


def configure_nvfp4(model: Module, args: Namespace) -> dict[str, str]:
    """Bind only language decoder and MTP projections and routed experts."""
    import torch
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel

    from relax.backends.megatron.mok_nvfp4.ddp import routed_forward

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
    if getattr(args, "custom_megatron_before_train_step_hook_path", None) not in NVFP4_STEP_HOOKS:
        raise ValueError("DDP NVFP4 MoK requires its before_step hook to refresh packed weights")
    depth = len(language.decoder.layers) + local_mtp_layer_count(args, language)
    routed = {}
    for name, module in model.named_modules():
        if isinstance(module, MoKMegakernel):
            if not (
                (module.hidden_size, module.intermediate_size, module.num_local_experts)
                == (FP8_LAYOUT.hidden_size, 512, 32)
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
        module._relax_routed_forward = routed_forward
        plan[name] = "nvfp4_mok"
    logger.info("Qwen4 enabled %d NVFP4 MoK blocks with FP8 HYBRID attention", depth)
    return plan
