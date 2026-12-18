# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.8 128K precision plan for BF16 MFSDP parameters and MoK NVFP4
computation."""

from __future__ import annotations

import ctypes
import os
from argparse import Namespace
from collections import Counter
from typing import TYPE_CHECKING

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from torch.nn import Module


def _validate(args: Namespace) -> None:
    policy = getattr(args, "qwen38_mixed_precision", None)
    expected = dict(attention_linear="fp8", shared_expert_linear="bf16", attention_qkv="bf16", indexer_qk="bf16")
    backend = getattr(args, "moe_megakernel_backend_config", None) or {}
    if (
        policy != expected
        or backend.get("shared_expert_mode") != "native"
        or getattr(args, "context_parallel_size", 1) != 1
        or getattr(args, "qsa_indexer_loss_coeff", 0) != 0
        or getattr(args, "recompute_granularity", None) != "full"
        or getattr(args, "recompute_method", None) != "uniform"
        or getattr(args, "recompute_num_layers", None) != 1
    ):
        raise ValueError(
            "MoK NVFP4 requires FP8 projections, native BF16 shared experts, a frozen BF16 indexer "
            "and one decoder layer per checkpoint on CP1"
        )
    if not (
        getattr(args, "use_megatron_fsdp", False)
        and getattr(args, "bf16", False)
        and getattr(args, "moe_megakernel_backend", None) == "mok"
        and backend.get("fsdp_nvfp4_compute") is True
        and getattr(args, "fp4", None) == "e2m1"
        and getattr(args, "fp4_recipe", None) == "nvfp4"
    ):
        raise ValueError("MoK NVFP4 requires MFSDP with BF16 storage and FP4 E2M1 computation")
    if (
        any(
            getattr(args, name, None)
            for name in (
                "fp8",
                "fp8_param_gather",
                "fp4_param_gather",
                "te_precision_config_file",
                "first_last_layers_bf16",
                "use_transformer_engine_op_fuser",
            )
        )
        or "NVTE_BACKWARD_OVERRIDE" in os.environ
    ):
        raise ValueError("Incompatible global precision, parameter storage or TE backward override")


def initialize(args: Namespace) -> None:
    """Validate the worker's native extension before building the train
    model."""
    import torch

    from relax.backends.megatron.fused_linear_ce import enable_mfsdp_persistent_head

    _validate(args)
    if torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("MoK NVFP4 direct output requires SM103")
    native = ctypes.CDLL(None)
    for layout in ("row", "column"):
        for action in ("begin", "end"):
            getattr(native, f"q38_nvfp4_{action}_{layout}_output")
    enable_mfsdp_persistent_head(args)


def _is_projection(name: str) -> bool:
    parts = name.split(".")
    return (
        ("decoder" in parts or "mtp_model_layer" in parts)
        and "layers" in parts
        and "vision_model" not in parts
        and parts[-2] == "self_attention"
        and parts[-1] in ("linear_qkv", "linear_proj", "in_proj", "out_proj")
    )


def configure(model: Module, args: Namespace) -> dict[str, str]:
    """Set each TE override once.

    MoK supplies the only NVFP4 matmuls.
    """
    _validate(args)

    import torch
    from megatron.core import parallel_state as ps
    from megatron.core.quantization.quant_config import MatchContext, QuantizationConfig
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
    from transformer_engine import pytorch as te

    from relax.backends.megatron.mok_nvfp4.runtime import RoutedNVFP4

    from . import checkpoint, projection_join

    mtp_layers = getattr(args, "mtp_num_layers", 0) or 0
    if mtp_layers not in (0, 1) or bool(mtp_layers) != bool(getattr(args, "enable_mtp_training", False)):
        raise ValueError("MoK supports the decoder and one optional training MTP layer")
    local_mtp = mtp_layers if ps.is_pipeline_last_stage() else 0
    mix_fp8 = local_mtp and os.environ.get("Q38_MTP_MIX_FP8") == "1"
    routed = []
    plan = {}
    pending = []
    projections = Counter()
    shared = Counter()
    for name, module in model.named_modules():
        if isinstance(module, MoKMegakernel):
            if not module.fsdp_nvfp4_compute:
                raise ValueError(f"MoK NVFP4 disabled at {name}")
            routed.append(module)
            continue
        if not isinstance(module, (te.Linear, te.LayerNormLinear, te.GroupedLinear)):
            continue
        config = {
            "transformer_engine_config_type": "TEQuantizationParams",
            "training_recipe": {},
            "evaluation_recipe": {},
        }
        mtp_mix = "mtp" in name.split(".") and name.endswith((".e_proj", ".h_proj"))
        if _is_projection(name) or (mtp_mix and mix_fp8):
            if not isinstance(module, (te.Linear, te.LayerNormLinear)):
                raise TypeError(f"Unsupported FP8 projection {name}")
            weights = [p for n, p in module.named_parameters(recurse=False) if n.startswith("weight") and p.ndim == 2]
            if not weights or any(p.dtype != torch.bfloat16 or any(s % 16 for s in p.shape) for p in weights):
                raise ValueError(f"{name} requires 16-aligned BF16 projection weights")
            if getattr(module, "primary_weights_in_fp8", False) or getattr(module, "_fp8_workspaces", {}):
                raise ValueError(f"Configure {name} before the first FP8 forward")
            config = {
                "transformer_engine_config_type": "TEQuantizationParams",
                "training_recipe": {
                    "fp8_quantization_recipe": "tensorwise",
                    "fp8_format": "hybrid",
                    "override_quantized_autocast": True,
                    "override_nonquantized_autocast": True,
                    "fp8_param": False,
                    "fp4_param": False,
                },
            }
            projections[name.split(".")[-1]] += 1
            plan[name] = "fp8_tensorwise_hybrid"
        else:
            if ".mlp.shared_experts." in name:
                shared[name.rsplit(".", 1)[1]] += 1
            plan[name] = "nvfp4_mok" if ".mlp.experts." in name else "bf16"
        pending.append(
            (
                module,
                QuantizationConfig(
                    config,
                    match_input=MatchContext(module_path=name, layer_number=None),
                    config_key="qwen38_mok_fp8_linear" if plan[name] == "fp8_tensorwise_hybrid" else "qwen38_bf16",
                ),
            )
        )
    decoder = getattr(model, "language_model", model).decoder
    numbers = tuple(layer.layer_number for layer in decoder.layers)
    layout = decoder.config.pipeline_model_parallel_layout
    first = layout.get_num_layers_to_build(pp_rank=0) if layout is not None else 24
    start, end = (1, first) if ps.is_pipeline_first_stage() else (first + 1, 48)
    if first not in (24, 25, 26, 27) or numbers != tuple(range(start, end + 1)):
        raise RuntimeError(f"Unexpected Qwen3.8 PP2 decoder layers {numbers}, expected {start} through {end}")
    local_layers = len(numbers) + local_mtp
    if len(routed) != local_layers or shared != dict(linear_fc1=local_layers, linear_fc2=local_layers):
        raise RuntimeError(f"Expected {local_layers} native shared and routed MoK layers, got {shared}, {len(routed)}")
    gdn = sum(number % 4 != 0 for number in numbers)
    qsa = local_layers - gdn
    expected = dict(in_proj=gdn, out_proj=gdn, linear_qkv=qsa, linear_proj=qsa)
    if mix_fp8:
        expected.update(e_proj=1, h_proj=1)
    if projections != expected:
        raise RuntimeError(f"Unexpected TP2/PP2 FP8 projection plan {projections}, expected {expected}")
    for module, config in pending:
        module.finish_init(config)
    for module in routed:
        module._nvfp4_routed_forward = RoutedNVFP4.apply
    checkpoint.install(model, args, local_mtp)
    projection_join.install(model, plan, numbers, expected)
    get_logger(__name__).info(
        "MoK NVFP4 layers=%d, FP8 HYBRID projections=%s, BF16 shared=%s", len(routed), projections, shared
    )
    return plan
