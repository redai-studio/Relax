# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen3.8 128K precision plan for BF16 MFSDP parameters and MoK NVFP4
computation."""

from __future__ import annotations

import ctypes
import os
from argparse import Namespace
from collections import Counter
from typing import TYPE_CHECKING, Any

from relax.backends.megatron.fp8.precision import (
    is_attention_projection,
    projection_config,
    validate_projection,
    validate_projection_storage,
)
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from torch.nn import Module


MOK_TOPOLOGY = dict(TP=2, PP=2, CP=1, EP=8, EDP=2, DP=8)


def _validate(args: Namespace) -> None:
    if hasattr(args, "qwen38_mixed_precision"):
        raise ValueError("Remove qwen38_mixed_precision. MoK NVFP4 selects the precision of each module directly.")
    backend = getattr(args, "moe_megakernel_backend_config", None) or {}
    if (
        backend.get("shared_expert_mode") != "native"
        or getattr(args, "context_parallel_size", 1) != MOK_TOPOLOGY["CP"]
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
    validate_projection_storage(args)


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


class ProjectionStats:
    def __init__(self, decoder_numbers: tuple[int, ...]) -> None:
        self.decoder_numbers = decoder_numbers
        self.gdn_indices = tuple(i for i, number in enumerate(decoder_numbers) if number % 4 != 0)
        self.attached = Counter()
        self.completed = Counter()
        self.split_gemms = Counter()
        self.mtp_calls = Counter()

    def observe_mtp(self, name: str, layer: Any) -> None:
        """Count TE's actual execution mode, independent of the requested
        recipe."""

        def record(module: Any, inputs: tuple, output: Any) -> None:
            if not module.training:
                return
            mode = "fp8" if module.fp8 else "bf16"
            self.mtp_calls[f"{name}.{mode}"] += 1

        layer.register_forward_hook(record)

    def take_counts(self) -> dict:
        report = dict(attached=dict(self.attached), completed=dict(self.completed), split_gemms=dict(self.split_gemms))
        report["mtp_calls"] = dict(self.mtp_calls)
        self.mtp_calls.clear()
        self.completed.clear()
        self.split_gemms.clear()
        return report


def configure(model: Module, args: Namespace) -> dict[str, str]:
    """Set each TE override once.

    MoK supplies the only NVFP4 matmuls.
    """
    _validate(args)

    from megatron.core import parallel_state as ps
    from megatron.core.quantization.quant_config import MatchContext, QuantizationConfig
    from megatron.core.transformer.moe.megakernel.mok.backend import MoKMegakernel
    from transformer_engine import pytorch as te

    from relax.backends.megatron.fp8.projection_join import install
    from relax.backends.megatron.mok_nvfp4.runtime import RoutedNVFP4

    from ..precision import fp8_layout
    from . import checkpoint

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
    modules = dict(model.named_modules())
    targets = {}
    mtp_projections = []
    projection_layout = fp8_layout()
    expert_shape = (64, projection_layout.hidden_size, 640)
    for name, module in modules.items():
        if isinstance(module, MoKMegakernel):
            if not module.fsdp_nvfp4_compute:
                raise ValueError(f"MoK NVFP4 disabled at {name}")
            if (module.num_local_experts, module.hidden_size, module.intermediate_size) != expert_shape:
                raise ValueError(
                    f"Qwen3.8 MoK requires local experts, hidden and intermediate sizes {expert_shape} at {name}"
                )
            routed.append(module)
            continue
        if not isinstance(module, (te.Linear, te.LayerNormLinear, te.GroupedLinear)):
            continue
        key = name.rsplit(".", 1)[-1]
        is_mtp = "mtp" in name.split(".")
        if is_mtp and key in ("linear_qkv", "linear_proj", "e_proj", "h_proj"):
            mtp_projections.append((key, module))
        if is_attention_projection(name) or (is_mtp and mix_fp8 and key in ("e_proj", "h_proj")):
            validate_projection(name, module)
            config = projection_config()
            targets[name] = module
            projections[key] += 1
            plan[name] = "fp8_tensorwise_hybrid"
        else:
            config = {
                "transformer_engine_config_type": "TEQuantizationParams",
                "training_recipe": {},
                "evaluation_recipe": {},
            }
            if ".mlp.shared_experts." in name:
                shared[key] += 1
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
        module._relax_routed_forward = RoutedNVFP4.apply
    checkpoint.install(model, args, local_mtp)
    stats = ProjectionStats(numbers)
    for key, layer in mtp_projections:
        stats.observe_mtp(key, layer)
    for name, layer in targets.items():
        parent, key = name.rsplit(".", 1)
        if key in ("linear_proj", "in_proj", "linear_qkv"):
            stats.attached[key] += 1
        if key in ("in_proj", "linear_qkv"):
            modules[parent]._q38_projection_stats = stats
            if os.environ.get("Q38_TE_FP8_CACHE_X") == "1":
                layer.save_original_input = False
    install(modules, targets, layout=projection_layout, allow_layer_norm_linear=True, stats=stats)
    get_logger(__name__).info(
        "MoK NVFP4 layers=%d, FP8 HYBRID projections=%s, BF16 shared=%s", len(routed), projections, shared
    )
    return plan
