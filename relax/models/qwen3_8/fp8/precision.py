# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tensorwise FP8 attention projections on a BF16 Qwen3.8 model."""

from __future__ import annotations

import os
from argparse import Namespace
from collections import Counter
from typing import TYPE_CHECKING

from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from megatron.core.quantization.quant_config import RecipeConfig
    from torch.nn import Module


logger = get_logger(__name__)
_PROJECTIONS = ("in_proj", "out_proj", "linear_qkv", "linear_proj")


def _validate(args: Namespace) -> None:
    if args.qwen38_fp8_projections is not True:
        raise ValueError("qwen38_fp8_projections must be a boolean")
    if (
        not args.bf16
        or not args.sequence_parallel
        or args.tensor_model_parallel_size != 2
        or args.context_parallel_size != 1
        or args.micro_batch_size != 1
        or args.hidden_size != 2560
    ):
        raise ValueError("Qwen3.8 packed FP8 projections require BF16, TP2 with sequence parallelism, CP1 and MBS 1")
    conflicts = (
        "fp8",
        "fp4",
        "fp8_param_gather",
        "fp4_param_gather",
        "te_precision_config_file",
        "use_transformer_engine_op_fuser",
        "first_last_layers_bf16",
        "tp_comm_overlap",
    )
    if any(getattr(args, key, None) for key in conflicts) or "NVTE_BACKWARD_OVERRIDE" in os.environ:
        raise ValueError("Projection-only FP8 requires native BF16 storage and no conflicting TE precision or overlap")


def _recipe(names: list[str]) -> RecipeConfig:
    from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig

    # Exact assembled paths let Bridge resolve the same policy when it finalizes the FSDP model.
    key = "qwen38_fp8_projection"
    return RecipeConfig(
        matchers=[GlobMatcher(name, key) for name in names],
        config_dict={
            key: {
                "transformer_engine_config_type": "TEQuantizationParams",
                "training_recipe": {
                    "fp8_quantization_recipe": "tensorwise",
                    "fp8_format": "hybrid",
                    "override_nonquantized_autocast": True,
                    "override_quantized_autocast": True,
                    "fp8_param": False,
                },
            }
        },
    )


def configure_projections(model: Module, args: Namespace) -> dict[str, str]:
    """Select only decoder and optional MTP attention projections before
    wrapping."""
    _validate(args)

    import torch
    from megatron.core.quantization.utils import get_quant_config_or_none
    from transformer_engine import pytorch as te

    from .projection_join import install

    language = getattr(model, "language_model", model)
    modules = dict(model.named_modules())
    targets = {}
    counts = Counter()
    configs = [model.config, language.config]
    for name, layer in modules.items():
        parts = name.split(".")
        if (
            len(parts) < 4
            or parts[-2] != "self_attention"
            or parts[-1] not in _PROJECTIONS
            or "layers" not in parts
            or "vision_model" in parts
            or not ("decoder" in parts or "mtp_model_layer" in parts)
        ):
            continue
        if not isinstance(layer, te.Linear) or not callable(getattr(layer, "finish_init", None)):
            raise TypeError(f"{name} requires a Megatron TE Linear with per-module precision support")
        if (
            layer.weight.dtype != torch.bfloat16
            or layer.weight.ndim != 2
            or any(s % 16 for s in layer.weight.shape)
            or layer.primary_weights_in_fp8
            or layer._fp8_workspaces
        ):
            raise ValueError(f"Expected an unused, 16-aligned BF16 projection at {name}")
        targets[name] = layer
        counts[parts[-1]] += 1
        configs.append(layer.config)

    numbers = [layer.layer_number for layer in language.decoder.layers]
    gdn = sum(number % 4 != 0 for number in numbers)
    qsa = len(numbers) - gdn
    if getattr(args, "enable_mtp_training", False):
        from megatron.core import parallel_state

        if parallel_state.is_pipeline_last_stage():
            qsa += args.mtp_num_layers
    expected = Counter(in_proj=gdn, out_proj=gdn, linear_qkv=qsa, linear_proj=qsa)
    if not targets or counts != expected:
        raise ValueError(f"Unexpected Qwen3.8 projection counts {counts}, expected {expected}")
    if any(getattr(config, "quant_recipe", None) is not None for config in configs):
        raise ValueError("Cannot override an existing quantization recipe")

    recipe = _recipe(list(targets))
    if getattr(args, "qwen38_fp8_mok", False):
        from .mok_binding import configure_mok

        configure_mok(model, args)
    install(modules, targets)
    # Megatron resets TE's first-microbatch flag only for a quantized config. Keep the
    # recipe on the root too, so optimizer updates invalidate the FP8 weight cache.
    for config in configs:
        config.quant_recipe = recipe
    for name, layer in targets.items():
        layer.finish_init(get_quant_config_or_none(name, recipe))
    logger.info("Qwen3.8 FP8 HYBRID attention projections on this stage: %s", dict(counts))
    return dict.fromkeys(targets, "fp8_tensorwise_hybrid")
