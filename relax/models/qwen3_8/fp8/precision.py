# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tensorwise FP8 for Bridge attention projections with optional Qwen3.8
packing."""

from __future__ import annotations

import os
from argparse import Namespace
from collections import Counter
from typing import TYPE_CHECKING

from relax.utils.logging_utils import get_logger

from . import local_mtp_layer_count


if TYPE_CHECKING:
    from megatron.core.quantization.quant_config import RecipeConfig
    from megatron.core.transformer.transformer_config import TransformerConfig
    from torch.nn import Module


logger = get_logger(__name__)
_PROJECTIONS = ("in_proj", "out_proj", "linear_qkv", "linear_proj")


def _validate(args: Namespace, *, packed: bool = True) -> None:
    if packed and (
        not args.sequence_parallel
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
    if not args.bf16 or any(getattr(args, key, None) for key in conflicts) or "NVTE_BACKWARD_OVERRIDE" in os.environ:
        raise ValueError("Projection-only FP8 requires native BF16 storage and no conflicting TE precision or overlap")


def _attention_projections(modules: dict[str, Module]) -> dict[str, Module]:
    targets = {}
    for name, layer in modules.items():
        parts = name.split(".")
        if (
            len(parts) >= 4
            and parts[-2] == "self_attention"
            and parts[-1] in _PROJECTIONS
            and "layers" in parts
            and "vision_model" not in parts
            and ("decoder" in parts or "mtp_model_layer" in parts)
        ):
            targets[name] = layer
    return targets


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


def configure_projections(
    model: Module,
    args: Namespace,
    *,
    packed: bool = True,
    post_process: bool | None = None,
    projection_chunks: list[tuple[list[TransformerConfig], dict[str, Module]]] | None = None,
) -> dict[str, str]:
    """Select only decoder and optional MTP attention projections before
    wrapping."""
    _validate(args, packed=packed)

    import torch
    from megatron.core.quantization.utils import get_quant_config_or_none
    from transformer_engine import pytorch as te

    language = getattr(model, "language_model", model)
    layers = getattr(getattr(language, "decoder", None), "layers", None)
    if layers is None:
        raise ValueError("FP8 attention requires a Bridge language model with decoder.layers")
    vp_size = getattr(model.config, "virtual_pipeline_model_parallel_size", None) or 1
    if vp_size > 1 and projection_chunks is None:
        raise ValueError("FP8 attention requires a shared collection for virtual pipeline chunks")
    modules = dict(model.named_modules())
    targets = _attention_projections(modules)
    counts = Counter(name.rsplit(".", 1)[-1] for name in targets)
    configs = [model.config, language.config]
    linear_types = (te.Linear,) if packed else (te.Linear, te.LayerNormLinear)
    for name, layer in targets.items():
        if not isinstance(layer, linear_types) or not callable(getattr(layer, "finish_init", None)):
            raise TypeError(f"{name} requires a Megatron TE Linear with per-module precision support")
        if (
            layer.weight.dtype != torch.bfloat16
            or layer.weight.ndim != 2
            or any(s % 16 for s in layer.weight.shape)
            or layer.primary_weights_in_fp8
            or layer._fp8_workspaces
        ):
            raise ValueError(f"Expected an unused, 16-aligned BF16 projection at {name}")
        configs.append(layer.config)

    if packed:
        gdn = sum(layer.layer_number % 4 != 0 for layer in layers)
    else:
        gdn = 0
        for layer in layers:
            attention = getattr(layer, "self_attention", None)
            if hasattr(attention, "in_proj") and hasattr(attention, "out_proj"):
                gdn += 1
            elif not (hasattr(attention, "linear_qkv") and hasattr(attention, "linear_proj")):
                raise ValueError("Expected a complete GDN or QKV projection pair in each decoder layer")
    qkv = len(layers) - gdn + local_mtp_layer_count(args, language, post_process=post_process)
    expected = Counter(in_proj=gdn, out_proj=gdn, linear_qkv=qkv, linear_proj=qkv)
    if counts != expected:
        raise ValueError(f"Unexpected FP8 attention projection counts {counts}, expected {expected}")
    if any(getattr(config, "quant_recipe", None) is not None or getattr(config, "fp8", None) for config in configs):
        raise ValueError("Cannot override an existing quantization recipe")

    if getattr(args, "qwen38_fp8_mok", False):
        from .mok_binding import configure_mok

        configure_mok(model, args, post_process=post_process)
    if packed and targets:
        from .projection_join import install

        install(modules, targets)
    # VPP chunks share the provider config. Publishing a recipe earlier would change
    # construction of the next chunk. Bridge also re-resolves every local path before FSDP.
    chunks = projection_chunks if projection_chunks is not None else []
    chunks.append((configs, targets))
    if len(chunks) == vp_size:
        names = list(dict.fromkeys(name for _, chunk in chunks for name in chunk))
        if not names:
            chunks.clear()
            return {}
        recipe = _recipe(names)
        for chunk_configs, chunk in chunks:
            # The root recipe also enables first-microbatch resets of TE weight caches.
            for config in chunk_configs:
                config.quant_recipe = recipe
            for name, layer in chunk.items():
                layer.finish_init(get_quant_config_or_none(name, recipe))
        chunks.clear()
    logger.info("FP8 HYBRID attention projections on this stage: %s, packed=%s", dict(counts), packed)
    return dict.fromkeys(targets, "fp8_tensorwise_hybrid")
