# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tensorwise FP8 for Megatron Bridge attention projections."""

from __future__ import annotations

import os
from argparse import Namespace
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from relax.utils.logging_utils import get_logger

from . import local_mtp_layer_count


if TYPE_CHECKING:
    from megatron.core.quantization.quant_config import RecipeConfig
    from megatron.core.transformer.transformer_config import TransformerConfig
    from torch.nn import Module


logger = get_logger(__name__)
_PROJECTIONS = ("in_proj", "out_proj", "linear_qkv", "linear_proj")


@dataclass(frozen=True)
class ProjectionLayout:
    """Per-rank widths. QSA stores a Q/gate/K/V tuple for each local KV group."""

    hidden_size: int
    tp_size: int
    gdn: tuple[int, int, int, int]
    qsa: tuple[int, int, int, int]
    qsa_groups: int
    reuse_qsa_output_proj_input: bool

    def validate(self, args: Namespace) -> None:
        if (
            args.tensor_model_parallel_size != self.tp_size
            or args.sequence_parallel != (self.tp_size > 1)
            or args.context_parallel_size != 1
            or args.micro_batch_size != 1
            or args.hidden_size != self.hidden_size
        ):
            raise ValueError(
                f"Packed FP8 requires hidden size {self.hidden_size}, TP{self.tp_size}, "
                f"sequence_parallel={self.tp_size > 1}, CP1 and MBS 1"
            )


def validate_projection_storage(args: Namespace) -> None:
    """Storage and TE options shared by the FP8 and mixed NVFP4 policies."""
    conflicts = (
        "fp8",
        "fp8_param_gather",
        "fp4_param_gather",
        "te_precision_config_file",
        "use_transformer_engine_op_fuser",
        "first_last_layers_bf16",
    )
    if not args.bf16 or any(getattr(args, key, None) for key in conflicts) or "NVTE_BACKWARD_OVERRIDE" in os.environ:
        raise ValueError("FP8 attention requires native BF16 storage and no conflicting TE precision overrides")


def is_attention_projection(name: str) -> bool:
    parts = name.split(".")
    return (
        len(parts) >= 4
        and parts[-2] == "self_attention"
        and parts[-1] in _PROJECTIONS
        and "layers" in parts
        and "vision_model" not in parts
        and ("decoder" in parts or "mtp_model_layer" in parts)
    )


def validate_projection(name: str, layer: Module) -> None:
    """Check the TE storage before assigning an FP8 recipe to a linear."""
    import torch
    from transformer_engine import pytorch as te

    if not isinstance(layer, (te.Linear, te.LayerNormLinear)) or not callable(getattr(layer, "finish_init", None)):
        raise TypeError(f"{name} requires a Megatron TE Linear with per-module precision support")
    weights = [p for n, p in layer.named_parameters(recurse=False) if n.startswith("weight") and p.ndim == 2]
    if (
        not weights
        or any(p.dtype != torch.bfloat16 or any(s % 16 for s in p.shape) for p in weights)
        or getattr(layer, "primary_weights_in_fp8", False)
        or getattr(layer, "_fp8_workspaces", None)
    ):
        raise ValueError(f"Expected an unused, 16-aligned BF16 projection at {name}")


def projection_config() -> dict[str, Any]:
    """Tensorwise HYBRID compute with BF16 parameter storage, including inside FP4 autocast."""
    return {
        "transformer_engine_config_type": "TEQuantizationParams",
        "training_recipe": {
            "fp8_quantization_recipe": "tensorwise",
            "fp8_format": "hybrid",
            "override_nonquantized_autocast": True,
            "override_quantized_autocast": True,
            "fp8_param": False,
            "fp4_param": False,
        },
    }


def _recipe(names: list[str]) -> RecipeConfig:
    from megatron.core.quantization.quant_config import GlobMatcher, RecipeConfig

    # Exact assembled paths let Bridge resolve the same policy when it finalizes the FSDP model.
    key = "fp8_projection"
    return RecipeConfig(
        matchers=[GlobMatcher(name, key) for name in names],
        config_dict={key: projection_config()},
    )


def configure_projections(
    model: Module,
    args: Namespace,
    *,
    install_packing: Callable[[Namespace, Sequence[Module], dict[str, Module], dict[str, Module]], None] | None = None,
    post_process: bool | None = None,
    projection_chunks: list[tuple[list[TransformerConfig], dict[str, Module]]] | None = None,
) -> dict[str, str]:
    """Select only decoder and optional MTP attention projections before
    wrapping."""
    validate_projection_storage(args)
    if getattr(args, "fp4", None) or getattr(args, "tp_comm_overlap", False):
        raise ValueError("Projection-only FP8 cannot be combined with global FP4 or TP overlap")

    from megatron.core.quantization.utils import get_quant_config_or_none

    language = getattr(model, "language_model", model)
    layers = getattr(getattr(language, "decoder", None), "layers", None)
    if layers is None:
        raise ValueError("FP8 attention requires a Bridge language model with decoder.layers")
    vp_size = getattr(model.config, "virtual_pipeline_model_parallel_size", None) or 1
    if vp_size > 1 and projection_chunks is None:
        raise ValueError("FP8 attention requires a shared collection for virtual pipeline chunks")
    modules = dict(model.named_modules())
    targets = {name: layer for name, layer in modules.items() if is_attention_projection(name)}
    counts = Counter(name.rsplit(".", 1)[-1] for name in targets)
    configs = [model.config, language.config]
    for name, layer in targets.items():
        validate_projection(name, layer)
        configs.append(layer.config)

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

    if install_packing is not None:
        install_packing(args, layers, modules, targets)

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
    logger.info(
        "FP8 HYBRID attention projections on this stage: %s, packed=%s", dict(counts), install_packing is not None
    )
    return dict.fromkeys(targets, "fp8_tensorwise_hybrid")
