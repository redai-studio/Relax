# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared Qwen blockwise policy for TE projections and their HF exports."""

import re
from functools import lru_cache


_DECODER_LAYER = r"(?:module\.)*(?:language_model\.)?decoder\.layers\.\d+"
ROUTED_EXPERT_TENSOR = re.compile(
    r"model\.(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate|up|down)_proj\.(weight|weight_scale_inv)"
)


def is_decoder_layer(name: str) -> bool:
    return re.match(_DECODER_LAYER + r"(?:\.|$)", name) is not None


def is_routed_expert_projection(name: str) -> bool:
    return (
        re.fullmatch(
            _DECODER_LAYER + r"\.(?:inner_layer\.)?mlp\.experts\.linear_fc[12]",
            name,
        )
        is not None
    )


@lru_cache
def _ignores_routed_expert(name: str) -> bool:
    # SGLang matches dotted paths in either model namespace, including children of a fused MoE.
    path = name.rstrip(".").removeprefix("model.").removesuffix(".weight")
    path = ".".join("0" if part.isdecimal() else part for part in path.split("."))
    for prefix in ("model.layers.0.mlp.experts", "model.language_model.layers.0.mlp.experts"):
        if f".{path}." in f".{prefix}." or f".{prefix}." in f".model.{path}.":
            return True
        for proj in ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "w13", "w2"):
            if f".{path}." in f".{prefix}.0.{proj}." or f".{path}." in f".{prefix}.{proj}.":
                return True
    return False


def validate_routed_blockwise_fp8_ignore_list(config: dict, hf_name: str | None = None) -> None:
    tensor_path = f".{hf_name}." if hf_name else ""
    for key in ("ignored_layers", "modules_to_not_convert"):
        for name in config.get(key) or ():
            # SGLang's Fp8Config also expands an empty entry to "model.".
            if not name or _ignores_routed_expert(name) or f".{name.rstrip('.')}." in tensor_path:
                raise ValueError(f"routed_experts_only conflicts with {key} entry {name!r}")


def is_routed_blockwise_fp8(config: dict) -> bool:
    return (
        config.get("routed_experts_only") is True
        and config.get("quant_method") == "fp8"
        and config.get("fmt", "e4m3") == "e4m3"
        and config.get("activation_scheme") == "dynamic"
        and config.get("weight_block_size") == [128, 128]
        and config.get("scale_fmt") is None
    )
