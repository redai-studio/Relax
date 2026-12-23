# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared Qwen blockwise policy for TE projections and their HF exports."""

import re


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


def is_routed_blockwise_fp8(config: dict) -> bool:
    return (
        config.get("routed_experts_only") is True
        and config.get("quant_method") == "fp8"
        and config.get("fmt", "e4m3") == "e4m3"
        and config.get("activation_scheme") == "dynamic"
        and config.get("weight_block_size") == [128, 128]
        and config.get("scale_fmt") is None
    )
