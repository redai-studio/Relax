# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from Miles (RadixArk/miles, fa13e2ec), licensed under Apache-2.0.
# Copyright 2025-2026 RadixArk, Inc. Miles includes software developed from Slime,
# Copyright 2025 Zhipu AI, licensed under Apache-2.0.

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec

from .attention import MiMoV2SelfAttention, MiMoV2TEDotProductAttention


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Callable

    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer import ModuleSpec


def mimo_v2_layer_spec(config, vp_stage: int | None = None) -> ModuleSpec:
    spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True, vp_stage=vp_stage)
    for layer_spec in spec.layer_specs:
        layer_spec.submodules.self_attention.module = MiMoV2SelfAttention
        layer_spec.submodules.self_attention.submodules.core_attention = MiMoV2TEDotProductAttention
    return spec


@dataclass
class MiMoV2ModelProvider(GPTModelProvider):
    """GPT provider plus the MiMo-V2 attention fields; each layer is built from
    ``get_config_for_layer``."""

    transformer_layer_spec: ModuleSpec | Callable = field(default_factory=lambda: mimo_v2_layer_spec)
    # Makes TransformerBlock build each layer from get_config_for_layer.
    heterogeneous_block_specs: bool = True
    hybrid_attention_pattern: list[int] | None = None
    full_attn_num_query_groups: int = 4
    swa_num_query_groups: int = 8
    v_head_dim: int = 128
    attention_value_scale: float | None = None
    full_attention_sink: bool = False
    swa_attention_sink: bool = True

    hf_model_path: str | None = None
    vision_config: dict | None = None
    image_token_id: int | None = None
    enable_image_inputs: bool = False
    freeze_language_model: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False

    def configure_runtime(self, args: Namespace) -> None:
        self.enable_image_inputs = "image" in (getattr(args, "multimodal_keys", None) or {})
        if self.context_parallel_size > 1:
            if (self.tensor_model_parallel_size, self.context_parallel_size) not in ((2, 2), (2, 4), (2, 8), (8, 4)):
                raise ValueError("MiMo context parallelism requires TP=2 with CP=2, CP=4 or CP=8, or TP=8 with CP=4.")
            if (
                args.qkv_format != "thd"
                or args.allgather_cp
                or args.cp_partition_mode != "zigzag"
                or args.dynamic_context_parallel
                or self.cp_comm_type != "a2a"
            ):
                raise ValueError("MiMo context parallelism requires static zigzag THD packing with a2a communication.")
            if self.enable_image_inputs and not (self.freeze_vision_model and self.freeze_vision_projection):
                raise ValueError("MiMo context parallelism image SFT requires a frozen vision tower and projector.")
        # The model inserts image features into CP-local tokens. The generic VL
        # bridge instead takes unsplit tokens and shards them after embedding.
        args.mimo_local_image_cp = self.enable_image_inputs and self.context_parallel_size > 1
        args.is_vl_model = self.enable_image_inputs
        args.mimo_image_token_id = self.image_token_id
        if self.enable_image_inputs:
            if not self.hf_model_path or not self.vision_config or self.image_token_id is None:
                raise ValueError(
                    "MiMo image SFT requires a trusted HF checkpoint with its vision config and model code."
                )
            args.multimodal_input_key_map = {"image_grid_thw": "grid_thws"}
            # Insert image features before sequence parallelism partitions the embeddings.
            self.scatter_embedding_sequence_parallel = False

    def get_config_for_layer(self, layer_number: int) -> MiMoV2ModelProvider:
        """Shallow copy with the KV heads and attention sink of global layer
        ``layer_number`` (1-indexed)."""
        assert layer_number <= len(self.hybrid_attention_pattern), f"no attention pattern for layer {layer_number}"
        swa = self.hybrid_attention_pattern[layer_number - 1]
        config = copy.copy(self)
        config.num_query_groups = self.swa_num_query_groups if swa else self.full_attn_num_query_groups
        sink = self.swa_attention_sink if swa else self.full_attention_sink
        config.softmax_type = "learnable" if sink else "vanilla"
        return config

    def provide(self, pre_process=None, post_process=None, vp_stage=None) -> GPTModel:
        assert self.tensor_model_parallel_size <= min(self.full_attn_num_query_groups, self.swa_num_query_groups), (
            "MiMo-V2 needs TP <= the smallest per-layer KV head count"
        )
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        if self.enable_image_inputs:
            from .vision import MiMoV2ImageModel

            model.__class__ = MiMoV2ImageModel
            if self.freeze_language_model:
                model.requires_grad_(False)
            if model.pre_process:
                model.build_visual()
        return model
