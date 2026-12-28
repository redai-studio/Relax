# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Adapted from Miles (RadixArk/miles, fa13e2ec), licensed under Apache-2.0.
# Copyright 2025-2026 RadixArk, Inc. Miles includes software developed from Slime,
# Copyright 2025 Zhipu AI, licensed under Apache-2.0.

from __future__ import annotations

from typing import TYPE_CHECKING

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, ReplicatedMapping
from megatron.bridge.models.mimo_v2_flash.mimo_v2_flash_bridge import MiMoV2FlashBridge, MiMoV2FlashQKVMapping
from megatron.core.models.gpt.gpt_model import GPTModel

from .provider import MiMoV2ModelProvider


if TYPE_CHECKING:
    import torch


class MiMoV2QKVMapping(MiMoV2FlashQKVMapping):
    def _get_config(self, module: torch.nn.Module) -> MiMoV2ModelProvider:
        config = super()._get_config(module)
        # During a rollout push a PP rank can convert a remote layer using
        # another decoder layer's config. Use the resolved global HF name.
        layer = int(self.hf_param["q"].split(".")[2])
        return config.get_config_for_layer(layer + 1)


@MegatronModelBridge.register_bridge(
    source="MiMoV2ForCausalLM", target=GPTModel, provider=MiMoV2ModelProvider, model_type="mimo_v2"
)
class MiMoV2Bridge(MegatronModelBridge):
    """HF ``MiMoV2ForCausalLM`` (BF16, split q/k/v) <-> Megatron GPTModel with
    MiMo-V2 attention."""

    def provider_bridge(self, hf_pretrained) -> MiMoV2ModelProvider:
        hf = hf_pretrained.config
        if getattr(hf, "attention_projection_layout", "split") != "split" or getattr(hf, "quantization_config", None):
            raise ValueError("MiMo-V2 requires a BF16 checkpoint with separate q_proj, k_proj and v_proj weights.")
        for swa_key, full_key in (
            ("swa_num_attention_heads", "num_attention_heads"),
            ("swa_head_dim", "head_dim"),
            ("swa_v_head_dim", "v_head_dim"),
        ):
            assert getattr(hf, swa_key) == getattr(hf, full_key), f"{swa_key} must equal {full_key}"

        provider = super().provider_bridge(hf_pretrained)
        if getattr(hf_pretrained, "trust_remote_code", False):
            provider.hf_model_path = hf_pretrained.model_name_or_path
        vision = getattr(hf, "vision_config", None)
        provider.vision_config = vision.to_dict() if hasattr(vision, "to_dict") else vision
        provider.image_token_id = getattr(hf, "image_token_id", None)
        pattern = [int(p) for p in hf.hybrid_layer_pattern]
        provider.hybrid_attention_pattern = pattern
        # A SWA layer attends the query plus sliding_window_size previous keys, like SGLang's
        # RadixAttention (whose window excludes the query token), so rollout and training agree.
        provider.window_size = (hf.sliding_window_size, 0)
        provider.window_attn_skip_freq = pattern
        provider.rotary_base = hf.rope_theta
        provider.rotary_base_per_layer = [hf.swa_rope_theta if p else hf.rope_theta for p in pattern]
        provider.apply_rope_fusion = False
        provider.full_attn_num_query_groups = hf.num_key_value_heads
        provider.swa_num_query_groups = hf.swa_num_key_value_heads
        provider.num_query_groups = hf.num_key_value_heads
        provider.v_head_dim = hf.v_head_dim
        provider.attention_value_scale = hf.attention_value_scale
        provider.full_attention_sink = bool(hf.add_full_attention_sink_bias)
        provider.swa_attention_sink = bool(hf.add_swa_attention_sink_bias)

        provider.normalization = "RMSNorm"
        provider.layernorm_epsilon = hf.layernorm_epsilon
        provider.gated_linear_unit = True
        provider.add_bias_linear = False
        provider.position_embedding_type = "rope"
        provider.share_embeddings_and_output_weights = False
        # HF has no hidden dropout. TransformerConfig otherwise defaults to 0.1.
        provider.hidden_dropout = 0.0

        provider.moe_layer_freq = [int(f) for f in hf.moe_layer_freq]
        provider.moe_grouped_gemm = True
        provider.moe_token_dispatcher_type = "alltoall"
        provider.moe_router_enable_expert_bias = True
        provider.moe_router_bias_update_rate = 0.0
        provider.moe_router_load_balancing_type = "none"
        provider.moe_aux_loss_coeff = 0.0
        provider.moe_router_dtype = "fp32"
        if getattr(hf, "n_group", None) in (None, 1):
            provider.moe_router_num_groups = None
            provider.moe_router_group_topk = None
        provider.mtp_num_layers = None
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        # This provider disables MTP. Reuse the upstream backbone mappings only.
        backbone = [
            MiMoV2QKVMapping(mapping.megatron_param, **mapping.hf_param)
            if isinstance(mapping, MiMoV2FlashQKVMapping)
            else mapping
            for mapping in MiMoV2FlashBridge().mapping_registry()
            if not mapping.megatron_param.startswith("mtp.")
        ]
        return MegatronMappingRegistry(
            *backbone,
            ReplicatedMapping("visual.**", "visual.**"),
            AutoMapping(
                megatron_param="decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight",
                hf_param="model.layers.*.mlp.experts.*.down_proj.weight",
            ),
            GatedMLPMapping(
                megatron_param="decoder.layers.*.mlp.experts.local_experts.*.linear_fc1.weight",
                gate="model.layers.*.mlp.experts.*.gate_proj.weight",
                up="model.layers.*.mlp.experts.*.up_proj.weight",
            ),
        )
