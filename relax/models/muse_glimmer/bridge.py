# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax Megatron-Bridge registration for Muse Glimmer 1.0 and 1.5."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.muse_glimmer.muse_glimmer_bridge import MuseGlimmerBridge as _BaseMuseGlimmerBridge

from .config import MuseGlimmerModelConfig, MuseGlimmerVisionConfig
from .model import MuseGlimmerModel
from .provider import MuseGlimmerModelProvider


if TYPE_CHECKING:
    from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
    from transformers import PretrainedConfig


@MegatronModelBridge.register_bridge(
    source="MuseGlimmerForConditionalGeneration",
    target=MuseGlimmerModel,
    provider=MuseGlimmerModelProvider,
    model_type="muse_glimmer",
)
class MuseGlimmerBridge(_BaseMuseGlimmerBridge):
    """Muse Glimmer bridge supporting both 1.0 and 1.5 plus Relax's provider API."""

    MODEL_CONFIG_CLASS = MuseGlimmerModelConfig
    PROVIDER_CLASS = MuseGlimmerModelProvider
    USE_MODEL_CONFIG_FOR_CONVERSION = True

    def hf_config_to_model_config(self, hf_config: PretrainedConfig) -> MuseGlimmerModelConfig:
        base_config = super().hf_config_to_model_config(hf_config)
        vision_cfg = getattr(hf_config, "vision_config", None)
        use_ij = bool(getattr(vision_cfg, "use_ij_pos_encoding", False))
        video_ratio = int(getattr(vision_cfg, "video_compression_ratio", 1))
        vision = MuseGlimmerVisionConfig(
            hidden_size=base_config.vision.hidden_size,
            intermediate_size=base_config.vision.intermediate_size,
            num_hidden_layers=base_config.vision.num_hidden_layers,
            num_attention_heads=base_config.vision.num_attention_heads,
            patch_size=base_config.vision.patch_size,
            patch_temporal=base_config.vision.patch_temporal,
            merge_size=base_config.vision.merge_size,
            pos_emb_height=base_config.vision.pos_emb_height,
            pos_emb_width=base_config.vision.pos_emb_width,
            max_position_embeddings=base_config.vision.max_position_embeddings,
            layer_norm_epsilon=base_config.vision.layer_norm_epsilon,
            hidden_activation=base_config.vision.hidden_activation,
            rotary_base=base_config.vision.rotary_base,
            layer_types=list(base_config.vision.layer_types),
            use_ij_pos_encoding=use_ij,
            video_compression_ratio=video_ratio,
        )
        return MuseGlimmerModelConfig(
            transformer=base_config.transformer,
            vocab_size=base_config.vocab_size,
            make_vocab_size_divisible_by=base_config.make_vocab_size_divisible_by,
            should_pad_vocab=base_config.should_pad_vocab,
            seq_length=base_config.seq_length,
            parallel_output=base_config.parallel_output,
            share_embeddings_and_output_weights=base_config.share_embeddings_and_output_weights,
            hybrid_layer_pattern=base_config.hybrid_layer_pattern,
            position_embedding_type=base_config.position_embedding_type,
            rotary_percent=base_config.rotary_percent,
            rotary_base=base_config.rotary_base,
            seq_len_interpolation_factor=base_config.seq_len_interpolation_factor,
            fp16_lm_cross_entropy=base_config.fp16_lm_cross_entropy,
            vision=vision,
            image_token_id=base_config.image_token_id,
            video_token_id=base_config.video_token_id,
            bos_token_id=base_config.bos_token_id,
            eos_token_id=base_config.eos_token_id,
            pad_token_id=base_config.pad_token_id,
            vision_output_size=base_config.vision_output_size,
            projector_hidden_size=base_config.projector_hidden_size,
            projector_hidden_activation=base_config.projector_hidden_activation,
        )

    @classmethod
    def megatron_to_hf_config(cls, model_config: MuseGlimmerModelConfig) -> dict[str, Any]:
        hf_dict = super().megatron_to_hf_config(model_config)
        vision = model_config.vision
        if isinstance(hf_dict.get("vision_config"), dict):
            hf_dict["vision_config"]["use_ij_pos_encoding"] = bool(getattr(vision, "use_ij_pos_encoding", False))
            hf_dict["vision_config"]["video_compression_ratio"] = int(getattr(vision, "video_compression_ratio", 1))
        return hf_dict

    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> MuseGlimmerModelProvider:
        model_config = self.hf_config_to_model_config(hf_pretrained.config)
        return MuseGlimmerModelProvider.from_model_config(model_config)


__all__ = ["MuseGlimmerBridge"]
