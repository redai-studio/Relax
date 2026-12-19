# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in Qwen3.5 MoE registration via RELAX_EXTRA_MODULES."""

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.utils import moe_experts_stored_packed
from megatron.bridge.models.qwen.qwen35_bridge import Qwen35MoEBridge
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import Qwen35VLMoEBridge, _get_vision_mappings

from relax.models.qwen3_5.provider import Qwen35BitwiseModelProvider


@MegatronModelBridge.register_bridge(
    source="Qwen3_5MoeForConditionalGeneration",
    target=Qwen3VLModel,
    provider=Qwen35BitwiseModelProvider,
    model_type="qwen3_5_moe",
)
class Qwen35BitwiseBridge(Qwen35VLMoEBridge):
    # Retain one decoder layer per HF block, including during weight conversion.
    USE_MODEL_CONFIG_FOR_CONVERSION = False

    def mapping_registry(self) -> MegatronMappingRegistry:
        packed = moe_experts_stored_packed(getattr(self, "hf_pretrained", None), "model.language_model.layers.")
        language = Qwen35MoEBridge._get_moe_lm_mappings(
            hf_prefix="model.language_model.", megatron_prefix="language_model.", experts_packed=packed
        )
        return MegatronMappingRegistry(*language, *_get_vision_mappings())
