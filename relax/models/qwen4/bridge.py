# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from copy import copy
from types import SimpleNamespace

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.qwen.qwen4_exp_vl_bridge import Qwen3VLModel, Qwen4ExpVLBridge, Qwen4ExpVLMoEModelProvider
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


# Transformers 5.16 in the training image only registers the experimental schema.
# Drop these aliases once all supported images register qwen4_moe natively.
if "qwen4_moe" not in CONFIG_MAPPING:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )

    class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

    class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        model_type = "qwen4_moe_vision"

    class Qwen4MoeConfig(Qwen4ExpConfig):
        model_type = "qwen4_moe"
        sub_configs = {"text_config": Qwen4MoeTextConfig, "vision_config": Qwen4MoeVisionConfig}

    AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)


@MegatronModelBridge.register_bridge(
    source="Qwen4MoeForConditionalGeneration",
    target=Qwen3VLModel,
    provider=Qwen4ExpVLMoEModelProvider,
    model_type="qwen4_moe",
)
class Qwen4MoeVLBridge(Qwen4ExpVLBridge):
    """Reuse the shape-driven GDN/QSA, MoE, PLE and vision mappings."""

    def provider_bridge(self, hf_pretrained) -> Qwen4ExpVLMoEModelProvider:
        config = hf_pretrained.config
        if "indexed_attention" in config.text_config.layer_types:
            # Remove this translation once all supported Bridge providers accept indexed_attention.
            config = copy(config)
            config.text_config = copy(config.text_config)
            config.text_config.layer_types = [
                "qwen_sparse_attention" if kind == "indexed_attention" else kind
                for kind in config.text_config.layer_types
            ]
            hf_pretrained = SimpleNamespace(config=config)
        return super().provider_bridge(hf_pretrained)
