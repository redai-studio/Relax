# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in Qwen3.5 MoE registration via RELAX_EXTRA_MODULES."""

from dataclasses import fields

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
from megatron.bridge.models.qwen_vl.qwen35_vl_bridge import Qwen35VLMoEBridge

from relax.models.qwen3_5.provider import Qwen35BitwiseModelProvider

# Register the existing shared GEMM, RMSNorm and log-softmax programs.
from relax.models.qwen4 import bitwise as shared_programs  # noqa: F401


@MegatronModelBridge.register_bridge(
    source="Qwen3_5MoeForConditionalGeneration",
    target=Qwen3VLModel,
    provider=Qwen35BitwiseModelProvider,
    model_type="qwen3_5_moe",
)
class Qwen35BitwiseBridge(Qwen35VLMoEBridge):
    def provider_bridge(self, hf_pretrained) -> Qwen35BitwiseModelProvider:
        base = super().provider_bridge(hf_pretrained)
        provider = Qwen35BitwiseModelProvider(
            **{field.name: getattr(base, field.name) for field in fields(base) if field.init}
        )
        provider.head_dim = base.head_dim
        provider.hf_text_config = base.hf_text_config
        return provider
