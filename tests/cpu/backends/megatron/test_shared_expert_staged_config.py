# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Reject execution paths that bypass the staged shared-expert boundaries."""

import pytest
from megatron.core.transformer.transformer_config import TransformerConfig


def _config(**overrides) -> TransformerConfig:
    values = dict(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        num_moe_experts=4,
        moe_ffn_hidden_size=256,
        moe_shared_expert_intermediate_size=256,
        moe_shared_expert_overlap=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="deepep",
        use_cpu_initialization=True,
        cuda_graph_modules=[],
    )
    values.update(overrides)
    return TransformerConfig(**values)


def test_shared_expert_staged_config_preserves_default_and_accepts_eager_opt_in():
    assert not _config().moe_shared_expert_staged_overlap
    assert _config(moe_shared_expert_staged_overlap=True).moe_shared_expert_staged_overlap


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"moe_shared_expert_intermediate_size": None}, "requires shared experts"),
        ({"moe_shared_expert_overlap": False}, "requires shared experts"),
        ({"moe_token_dispatcher_type": "alltoall"}, "Flex DeepEP"),
        ({"moe_flex_dispatcher_backend": "hybridep"}, "Flex DeepEP"),
        ({"transformer_impl": "inference_optimized", "moe_router_dtype": "fp32"}, "inference-optimized"),
        ({"moe_megakernel_backend": "mok"}, "megakernel"),
        ({"moe_latent_size": 64}, "latent MoE"),
        ({"cuda_graph_impl": "transformer_engine", "cuda_graph_modules": ["moe_router"]}, "eager execution"),
        ({"enable_cuda_graph": True}, "eager execution"),
    ],
)
def test_shared_expert_staged_config_rejects_incompatible_execution(overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(moe_shared_expert_staged_overlap=True, **overrides)
