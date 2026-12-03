# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the public MoK configuration gate before allocating model weights."""

import pytest
import torch
import torch.nn.functional as F


def _config(**overrides):
    from megatron.core.transformer.transformer_config import TransformerConfig

    options = dict(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_ffn_hidden_size=256,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        gated_linear_unit=True,
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        gradient_accumulation_fusion=False,
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config={"fsdp_bf16": True, "shared_expert_mode": "native"},
    )
    options.update(overrides)
    return TransformerConfig(**options)


def test_mok_fsdp_accepts_native_bf16_gradient_accumulation():
    _config()


def test_mok_ordinary_ddp_still_requires_fused_accumulation():
    with pytest.raises(ValueError, match="gradient_accumulation_fusion=True"):
        _config(moe_megakernel_backend_config={"shared_expert_mode": "native"})


@pytest.mark.parametrize(
    "overrides", [{"fp8": "hybrid"}, {"moe_single_grouped_weight": True, "moe_use_grouped_tensor": True}]
)
def test_mok_fsdp_rejects_incompatible_weight_storage(overrides):
    with pytest.raises(ValueError, match="split BF16 parameters"):
        _config(**overrides)
