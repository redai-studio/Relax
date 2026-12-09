# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check Qwen4's LoRA geometry without loading checkpoint weights."""

import pytest
import torch


@pytest.mark.parametrize(
    "model_name, supports_ba",
    [
        ("Qwen3_5ForConditionalGeneration", False),
        ("Qwen3_5MoeForConditionalGeneration", False),
        ("Qwen4ExpForConditionalGeneration", True),
    ],
)
def test_gdn_lora_auto_detection_requires_model_support(model_name, supports_ba):
    qwen4 = pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.lora.utils import auto_detect_lora_target_modules
    from sglang.srt.models import qwen3_5

    model_class = getattr(qwen4 if supports_ba else qwen3_5, model_name)
    model = model_class.__new__(model_class)
    torch.nn.Module.__init__(model)
    # Exercise graph discovery with a real CPU linear layer, without loading weights.
    model.in_proj_ba = ReplicatedLinear(8, 8, bias=False, params_dtype=torch.float32)

    targets = auto_detect_lora_target_modules(model)
    assert ("in_proj_ba" in targets) is supports_ba


def test_qwen4_lora_uses_gated_attention_gdn_and_moe_dimensions():
    pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
    from sglang.srt.lora.utils import auto_detect_lora_target_modules, get_hidden_dim
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration, Qwen4ExpModel

    config = Qwen4ExpTextConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attn_output_gate=True,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        shared_expert_intermediate_size=8,
        moe_intermediate_size=16,
    )
    # Only the dimension protocol is under test; no model forward or loading
    # is substituted. Both methods below are the actual installed model methods.
    language_model = Qwen4ExpModel.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(language_model)
    language_model.config = config
    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model = language_model

    expected = {
        "qkv_proj": (32, 96),  # Q + output gate: 2*4*8; K/V: 2*2*8.
        "o_proj": (32, 32),
        "in_proj_qkvz": (32, 96),  # Q/K: 2*2*8; V/Z: 2*4*8.
        "out_proj": (32, 32),
        "in_proj_ba": (32, 8),  # Two gates, one row per value head.
        "gate_up_proj": (32, 16),  # Shared expert, not routed-expert width.
        "down_proj": (8, 32),
        "gate_up_proj_moe": (32, 32),
        "down_proj_moe": (16, 32),
    }
    assert {name: get_hidden_dim(name, config, model, 0) for name in expected} == expected
    assert {"in_proj_qkvz", "in_proj_ba"}.issubset(auto_detect_lora_target_modules(model))
