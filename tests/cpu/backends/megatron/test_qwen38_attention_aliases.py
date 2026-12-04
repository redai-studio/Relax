# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Checkpoint and Transformers QSA names must select the same decoder
layers."""

from types import SimpleNamespace

import pytest
from megatron.bridge.models.qwen.qwen4_exp_bridge import linear_attention_pattern_from_hf
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig


def test_qwen38_attention_aliases_preserve_gdn_and_qsa_pattern():
    config = SimpleNamespace(
        layer_types=["linear_attention", "full_attention", "qwen_sparse_attention", "indexed_attention"]
    )
    assert linear_attention_pattern_from_hf(config) == [1, 0, 0, 0]
    config.layer_types = ["unknown_attention"]
    with pytest.raises(ValueError, match="Unsupported Qwen4-Exp layer type"):
        linear_attention_pattern_from_hf(config)


def test_qwen38_transformers_normalized_checkpoint_preserves_attention_pattern():
    config = Qwen4ExpTextConfig(
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    assert linear_attention_pattern_from_hf(config) == [1, 1, 1, 0]
