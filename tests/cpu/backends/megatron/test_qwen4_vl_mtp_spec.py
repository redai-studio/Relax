# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest


def test_qwen4_vl_builds_qsa_mtp_spec(monkeypatch):
    qwen4 = pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp_vl_bridge", exc_type=ImportError)
    from megatron.core import parallel_state
    from megatron.core.transformer.experimental_attention_variant.qsa import QwenSparseSelfAttention
    from megatron.core.transformer.hyper_connection import GatedResidualMTPHiddenNorm, GatedResidualOutputMixer

    # Spec construction uses only the PP coordinate, with no model allocation.
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    text = SimpleNamespace(
        num_hidden_layers=2,
        hidden_size=64,
        moe_intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        initializer_range=0.02,
        attention_dropout=0.0,
        hidden_act="silu",
        layer_types=["linear_attention", "qwen_sparse_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=32,
        hc_count=2,
        hc_lowrank=8,
        indexer_n_heads=4,
        indexer_kv_heads=2,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        mtp_num_hidden_layers=1,
    )
    hf_pretrained = SimpleNamespace(config=SimpleNamespace(text_config=text, vision_config=SimpleNamespace()))
    provider = qwen4.Qwen4ExpVLBridge().provider_bridge(hf_pretrained)

    (layer,) = provider.build_mtp_spec().layer_specs
    assert layer.submodules.mtp_model_layer.submodules.self_attention.module is QwenSparseSelfAttention
    assert layer.submodules.hnorm is GatedResidualMTPHiddenNorm
    assert layer.submodules.layer_norm is GatedResidualOutputMixer
