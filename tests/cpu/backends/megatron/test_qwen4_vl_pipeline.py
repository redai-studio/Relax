# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def provider(monkeypatch):
    qwen4 = pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp_vl_bridge", exc_type=ImportError)
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

    config = Qwen4ExpConfig(
        text_config={
            "num_hidden_layers": 48,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
        }
    )
    # Exercise the real provider and layer specs without allocating model weights.
    monkeypatch.setattr(qwen4, "Qwen3VLModel", SimpleNamespace)
    return qwen4.Qwen4ExpVLBridge().provider_bridge(SimpleNamespace(config=config))


def test_qwen4_vl_mtp_only_stage_builds_qsa(provider, monkeypatch):
    from megatron.core import parallel_state
    from megatron.core.transformer.experimental_attention_variant.qsa import QwenSparseSelfAttention
    from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

    layout = PipelineParallelLayerLayout("Et*16|t*16|t*16|mL", pipeline_model_parallel_size=4)
    layout.validate_layer_layout(num_layers=48, mtp_num_layers=1)
    provider.pipeline_model_parallel_size = 4
    provider.pipeline_model_parallel_layout = layout
    provider.mtp_num_layers = 1
    pp = Mock(spec=torch.distributed.ProcessGroup)
    pp.rank.return_value, pp.size.return_value = 3, 4
    provider._pg_collection = SimpleNamespace(pp=pp)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", pp.rank)

    model = provider.provide()
    assert not model.language_transformer_layer_spec.layer_specs
    (layer,) = model.mtp_block_spec.layer_specs
    assert layer.submodules.mtp_model_layer.submodules.self_attention.module is QwenSparseSelfAttention
    assert model.mtp_hybrid_submodules.attention_layer.submodules.self_attention.module is QwenSparseSelfAttention
    assert (model.pre_process, model.post_process) == (False, True)


def test_qwen4_vl_without_mtp_resolves_stage_defaults(provider, monkeypatch):
    from megatron.core import parallel_state

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    provider._pg_collection = SimpleNamespace(pp=None)
    model = provider.provide()
    assert (model.pre_process, model.post_process) == (True, True)

    model = provider.provide(pre_process=False)
    assert (model.pre_process, model.post_process) == (False, True)

    model = provider.provide(post_process=False)
    assert (model.pre_process, model.post_process) == (True, False)


def test_qwen4_vl_pp1_builds_qsa_gated_residual_mtp_spec(provider, monkeypatch):
    from megatron.core import parallel_state
    from megatron.core.transformer.experimental_attention_variant.qsa import QwenSparseSelfAttention
    from megatron.core.transformer.hyper_connection import GatedResidualMTPHiddenNorm, GatedResidualOutputMixer

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    provider.mtp_num_layers = 1
    (layer,) = provider.build_mtp_spec().layer_specs
    assert layer.submodules.mtp_model_layer.submodules.self_attention.module is QwenSparseSelfAttention
    assert layer.submodules.hnorm is GatedResidualMTPHiddenNorm
    assert layer.submodules.layer_norm is GatedResidualOutputMixer
