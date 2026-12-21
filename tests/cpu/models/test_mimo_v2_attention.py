# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from torch import nn


pytest.importorskip("megatron.bridge")
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.tensor_parallel.layers import param_is_not_tensor_parallel_duplicate

from relax.models.mimo_v2 import MiMoV2ModelProvider, MiMoV2TEDotProductAttention


@pytest.fixture
def pro() -> MiMoV2ModelProvider:
    return MiMoV2ModelProvider(
        num_layers=1,
        hidden_size=6144,
        num_attention_heads=128,
        kv_channels=192,
        full_attn_num_query_groups=8,
        swa_num_query_groups=8,
        hybrid_attention_pattern=[1],
        tensor_model_parallel_size=8,
        context_parallel_size=4,
        cp_comm_type="a2a",
        freeze_vision_model=True,
        freeze_vision_projection=True,
        hf_model_path="checkpoint",
        vision_config={"spatial_merge_size": 2},
        image_token_id=1,
    )


@pytest.fixture
def image_args():
    return Namespace(
        multimodal_keys={"image": "images"},
        qkv_format="thd",
        allgather_cp=False,
        cp_partition_mode="zigzag",
        dynamic_context_parallel=False,
    )


def test_mimo_flash_cp8_requires_tp2_and_frozen_vision(image_args):
    flash = MiMoV2ModelProvider(
        num_layers=1,
        hidden_size=4096,
        num_attention_heads=64,
        kv_channels=192,
        hybrid_attention_pattern=[0],
        tensor_model_parallel_size=2,
        context_parallel_size=8,
        cp_comm_type="a2a",
        freeze_vision_model=True,
        freeze_vision_projection=True,
        hf_model_path="checkpoint",
        vision_config={"spatial_merge_size": 2},
        image_token_id=1,
    )
    flash.configure_runtime(image_args)
    assert image_args.mimo_local_image_cp and image_args.is_vl_model
    flash.tensor_model_parallel_size = 4
    with pytest.raises(ValueError, match="TP=2"):
        flash.configure_runtime(image_args)
    flash.tensor_model_parallel_size = 2
    flash.freeze_vision_projection = False
    with pytest.raises(ValueError, match="frozen"):
        flash.configure_runtime(image_args)


def test_mimo_pro_cp4_routes_images_locally_only_with_a2a(pro, image_args):
    pro.configure_runtime(image_args)
    assert image_args.mimo_local_image_cp and image_args.is_vl_model
    pro.cp_comm_type = "all_gather"
    with pytest.raises(ValueError, match="a2a"):
        pro.configure_runtime(image_args)


def _init_te(module, *, config, **kwargs):
    nn.Module.__init__(module)
    module.config = config
    module.softmax_offset = nn.Parameter(torch.zeros(16))


def test_mimo_pro_cp4_accumulates_all_four_kv_gradients(pro, monkeypatch):
    def te_forward(module, query, key, value, *args, **kwargs):
        assert module.config.num_query_groups == 32
        return key, value

    monkeypatch.setattr(TEDotProductAttention, "__init__", _init_te)
    monkeypatch.setattr(TEDotProductAttention, "forward", te_forward)
    config = pro.get_config_for_layer(1)
    module = MiMoV2TEDotProductAttention(config, 1, None, "self", cp_comm_type="a2a")
    k = torch.randn(2, 1, 192, requires_grad=True)
    v = torch.randn(2, 1, 128, requires_grad=True)
    keys, values = module(torch.zeros(2, 16, 192), k, v, None, None)
    assert config.num_query_groups == 8
    torch.testing.assert_close(keys, k.expand(2, 4, 192))
    torch.testing.assert_close(values, v.expand(2, 4, 128))
    weights = torch.arange(1, 5).view(1, 4, 1)
    ((keys * weights).sum() + (values * weights).sum()).backward()
    torch.testing.assert_close(k.grad, torch.full_like(k, 10))
    torch.testing.assert_close(v.grad, torch.full_like(v, 10))


def test_mimo_sink_contributes_to_grad_norm_on_nonzero_tp_rank(pro, monkeypatch):
    monkeypatch.setattr(TEDotProductAttention, "__init__", _init_te)
    pro.context_parallel_size = 1
    module = MiMoV2TEDotProductAttention(pro.get_config_for_layer(1), 1, None, "self")
    sink = module.softmax_offset
    assert param_is_not_tensor_parallel_duplicate(sink, tp_group=SimpleNamespace(rank=lambda: 7))
    assert (sink.partition_dim, sink.partition_stride) == (0, 1)
