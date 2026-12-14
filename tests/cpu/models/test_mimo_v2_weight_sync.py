# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("megatron.bridge")
from megatron.core.extensions.transformer_engine import TEDotProductAttention

from relax.backends.megatron.weight_update import common
from relax.models.mimo_v2 import MiMoV2ModelProvider, MiMoV2TEDotProductAttention
from relax.models.mimo_v2.bridge import MiMoV2Bridge


@pytest.mark.parametrize("layer,groups,donor_groups", [(0, 1, 2), (1, 2, 1)])
def test_remote_pp_qkv_push_uses_target_layer_groups(layer, groups, donor_groups, monkeypatch):
    # The PP fallback only has a config from some other decoder layer.
    config = MiMoV2ModelProvider.__new__(MiMoV2ModelProvider)
    config.hybrid_attention_pattern = [0, 1]
    config.full_attn_num_query_groups, config.swa_num_query_groups = 1, 2
    config.num_query_groups, config.num_attention_heads = donor_groups, 4
    config.kv_channels, config.v_head_dim = 2, 1
    mapping = (
        MiMoV2Bridge()
        .mapping_registry()
        .megatron_to_hf_lookup(f"decoder.layers.{layer}.self_attention.linear_qkv.weight")
    )

    # Distinct rows in every projection also catch a shape-correct permutation.
    q, k, v = (torch.arange(n).reshape(n, 1) + offset for n, offset in [(8, 0), (groups * 2, 10), (groups, 20)])
    fused = torch.cat([torch.cat(parts) for parts in zip(q.chunk(groups), k.chunk(groups), v.chunk(groups))])
    monkeypatch.setattr(mapping, "broadcast_obj_from_pp_rank", lambda cfg, key: cfg)
    monkeypatch.setattr(mapping._tp_mapping, "megatron_to_hf", lambda weight, module: {"qkv": weight})
    exported = mapping.megatron_to_hf(fused, SimpleNamespace(config=config))
    for part, expected in zip(("q", "k", "v"), (q, k, v)):
        torch.testing.assert_close(exported[mapping.hf_param[part]], expected)
    assert config.num_query_groups == donor_groups


def test_rollout_push_gathers_all_sink_heads(monkeypatch):
    shards = [torch.tensor([-2.0, -1.0]), torch.tensor([1.0, 2.0])]

    def init_te(module, **kwargs):
        torch.nn.Module.__init__(module)
        module.softmax_offset = torch.nn.Parameter(shards[0])

    monkeypatch.setattr(TEDotProductAttention, "__init__", init_te)
    config = SimpleNamespace(
        kv_channels=2,
        v_head_dim=1,
        softmax_type="learnable",
        attention_value_scale=1,
        context_parallel_size=1,
        tensor_model_parallel_size=2,
        num_query_groups=2,
    )
    module = MiMoV2TEDotProductAttention(config, 2, None, "self")
    group = object()
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: group)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 2)

    def gather(output, local, group, async_op):
        output.copy_(torch.cat([local, shards[1]]))

    monkeypatch.setattr(common.dist, "all_gather_into_tensor", gather)
    weight = common.all_gather_param(
        None, "decoder.layers.1.self_attention.core_attention.softmax_offset", module.softmax_offset
    )
    torch.testing.assert_close(weight, torch.cat(shards))
