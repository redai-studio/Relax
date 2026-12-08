# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("kind", ["gdn", "qkv"])
def test_qwen_tp_regions_reconstruct_native_hf_weights(monkeypatch, kind):
    bridge = pytest.importorskip("megatron.bridge.models.conversion.param_mapping", exc_type=ImportError)
    from relax.backends.megatron.weight_update.tp_shard_source import local_tp_regions

    fields = (
        "linear_key_head_dim linear_value_head_dim linear_num_key_heads linear_num_value_heads"
        if kind == "gdn"
        else "num_attention_heads num_query_groups kv_channels attention_output_gate"
    )
    dimensions = (2, 2, 4, 8) if kind == "gdn" else (8, 2, 2, True)
    config = SimpleNamespace(hidden_size=4, **dict(zip(fields.split(), dimensions, strict=True)))
    sizes = {"qkv": 32, "z": 16, "b": 8, "a": 8} if kind == "gdn" else {"q": 32, "k": 4, "v": 4}
    names = {key: f"projection.{key}" for key in sizes}
    values = {
        key: (torch.arange(rows * 4).reshape(rows, 4) + index * 37).to(torch.bfloat16)
        for index, (key, rows) in enumerate(sizes.items())
    }
    if kind == "gdn":
        mapping = bridge.GDNLinearMappingSeparate("weight", **names)
        fused = bridge._fuse_gdn_separate_to_grouped(config, **values)
        packed = bridge.merge_gdn_linear_weights(config, *fused, tp_size=2)
    else:
        mapping = bridge.QKVMapping("weight", **names)
        packed = bridge.merge_qkv_weights(config, **values)
    monkeypatch.setattr(bridge, "get_pg_rank", lambda group: group.rank)
    monkeypatch.setattr(bridge, "get_pg_size", lambda group: group.size)
    mapping._tp_group = SimpleNamespace(rank=0, size=2)
    task = SimpleNamespace(mapping=mapping, megatron_module=SimpleNamespace(config=config), global_param_name="weight")
    received = {names[key]: torch.full_like(value, float("nan")) for key, value in values.items()}
    for rank, chunk in enumerate(packed.chunk(2)):
        shard = torch.cat((torch.zeros_like(chunk[:1]), chunk))[1:]
        shard.partition_dim, shard.partition_stride = 0, 1
        mapping.tp_group.rank = rank
        for region in local_tp_regions("weight", shard, task, rank, 2):
            rows, columns = region["shape"]
            target = received[region["hf"]].narrow(0, region["offset"][0], rows)
            assert target.isnan().all()
            target.copy_(shard.as_strided((rows, columns), (region["stride"], 1), region["storage_offset"]))
    for key, value in values.items():
        torch.testing.assert_close(received[names[key]], value, rtol=0, atol=0)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_tp1_catalogue_leaves_frozen_host_ple_to_native_sync(monkeypatch, requires_grad):
    from relax.backends.megatron.weight_update import tp_shard_source as module

    name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    table = torch.zeros(4, 2, requires_grad=requires_grad)
    info = SimpleNamespace(name=name, shape=tuple(table.shape), dtype=table.dtype, attrs={})
    source = object.__new__(module.OrdinaryTPSource)
    source.iterator = SimpleNamespace(
        _bridge_converter=object(), _vanilla_key_map={name: name}, _non_expert_buckets=[[info]]
    )
    source.rank = source.tp_rank = source.replica_rank = 0
    source.tp_size, source.replica_ranks, source.group = 1, (0,), None
    source.native_specs = {"model.ple.weight": {"shape": [4, 2], "dtype": str(table.dtype)}}
    monkeypatch.setattr(module.dist, "get_global_rank", lambda group, rank: rank)

    if requires_grad:
        with pytest.raises(ValueError, match="live inventory"):
            source.catalogue({name: table})
    else:
        catalogue = source.catalogue({name: table})
        assert not catalogue["regions"] and not catalogue["groups"]
        assert catalogue["native_specs"] == {"model.ple.weight": {"shape": [4, 2], "dtype": "torch.float32"}}
