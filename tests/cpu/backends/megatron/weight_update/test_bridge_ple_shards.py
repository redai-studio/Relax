# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def qwen_ple_converter(monkeypatch, request):
    pytest.importorskip("megatron.bridge.models.qwen.qwen4_exp_bridge")
    from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.models.conversion.param_mapping import mpu
    from megatron.bridge.models.qwen.qwen4_exp_bridge import PLENGramEmbeddingMapping

    from relax.backends.megatron.weight_update import bridge_converter
    from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter

    monkeypatch.setattr(bridge_converter.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))

    owner, tp_rank = request.param
    tp_group = SimpleNamespace(size=lambda: 4, rank=lambda: tp_rank)
    pp_group = SimpleNamespace(size=lambda: 4, rank=lambda: 0 if owner else 1)
    monkeypatch.setattr(mpu, "is_initialized", lambda: True)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: tp_group)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_group", lambda: pp_group)
    monkeypatch.setattr(mpu, "get_expert_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.delenv("QWEN38_PLE_CPU_OFFLOAD", raising=False)
    name = "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    mapping = PLENGramEmbeddingMapping(
        name, "model.language_model.ple.ple_embedding.ngram_embedding.shard_{}.weight", 3
    )
    converter = BridgeConverter(Namespace(), [], None)
    converter._bridge_task_map = {name: SimpleNamespace(mapping=mapping, megatron_module=None)} if owner else {}
    converter._bridge_mapping_registry = MegatronMappingRegistry(mapping)
    return converter, name, mapping, tp_group, pp_group


@pytest.mark.parametrize(
    "qwen_ple_converter", [(owner, rank) for owner in (False, True) for rank in range(4)], indirect=True
)
def test_bridge_ple_shards_exports_on_owner_and_non_owner_pp_ranks(qwen_ple_converter, monkeypatch):
    converter, name, mapping, tp_group, pp_group = qwen_ple_converter
    full_table = torch.arange(24, dtype=torch.float32).reshape(12, 2)
    rank_start = tp_group.rank() * 3
    local_rows = full_table[rank_start : rank_start + 3]
    gathered = []

    def all_reduce(shard, *, group):
        assert group is tp_group
        assert mapping.pp_group is None
        start = len(gathered) * 4
        expected_local = torch.zeros_like(shard)
        lo, hi = max(start, rank_start), min(start + 4, rank_start + 3)
        if hi > lo:
            expected_local[lo - start : hi - start] = full_table[lo:hi]
        torch.testing.assert_close(shard, expected_local)
        shard.copy_(full_table[start : start + 4])
        gathered.append(start)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    shards = converter.iter_ple_shards("module.module." + name, local_rows)
    assert gathered == []
    for index in range(3):
        hf_name, shard = next(shards)
        assert hf_name == f"model.language_model.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
        torch.testing.assert_close(shard, full_table[index * 4 : (index + 1) * 4])
        assert len(gathered) == index + 1
    with pytest.raises(StopIteration):
        next(shards)
    assert mapping.pp_group is pp_group
    assert mapping.tp_group is tp_group


@pytest.mark.parametrize("qwen_ple_converter", [(False, 0), (True, 0)], indirect=True)
def test_bridge_ple_shards_restores_pp_group_on_early_close(qwen_ple_converter, monkeypatch):
    converter, name, mapping, tp_group, pp_group = qwen_ple_converter
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, *, group: None)
    shards = converter.iter_ple_shards(name, torch.ones(3, 2))
    next(shards)
    assert mapping.pp_group is None
    shards.close()
    assert mapping.pp_group is pp_group
    assert mapping.tp_group is tp_group


@pytest.mark.parametrize("qwen_ple_converter", [(False, 1), (True, 1)], indirect=True)
def test_host_ple_passes_only_owner_rows_to_native_pp_mapping(qwen_ple_converter, monkeypatch):
    from relax.backends.megatron.weight_update import hf_weight_iterator_bridge as bridge

    converter, name, mapping, tp, pp = qwen_ple_converter
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    global_name = "module.module." + name
    owner = name in converter._bridge_task_map
    local_rows = torch.arange(6).view(3, 2)
    weights = {"local": local_rows} if owner else {}
    iterator = bridge.HfWeightIteratorBridge.__new__(bridge.HfWeightIteratorBridge)
    iterator._non_expert_buckets = [[SimpleNamespace(name=global_name, src_rank=7)]]
    iterator._vanilla_key_map = {global_name: "local"} if owner else {}

    def native(self, rows, module):
        assert self.pp_group is pp and self.tp_group is tp
        assert rows is (local_rows if owner else None)
        return {"hf.table": torch.tensor([17])}

    monkeypatch.setattr(type(mapping), "megatron_to_hf", native)
    (rows,) = iterator._load_non_expert_bucket(
        iterator._non_expert_buckets[0], weights, torch.device("meta"), 7 if owner else 3, None
    )
    (result,) = converter.iter_ple_shards(global_name, rows, all_pp_stages=True)
    assert result[0] == "hf.table" and result[1].tolist() == [17]


@pytest.mark.parametrize("qwen_ple_converter", [(True, 0)], indirect=True)
def test_frozen_ple_identity_uses_actual_mapped_buffer_and_checkpoint(qwen_ple_converter, monkeypatch):
    host_module = pytest.importorskip("megatron.core.transformer.per_layer_embedding")
    from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import HfWeightIteratorBridge

    converter, name, _, _, _ = qwen_ple_converter
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    # Use pageable host memory for the CPU identity check. No table contents are read.
    lookup = host_module.PinnedVocabParallelEmbedding.__new__(host_module.PinnedVocabParallelEmbedding)
    torch.nn.Module.__init__(lookup)
    lookup.register_buffer("weight", torch.ones(3, 2))
    lookup._table_loaded = True
    converter._bridge_task_map[name].megatron_module = lookup
    iterator = HfWeightIteratorBridge.__new__(HfWeightIteratorBridge)
    iterator.args = SimpleNamespace(hf_checkpoint="checkpoint1")
    iterator._bridge_converter = converter
    iterator._non_expert_buckets = [[SimpleNamespace(name=name), SimpleNamespace(name=name + "_projection")]]
    iterator._vanilla_key_map = {name: "local", name + "_projection": "projection"}
    weights = {"local": lookup.weight, "projection": torch.nn.Parameter(torch.ones(2))}
    stamp = iterator.frozen_ple_inputs(weights)
    assert set(stamp) == {"local"}
    assert iterator.frozen_ple_inputs(dict(weights, local=lookup.weight.detach())) == stamp
    assert iterator.frozen_ple_inputs(dict(weights, local=lookup.weight.clone())) is None
    from relax.distributed.checkpoint_service.utils import default_weight_loader

    default_weight_loader(lookup.weight, torch.full_like(lookup.weight, 7))
    updated = iterator.frozen_ple_inputs(weights)
    assert updated != stamp
    lookup.load_state_dict({"weight": torch.zeros(3, 2)})
    reloaded = iterator.frozen_ple_inputs(weights)
    assert reloaded != updated
    iterator.args.hf_checkpoint = "checkpoint2"
    assert iterator.frozen_ple_inputs(weights) != reloaded
    converter._bridge_task_map[name].megatron_module = torch.nn.Embedding(3, 2)
    assert iterator.frozen_ple_inputs(weights) is None
