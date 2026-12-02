# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def setup(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.bridge.models.conversion import param_mapping as pm
    from megatron.core import parallel_state as mpu

    from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter
    from relax.backends.megatron.weight_update.shard_p2p_source import RawExpertRecipe

    for name, size in (
        ("expert_tensor_parallel", 1),
        ("expert_model_parallel", 8),
        ("tensor_model_parallel", 2),
        ("pipeline_model_parallel", 1),
        ("context_parallel", 1),
    ):
        monkeypatch.setattr(mpu, f"get_{name}_world_size", lambda size=size: size)
    monkeypatch.setattr(pm.MegatronParamMapping, "tp_size", property(lambda self: 1))
    converter = object.__new__(BridgeConverter)
    converter._quantization_config = None
    converter.init_tasks = Mock()
    converter._bridge_task_map = {}
    infos, keys = [], {}
    for expert in range(2):
        for fc, cls in ((1, pm.FusedGatedExpertMapping), (2, pm.FusedExpertMapping)):
            name = f"decoder.layers.0.mlp.experts.linear_fc{fc}.weight{expert}"
            mapping = cls(name, "model.layers.0.mlp.experts." + ("gate_up_proj" if fc == 1 else "down_proj"))
            mapping._detected_type = "column" if fc == 1 else "row"
            mapping._mapping = mapping._get_or_create_mapping(mapping._detected_type)
            converter._bridge_task_map[name] = SimpleNamespace(mapping=mapping, megatron_module=torch.nn.Module())
            shape = (12, 4) if fc == 1 else (4, 6)
            infos.append(
                SimpleNamespace(
                    name=name, src_rank=0, shape=shape, dtype=torch.bfloat16, size=shape[0] * shape[1] * 2, attrs={}
                )
            )
            keys[name] = name
    iterator = SimpleNamespace(
        _direct_expert_layout=SimpleNamespace(
            ep_size=1, moe_dp_size=1, tp_size=2, num_experts=2, hidden_size=4, intermediate_size=6, up_proj_first=False
        ),
        _expert_buckets=[infos],
        _vanilla_key_map=keys,
        _bridge_converter=converter,
    )
    return SimpleNamespace(iterator=iterator, converter=converter, pm=pm, mpu=mpu, recipe=RawExpertRecipe)


def _weights(iterator, version=0, *, separate=False, padding=3):
    # Unequal H/I catches accidental transposes; nonzero offsets exercise the
    # actual allocation-relative rectangles, including gate/up subviews.
    flat = (torch.arange(padding + 144 + 5, dtype=torch.float32) + version * 160).to(torch.bfloat16)
    weights, cursor = {}, padding
    for name in iterator._vanilla_key_map:
        rows, columns = (12, 4) if "linear_fc1" in name else (4, 6)
        tensor = flat[cursor : cursor + rows * columns].view(rows, columns)
        if separate:
            storage = torch.zeros(flat.numel(), dtype=torch.bfloat16)
            storage[cursor : cursor + tensor.numel()].copy_(tensor.flatten())
            tensor = storage[cursor : cursor + tensor.numel()].view(rows, columns)
        weights[name] = tensor
        cursor += rows * columns
    return weights


def _seed(setup, weights):
    from relax.backends.megatron.weight_update.shard_p2p_source import ExpertViewPlanCache, local_expert_plan

    sources, plans, _ = local_expert_plan(setup.iterator, weights, 0, plan_cache=ExpertViewPlanCache())
    return setup.recipe.compile(setup.iterator, weights, 0, sources), plans


@pytest.mark.parametrize(("separate", "up_first", "delegate"), [(False, False, "etp"), (True, True, "replicated")])
def test_raw_recipe_changed_allocations_match_all_native_targets(setup, monkeypatch, separate, up_first, delegate):
    from relax.distributed.checkpoint_service.backends.shard_p2p.ipc import copy_rectangle

    setup.iterator._direct_expert_layout.up_proj_first = up_first
    if delegate == "replicated":
        for task in setup.converter._bridge_task_map.values():
            task.mapping._mapping = task.mapping._get_or_create_mapping("replicated")
            # Bridge's fallback task can have only a config, not an nn.Module.
            task.megatron_module = SimpleNamespace(config=SimpleNamespace())
    weights = _weights(setup.iterator, separate=separate)
    recipe, plans = _seed(setup, weights)
    slow = setup.converter.local_expert_views
    monkeypatch.setattr(setup.converter, "local_expert_views", Mock(side_effect=AssertionError("hot view creation")))
    for version in range(1, 3):
        weights = _weights(setup.iterator, version, separate=separate)
        sources = recipe.bind(setup.iterator, weights, 0)
        canonical = dict(view for name, tensor in weights.items() for view in slow(name, tensor))
        for tp, plan in enumerate(plans):
            targets = {
                "model.layers.0.mlp.experts.w13_weight": torch.full((2, 6, 4), float("nan"), dtype=torch.bfloat16),
                "model.layers.0.mlp.experts.w2_weight": torch.full((2, 4, 3), float("nan"), dtype=torch.bfloat16),
            }
            for write in plan:
                copy_rectangle(sources[write["source"]], targets[write["param"]], write)
            gate, up, down = [
                torch.stack([canonical[f"model.layers.0.mlp.experts.{e}.{part}_proj.weight"] for e in range(2)])
                for part in ("gate", "up", "down")
            ]
            gate, up = gate[:, tp * 3 : (tp + 1) * 3], up[:, tp * 3 : (tp + 1) * 3]
            torch.testing.assert_close(
                targets["model.layers.0.mlp.experts.w13_weight"],
                torch.cat((up, gate) if up_first else (gate, up), dim=1),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                targets["model.layers.0.mlp.experts.w2_weight"], down[:, :, tp * 3 : (tp + 1) * 3], rtol=0, atol=0
            )
    setup.converter.local_expert_views.assert_not_called()
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("change", ["offset", "split", "mapping", "sharding", "topology"])
def test_raw_recipe_rejects_changed_live_contract_before_export(setup, monkeypatch, change):
    iterator = setup.iterator
    recipe, _ = _seed(setup, _weights(iterator))
    weights = _weights(iterator)
    name = next(iter(weights))
    task = setup.converter._bridge_task_map[name]
    if change == "offset":
        weights[name] = weights[name].as_strided((12, 4), (4, 1), storage_offset=4)
    elif change == "split":
        weights[name] = weights[name].clone()
    elif change == "mapping":
        task.mapping.transpose_on_export = True
    elif change == "sharding":
        task.mapping._local_hf_sharding = lambda *args: ("etp", 0, 2)
    elif change == "topology":
        monkeypatch.setattr(setup.mpu, "get_context_parallel_world_size", lambda: 2)
    with pytest.raises((ValueError, KeyError)):
        recipe.bind(iterator, weights, 0)


def test_raw_recipe_rejects_seed_that_does_not_expose_full_storage(setup):
    from relax.backends.megatron.weight_update.shard_p2p_source import local_expert_plan

    weights = _weights(setup.iterator)
    sources, _, _ = local_expert_plan(setup.iterator, weights, 0)
    key = next(iter(sources))
    sources[key] = sources[key][:, 1:]
    with pytest.raises(ValueError, match="complete BF16 storage"):
        setup.recipe.compile(setup.iterator, weights, 0, sources)


def test_source_lifecycle_raw_cache_fallback_and_reconnect(setup, monkeypatch):
    from relax.backends.megatron.weight_update import shard_p2p_source as ipc

    source = object.__new__(ipc.MegatronShardP2PSource)
    source.iterator, source.layout, source.rank = setup.iterator, setup.iterator._direct_expert_layout, 0
    source._replica_signature = ((0,), 0, ((8, 0), (1, 0), (2, 0), (1, 0), (1, 0)))
    source.source_role = lambda: source._replica_signature
    source.reset()
    sources, plans = source.local_plan(_weights(setup.iterator))
    first, keys = source._raw_source_recipe, set(sources)
    assert first is not None and all(plans)
    with monkeypatch.context() as patch:
        patch.setattr(ipc, "local_expert_plan", Mock(side_effect=AssertionError("hot rebuilt canonical plan")))
        sources, plans = source.local_plan(_weights(setup.iterator, 1), sources_only=True)
        assert set(sources) == keys and plans is None
    source.select_raw_recipe(False)
    sources, plans = source.local_plan(_weights(setup.iterator, 2), sources_only=True)
    assert sources and plans is None and source._raw_source_recipe is None
    source.reset()
    source.local_plan(_weights(setup.iterator, 3))
    assert source._raw_source_recipe is not first and source.raw_recipe_available
