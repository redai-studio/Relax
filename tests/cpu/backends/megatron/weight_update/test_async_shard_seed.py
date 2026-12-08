# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.megatron.weight_update import async_shard as module
from relax.backends.megatron.weight_update.combined_shard_source import CombinedShardSource
from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import HfWeightIteratorBridge
from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.tp_shard_source import OrdinaryTPSource


@pytest.mark.parametrize("peer_ready", [False, True])
def test_native_seed_preparation_reuses_only_a_collective_cache(monkeypatch, peer_ready):
    def export(weights):
        assert not torch.is_grad_enabled()
        yield "direct.weight", torch.rand_like(weights["direct"])

    iterator = SimpleNamespace(iter_initial_hf_weights=export)
    rebuilt = SimpleNamespace(iter_initial_hf_weights=export)
    create = Mock(return_value=rebuilt)
    agent_future = object()
    backend = SimpleNamespace(
        args=None,
        model=None,
        model_name=None,
        quantization_config=None,
        _async_shard_iterator=iterator,
        _async_shard_initial_seed=dict(agent_future=agent_future),
        _megatron=SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: [("direct", torch.ones(4))]),
    )
    monkeypatch.setattr(module, "HfWeightIteratorBridge", create)
    monkeypatch.setattr(module, "get_gloo_group", lambda: "group")
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        module.dist,
        "all_gather_object",
        lambda out, local, **kwargs: out.__setitem__(slice(None), [local, peer_ready]),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: fork(devices=[]))
    before = torch.get_rng_state()
    actual = module.prepare_async_shard_iterator(backend, prepare_native=True)
    assert actual is backend._async_shard_iterator is (iterator if peer_ready else rebuilt)
    assert create.call_count == int(not peer_ready)
    seed = backend._async_shard_initial_seed
    assert seed["agent_future"] is agent_future and seed["iterator"] == id(actual) and not seed["ready"]
    assert seed["specs"] == {"direct.weight": {"shape": [4], "dtype": "torch.float32"}}
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("advertised", [True, False, None])
def test_initial_capability_probe_needs_no_layout_and_missing_flat_capability_stays_native(monkeypatch, advertised):
    import json

    reply = dict(supported=True)
    if advertised is not None:
        reply["native_flat_bucket_v1"] = advertised
    response = dict(success=True, message=json.dumps(dict(shard_p2p_nixl_capabilities=[reply])))
    calls = []

    def request(commands, **kwargs):
        calls.extend(module.MultiprocessingSerializer.deserialize(command)[0][0] for command in commands)
        return response

    monkeypatch.setattr(module.ray, "get", lambda refs, **kwargs: refs)
    monkeypatch.setattr(module.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(module.dist, "all_gather_object", lambda output, value, **kwargs: output.__setitem__(0, value))
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda values, **kwargs: None)
    monkeypatch.setattr(module.dist, "all_reduce", lambda *args, **kwargs: None)
    backend = SimpleNamespace(
        args=SimpleNamespace(rollout_num_gpus_per_engine=1),
        _rollout_topology_signature=frozenset(("engine",)),
        rollout_engines={0: SimpleNamespace(update_weights_from_tensor=SimpleNamespace(remote=request))},
    )
    result = module.probe_receivers(backend, "group", persistent_targets=False)
    assert result == dict(
        signature=backend._rollout_topology_signature, supported=True, native_flat_bucket=advertised is True
    )
    assert all(json.loads(command)["persistent_targets"] is False for command in calls)
    with pytest.raises(RuntimeError, match="native NIXL capability"):
        module.probe_receivers(backend, "group")


@pytest.mark.parametrize("active", [False, True])
def test_async_receiver_decline_falls_back_only_before_activation(monkeypatch, active):
    sync = object.__new__(module.AsyncShardSync)
    sync.backend = SimpleNamespace(args=None, _rollout_control_request=Mock(), rollout_engines={}, weight_version=1)
    sync.core = object() if active else None
    sync.rank = 0
    sync._checked = lambda action: action()
    sync._probe = lambda: {"supported": False}
    sync.pool = Mock()
    sync.release_native_cache = Mock()
    sync._finish_native_cache = Mock()
    monkeypatch.setattr(module.ray, "get", lambda refs, **_: refs)

    if active:
        with pytest.raises(RuntimeError, match="lost NIXL receiver capability"):
            sync.update()
    else:
        assert sync.update() is False
        sync.pool.shutdown.assert_called_once_with(wait=False)
    sync.backend._rollout_control_request.assert_called_once_with("/pause_generation")


@pytest.mark.parametrize(
    "dtype,runner",
    [("bfloat16", "triton"), ("float8", "triton"), ("float16", "triton"), ("bfloat16", None)],
)
def test_ep1_experts_stay_native_when_direct_export_is_unqualified(monkeypatch, dtype, runner):
    from megatron.core import parallel_state as mpu

    monkeypatch.setattr(module.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(module.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(module.dist, "get_process_group_ranks", lambda group: [0])
    monkeypatch.setattr(module.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda **kwargs: "replicas")
    monkeypatch.setattr(module, "ShardP2PSynchronizer", lambda *args, **kwargs: SimpleNamespace(needs_seed=False))
    sync = object.__new__(module.AsyncShardSync)
    sync.rank, sync.group, sync.agent_future = 0, "group", None
    sync._checked = lambda action: action()
    sync.iterator = object.__new__(HfWeightIteratorBridge)
    # EP=1 uses the ordinary exporter, without the EP>1 BF16 gather buckets.
    sync.iterator._packed_expert_sync = False
    sync.iterator._direct_expert_layout = sync.iterator._bf16_expert_buckets = None
    sync.backend = SimpleNamespace(
        args=SimpleNamespace(
            num_layers=1,
            num_experts=2,
            rollout_num_gpus_per_engine=1,
            update_weight_buffer_size=1024,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_tensor_parallel_size=1,
        ),
        quantization_config={"format": "mxfp4-pack-quantized"} if dtype == "float8" else None,
        rollout_engines={0: object()},
    )
    sync.iterator.args = sync.backend.args
    sync.iterator.quantization_config = sync.backend.quantization_config
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_world_size", lambda: 2)
    sync._initialize(
        dict(
            num_experts=2,
            hidden_size=4,
            moe_intermediate_size=4,
            tp_size=1,
            ep_size=1,
            moe_dp_size=1,
            pp_size=1,
            dtype=dtype,
            disable_shared_experts_fusion=True,
            is_cuda=True,
            moe_runner_backend=runner,
        )
    )
    sync.source.native_skip_names = frozenset(("direct",))
    assert not sync.source.has_experts and sync.source.expert is None
    assert not sync.iterator._packed_expert_sync
    names = ["direct", "fallback", "model.layers.0.mlp.experts.0.gate_proj.weight"]
    assert [name for name in names if not sync.skips_native(name)] == names[1:]


def test_stable_session_uses_rebuilt_proxy_without_reseeding(monkeypatch):
    sync = object.__new__(module.AsyncShardSync)
    sync.rank, sync.group, sync.cache_future = 0, "group", None
    sync.signature, sync.engine_indices = "topology", {11: 0, 17: 1}
    expected = [object(), object()]
    replacements = {
        rank: SimpleNamespace(
            update_weights_from_tensor=SimpleNamespace(remote=Mock(return_value=reply)),
            flush_cache=SimpleNamespace(remote=Mock()),
        )
        for rank, reply in zip(sync.engine_indices, expected, strict=True)
    }
    core = object.__new__(module.ShardP2PSynchronizer)
    core.rank, core.group, core.completed_version = 0, "group", 3
    core.session, core.engines, core.update_loader = "resident", [None, None], "apply"
    core.serialize = lambda values, **kwargs: values
    core.needs_seed = False
    commands = [[{"op": "apply", "engine": engine, "tp_rank": 0}] for engine in range(2)]

    def send(weights, *, version):
        assert version == 4
        refs, error = core._dispatch(commands)
        assert error is None
        assert refs == expected

    core.update = send
    sync.core = core
    sync.source = SimpleNamespace(quantized=None)
    sync._checked = lambda action: action()
    sync._probe = lambda: dict(signature="topology", supported=True, sessions=["resident", "resident"], layout={})
    sync._initialize = Mock(side_effect=AssertionError("Existing session was reseeded"))
    sync.backend = SimpleNamespace(
        weight_version=3,
        rollout_engines={rank: replacements[rank] for rank in reversed(replacements)},
        rollout_topology={"11": {"metadata": {"weight_versioned_hicache": True}}},
        _rollout_control_request=Mock(),
        _megatron=SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: ()),
        args=SimpleNamespace(check_shard_p2p_weight_consistency=True),
        model=None,
    )
    sync.backend.param_filter = WeightSyncFilter(sync.backend.args, [])
    sync.backend._update_native_weights_for_rollout = lambda **kwargs: setattr(sync.backend, "weight_version", 4)
    monkeypatch.setattr(module.ray, "get", lambda values, **kwargs: values)
    sync.update()
    sync._initialize.assert_not_called()
    replacements[11].flush_cache.remote.assert_called_once_with(weight_version="4")
    replacements[17].flush_cache.remote.assert_called_once_with()


def test_topology_shrink_retires_the_survivor_using_its_previous_engine_index(monkeypatch):
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda *args, **kwargs: None)
    sync = object.__new__(module.AsyncShardSync)
    proxy = object()
    sync.backend = SimpleNamespace(rollout_engines={1: proxy})
    sync.rank, sync.group, sync.engine_indices = 0, "group", {0: 0, 1: 1}
    sync._checked = lambda action: action()
    core = sync.core = SimpleNamespace(
        session="session",
        completed_version=3,
        failed=False,
        retained_sources=None,
        tp_size=1,
        geometry={"tp_size": 1},
        _fanout=Mock(),
        _writer=SimpleNamespace(disconnect_targets=Mock()),
    )

    sync._retire(["session"])

    args, kwargs = core._fanout.call_args
    [[command]] = args[0]
    assert kwargs == {"engines": [proxy]}
    assert (command["op"], command["session"], command["engine"], command["version"]) == ("retire", "session", 1, 3)
    core._writer.disconnect_targets.assert_called_once()


@pytest.mark.parametrize(
    "invalid", [None, "incomplete", "version", "topology", "audit", "prepared", "stale_iterator", "quantized"]
)
def test_seed_selects_native_fallback_and_publishes_only_after_completion(monkeypatch, invalid):
    auditing = invalid == "audit"
    monkeypatch.setattr(module.ray, "get", lambda refs, **kwargs: [])
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        module.dist,
        "all_gather_object",
        lambda out, local, **kw: out.__setitem__(slice(None), [local, local]),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    weights = {name: torch.ones(4, dtype=torch.bfloat16) for name in ("direct", "fallback")}
    quantized = invalid == "quantized"
    expert_name = "model.layers.0.mlp.experts.0.w1.weight_packed"
    if quantized:
        weights[expert_name] = torch.ones(4, dtype=torch.uint8)
    prepared = invalid in ("prepared", "stale_iterator", "quantized")
    version = 1 if prepared else 2
    controls = Mock()
    sync = object.__new__(module.AsyncShardSync)
    sync.rank, sync.group, sync.core, sync.cache_future = 0, "group", None, None
    sync.iterator = object()
    sync._checked = lambda action: action()
    sync._probe = lambda: dict(signature="topology", supported=True, sessions=[None], layout={})
    seed = dict(
        specs={},
        ready=False,
        version=0 if invalid == "version" or prepared else 1,
        signature="changed" if invalid == "topology" else "topology",
        iterator=id(sync.iterator) if invalid in ("prepared", "quantized") else None,
    )
    backend = sync.backend = SimpleNamespace(
        weight_version=version - 1,
        _async_shard_initial_seed=seed,
        args=SimpleNamespace(check_shard_p2p_weight_consistency=auditing),
        model=None,
        quantization_config={"quant_method": "compressed-tensors"} if quantized else None,
        rollout_engines={},
        _rollout_control_request=controls,
        _megatron=SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: weights.items()),
    )
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend.param_filter.complete(("rollout",))
    module.observe_initial_native(backend, list(weights.items()))
    seed["ready"] = invalid != "incomplete" and not prepared
    source = object.__new__(CombinedShardSource)
    source.ordinary = object.__new__(OrdinaryTPSource)
    source.ordinary.native_specs = {}
    source.has_experts = False
    source.quantized = object() if quantized else None
    events, cache_calls = [], []
    backend._post_process_rollout_weights = lambda *, restore: events.append(("post_process", restore))
    direct_done = Event()

    def release_cache():
        if cache_calls or auditing:
            assert direct_done.wait(timeout=3)
        cache_calls.append("complete")

    monkeypatch.setattr(torch.cuda, "empty_cache", release_cache)

    def prepare(current, *, version, audit_native):
        assert current == weights and source.ordinary.native_specs["direct"] == {
            "shape": [4],
            "dtype": "torch.bfloat16",
        }
        if quantized:
            assert source.ordinary.native_specs[expert_name] == {"shape": [4], "dtype": "torch.uint8"}
        events.append(("prepare", version, audit_native))
        sync.core.needs_seed = False
        source.native_skip_names = frozenset(("direct",))

    def direct(current, *, version):
        assert current == weights
        events.append(("direct", version))
        assert [call.args[0] for call in controls.call_args_list] == ["/pause_generation"]
        direct_done.set()

    def initialize(layout):
        sync.source = source
        sync.core = SimpleNamespace(needs_seed=True, prepare=prepare, update=direct)

    def native(*, rollout_only, shard):
        assert rollout_only and shard is sync
        assert "rollout" not in backend.param_filter.completed
        assert cache_calls == ([] if auditing else ["complete"])
        backend.weight_version += 1
        values = [(name, value) for name, value in weights.items() if not shard.skips_native(name)]
        events.append(("native", [name for name, _ in values]))
        shard.observe_native(values)
        shard.release_native_cache()

    sync._initialize, backend._update_native_weights_for_rollout = initialize, native
    with ThreadPoolExecutor(max_workers=1) as sync.pool:
        sync.update()
    assert sync.cache_future is None and len(cache_calls) == (1 if auditing else 2)
    assert backend.weight_version == version and backend._async_shard_initial_seed is None
    assert backend.param_filter.completed == {"rollout"}
    if invalid in (None, "prepared"):
        expected = [("prepare", version, False), ("native", ["fallback"])]
    else:
        expected = [("native", list(weights)), ("prepare", version, auditing)]
    expected.append(("direct", version))
    if quantized:
        expected = [("post_process", True), *expected, ("post_process", False)]
    assert events == expected
    assert [call.args for call in controls.call_args_list] == [
        ("/pause_generation",),
        ("/update_weight_version", {"new_version": str(version), "abort_all_requests": False}),
        ("/continue_generation",),
    ]


@pytest.mark.parametrize("remote", ["valid", "missing", "version", "topology", "conflict"])
def test_native_schema_includes_other_pipeline_stages(monkeypatch, remote):
    sync = object.__new__(module.AsyncShardSync)
    sync.group, sync.signature = "group", "topology"
    sync.backend = SimpleNamespace(weight_version=1)
    sync._checked = lambda action: action()
    embedding = {"embed.weight": dict(shape=[4, 2], dtype="torch.bfloat16")}
    head = {"head.weight": dict(shape=[4, 2], dtype="torch.bfloat16")}
    if remote == "conflict":
        head = {"embed.weight": dict(shape=[8, 2], dtype="torch.bfloat16")}
    peer = (
        2 if remote == "version" else 1,
        "changed" if remote == "topology" else "topology",
        None if remote == "missing" else head,
    )
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        module.dist, "all_gather_object", lambda out, value, **kwargs: out.__setitem__(slice(None), [value, peer])
    )
    if remote in ("version", "topology", "conflict"):
        with pytest.raises(ValueError, match="schema"):
            sync._gather_native_specs(embedding)
    else:
        assert sync._gather_native_specs(embedding) == (embedding | head if remote == "valid" else None)
