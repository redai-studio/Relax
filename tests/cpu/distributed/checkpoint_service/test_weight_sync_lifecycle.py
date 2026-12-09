# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.distributed.checkpoint_service.backends import device_direct
from relax.distributed.checkpoint_service.client import engine as engine_module


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("fail_fetch", [False, True])
def test_rollout_update_shares_one_topology_snapshot(monkeypatch, rank, fail_fetch):
    group = object()
    data = {"nodes": {"rollout": {"0": {"metadata": {"actor_id": "A"}}}}}
    response = Mock()
    response.json.return_value = data
    client = engine_module.CheckpointEngineClient(
        args=SimpleNamespace(), coordinator_url="http://dcs", role="actor", rank=rank
    )
    client._http_client = SimpleNamespace(get=AsyncMock(return_value=response))
    if fail_fetch:
        client._http_client.get.side_effect = RuntimeError("coordinator unavailable")
    backend = Mock(_lora_adapter_mode=False, _is_pp_src_rank=True, rollout_topology=data["nodes"]["rollout"])
    client._backend = backend
    monkeypatch.setattr(engine_module, "get_gloo_group", lambda: group)
    monkeypatch.setattr(engine_module.dist, "get_rank", lambda **kw: rank)
    monkeypatch.setattr(engine_module.dist, "get_world_size", lambda **kw: 2)

    def broadcast(status, src, group):
        assert src == 0
        if rank == 0:
            assert status[0] == (None, "coordinator unavailable") if fail_fetch else status[0] == (data, None)
        else:
            assert status == [None]
            status[0] = (None, "coordinator unavailable") if fail_fetch else (data, None)

    monkeypatch.setattr(engine_module.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(
        engine_module.dist, "all_gather_object", lambda out, ids, **kw: out.__setitem__(slice(None), [{"A"}, {"A"}])
    )
    if fail_fetch:
        with pytest.raises(RuntimeError, match="Failed to fetch rollout topology: coordinator unavailable"):
            asyncio.run(client.update_weights_for_rollout(rollout_only=True))
        backend.update_weights_for_rollout.assert_not_called()
    else:
        assert asyncio.run(client.update_weights_for_rollout(rollout_only=True)) == (["A"] if rank == 0 else [])
        backend.init_process_group_for_rollout.assert_called_once_with(data)
    assert client._http_client.get.await_count == (1 if rank == 0 else 0)


@pytest.fixture
def rollout_backend(monkeypatch):
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.weight_version = 0
    backend._skip_empty_actor_fwd_ref_sync = False
    backend._use_bridge = backend._lora_merge_mode = backend._lora_adapter_mode = False
    backend._group_name = "pp0"
    backend._is_pp_src_rank = True
    backend.args = SimpleNamespace(num_experts=4)
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend._raw_sync_world_size = backend._raw_target_world_size = 1
    backend.quantization_config = None
    backend.rollout_engines = {0: Mock()}
    backend.rollout_topology = {0: {"metadata": {"weight_versioned_hicache": True}}}
    events = []
    backend._named_params_and_buffers = lambda **kw: iter(())
    backend._run_expert_pass = lambda **kw: events.append("push")
    backend._batch_request = lambda endpoint, payload=None: events.append((endpoint, payload)) or [endpoint]

    def flush(**kwargs):
        assert kwargs == {"weight_version": str(backend.weight_version)}
        events.append("flush")

    backend.rollout_engines[0].flush_cache.remote.side_effect = flush
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(device_direct.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(device_direct.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: object())
    awaited = []
    monkeypatch.setattr(device_direct.ray, "get", lambda refs: awaited.append(refs))
    monkeypatch.setattr(device_direct.device_module, "empty_cache", lambda: None)
    return backend, events, awaited


@pytest.mark.parametrize("quant_method", [None, "compressed-tensors"])
@pytest.mark.parametrize("actor_fwd_only", [False, True])
def test_dcs_quantized_rollout_restores_and_repacks_before_resume(rollout_backend, quant_method, actor_fwd_only):
    backend, events, awaited = rollout_backend
    backend.quantization_config = {"quant_method": quant_method} if quant_method else None
    backend.update_weights_for_rollout(rollout_only=True, actor_fwd_only=actor_fwd_only)
    if actor_fwd_only:
        assert events == ["push"]
    else:
        expected = [("/pause_generation", None), "flush"]
        if quant_method:
            expected.append(
                ("/post_process_weights", {"restore_weights_before_load": True, "post_process_quantization": False})
            )
        expected.append("push")
        if quant_method:
            expected.append(
                ("/post_process_weights", {"restore_weights_before_load": False, "post_process_quantization": True})
            )
        expected.append(("/continue_generation", None))
        assert events == expected
        assert awaited[-1] == ["/continue_generation"]


def test_quantized_adapter_delta_does_not_restore_or_repack_frozen_base(rollout_backend):
    backend, events, _ = rollout_backend
    backend.quantization_config = {"quant_method": "compressed-tensors"}
    backend._lora_adapter_mode = True
    backend._lora_sync = SimpleNamespace(base_sync_done=False, adapter_loaded=False)
    backend._push_lora_adapter_distributed = lambda **kw: events.append("adapter")
    backend.update_weights_for_rollout(rollout_only=True)
    assert len([e for e in events if isinstance(e, tuple) and e[0] == "/post_process_weights"]) == 2
    assert backend._lora_sync.base_sync_done
    events.clear()
    backend.update_weights_for_rollout(rollout_only=True)
    assert events == [("/pause_generation", None), "flush", "adapter", ("/continue_generation", None)]


@pytest.mark.parametrize("fully_async", [False, True])
def test_full_streams_offloaded_ple_and_only_omits_after_confirmed_resume(rollout_backend, monkeypatch, fully_async):
    from relax.backends.sglang.native_delta_layout import FrozenLookupResidency
    from relax.utils import distributed_utils

    backend, _, _ = rollout_backend
    monkeypatch.setenv("QWEN38_PLE_CPU_OFFLOAD", "1")
    monkeypatch.setattr(device_direct.dist, "get_global_rank", lambda group, rank: rank)
    name = "module.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    table = torch.arange(8).reshape(4, 2)
    backend.device = torch.device("cpu")
    backend._use_bridge = True
    backend._weights_getter = lambda: {name: table}
    del backend._named_params_and_buffers  # Use the real hybrid snapshot iterator.
    backend._live_param_global_names = {name}
    backend._megatron = SimpleNamespace(mpu=Mock())
    backend._rollout_bucket_splitter = None
    backend._bridge_converter = Mock()
    sent = []

    def iter_ple_shards(param_name, rows):
        assert param_name == name
        assert rows is table
        yield "shard0", rows[:2]
        yield "shard1", rows[2:]

    backend._bridge_converter.iter_ple_shards = iter_ple_shards
    backend._update_bucket_weights_from_distributed = lambda tensors, **kw: sent.extend(tensors)
    backend.args.fully_async, backend.args.hybrid, backend.args.bf16 = fully_async, not fully_async, True
    backend._lora_enabled = False
    if fully_async:
        monkeypatch.setattr(distributed_utils, "get_gloo_group", device_direct.get_gloo_group)
        monkeypatch.setattr(device_direct.dist, "get_world_size", lambda group: 1)
        monkeypatch.setattr(
            device_direct.dist, "all_gather_object", lambda rows, data, **kw: rows.__setitem__(0, data)
        )
        monkeypatch.setattr(device_direct.ray, "get", lambda refs: refs)
        projection = torch.nn.Parameter(torch.ones(2))
        backend.device = torch.device("cpu")
        backend.args.update_weight_buffer_size = 1024
        model = torch.nn.Module()
        owner = model
        for part in name.split(".")[:-1]:
            owner.add_module(part, torch.nn.Module())
            owner = getattr(owner, part)
        owner.register_buffer("weight", table)
        backend.args.qwen_ple_skip_frozen_sync = True
        backend.param_filter = WeightSyncFilter(backend.args, [model])
        backend._weights_getter = lambda: {name: table, "proj": projection}
        backend._bridge_converter.convert = lambda key, value: [(key, value)]
        backend._megatron.all_gather_param = lambda args, key, value: value
        backend._megatron.mpu.get_pipeline_model_parallel_rank.return_value = 0
        backend._rollout_topology_signature = {(0, "host", 80, 1, "engine")}
        backend._bridge_converter.frozen_ple_input.return_value = (
            0,
            0,
            0,
            (),
            table.dtype,
            ((0, "shard0"), (1, "shard1")),
        )
        state = FrozenLookupResidency()
        identity = dict(uuid="gpu", pid=42, created=100.0, tp_rank=0, pp_rank=0)

        def flush(lookup_attempt, weight_version):
            assert weight_version == str(backend.weight_version)
            return [state.flush(lookup_attempt, identity)]

        backend.rollout_engines[0].flush_cache.remote.side_effect = flush

        def install(tensors, **kwargs):
            sent.extend(tensors)
            state.installed_weights(backend._lookup_publication["attempt"], (key for key, _ in tensors))

        backend._update_bucket_weights_from_distributed = install

        def control(endpoint, payload=None):
            if endpoint == "/continue_generation":
                publication = payload["lookup_publication"]
                assert state.can_resume(publication)
                state.resumed_publication(publication)
            return [endpoint]

        backend._batch_request = control
        backend.init_process_group_for_rollout = Mock()
    backend.update_weights_for_rollout(rollout_only=True)
    all_names = ["shard0", "shard1"] + (["proj"] if fully_async else [])
    assert [key for key, _ in sent] == all_names
    torch.testing.assert_close(torch.cat([shard for _, shard in sent[:2]]), table)
    if fully_async:
        sent.clear()
        backend.update_weights_for_rollout(rollout_only=True)
        assert [key for key, _ in sent] == ["proj"]
        sent.clear()
        # A first raw consumer joins while the same rollout loses its resident table.
        state.invalidate()
        raw = []
        backend._weights_getter = lambda: {"proj": projection, name: table}
        backend._raw_target_world_size = 2
        backend._update_bucket_weights_from_distributed_for_actor_fwd_ref = raw.extend
        backend._finish_actor_fwd_ref_sync = lambda: None
        backend.update_weights_for_rollout()
        assert [key for key, _ in raw] == ["proj", name]
        assert [key for key, _ in sent] == ["proj", "shard0", "shard1"]
        backend.init_process_group_for_rollout.assert_not_called()
        identity["pid"] += 1
        sent.clear()
        raw.clear()
        backend.update_weights_for_rollout()
        assert [key for key, _ in raw] == ["proj"]
        assert [key for key, _ in sent] == ["proj", "shard0", "shard1"]
        backend.init_process_group_for_rollout.assert_called_once_with(
            {"nodes": {"rollout": {0: {"metadata": {"weight_versioned_hicache": True}}}}}, require_retirement=True
        )


@pytest.mark.parametrize("has_raw_recipient", [False, True])
def test_delta_publication_gathers_raw_weights_only_for_consumers(rollout_backend, monkeypatch, has_raw_recipient):
    from relax.backends.sglang.sglang_engine import _sglang_has_weight_update_session
    from relax.utils import distributed_utils

    backend, events, _ = rollout_backend
    monkeypatch.setattr(distributed_utils, "get_gloo_group", device_direct.get_gloo_group)
    backend._skip_empty_actor_fwd_ref_sync = not has_raw_recipient
    backend._weights_getter = Mock()
    backend.args.offload_rollout = False
    backend.args.update_weight_buffer_size = 1024
    backend.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
    backend.param_filter.complete(("rollout", "raw"))
    backend._delta_rollout_recipients = lambda: (True, [backend.rollout_engines[0]], [1])
    backend.delta_exporter = SimpleNamespace(
        config=SimpleNamespace(receive_overlap=False, auto_select=False),
        synchronize=lambda *args, **kwargs: events.append("delta"),
        finish_delivery=lambda: events.append("finish_delta"),
    )
    weight = torch.tensor([1.25])
    backend._named_params_and_buffers = Mock(return_value=[("weight", weight)])
    backend._megatron = SimpleNamespace(all_gather_param=lambda args, name, value: value)
    raw_weights = []
    backend._update_bucket_weights_from_distributed_for_actor_fwd_ref = raw_weights.extend
    backend._finish_actor_fwd_ref_sync = lambda: events.append("finish_raw")

    backend.update_weights_for_rollout()

    assert backend._named_params_and_buffers.call_count == int(has_raw_recipient)
    assert raw_weights == ([("weight", weight)] if has_raw_recipient else [])
    expected = [("/pause_generation", None), "flush"]
    if _sglang_has_weight_update_session():
        expected.append(("/begin_weight_update", None))
    expected += ["push", "delta", "finish_raw"] if has_raw_recipient else ["delta"]
    if _sglang_has_weight_update_session():
        expected.append(("/end_weight_update", None))
    assert events == [*expected, ("/continue_generation", None), "finish_delta"]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("endpoint", ["/post_process_weights", "/continue_generation"])
def test_receiver_control_failure_reaches_every_training_rank(rollout_backend, monkeypatch, rank, endpoint):
    backend, _, _ = rollout_backend
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda **kw: rank)
    monkeypatch.setattr(device_direct.ray, "get", Mock(side_effect=RuntimeError("receiver unavailable")))

    def broadcast(status, **kwargs):
        if rank == 0:
            assert status == ["receiver unavailable"]
        else:
            assert status == [None]
            status[0] = "receiver unavailable"

    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match=f"Rollout {endpoint} failed: receiver unavailable"):
        backend._rollout_control_request(endpoint)


def test_dcs_weight_bucket_selects_only_registered_nextn_drafts(monkeypatch):
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend._group_name = "pp0"
    backend._model_update_groups = object()
    backend.weight_version = 1
    backend.lock = Mock()
    backend.lock.acquire.remote.return_value = True
    backend.rollout_topology = {
        "0": {"metadata": {"sync_nextn_draft": True}},
        "1": {"metadata": {"sync_nextn_draft": False}},
        "2": {},
    }
    backend.rollout_engines = {rank: Mock() for rank in range(3)}
    monkeypatch.setattr(device_direct.ray, "get", lambda value: value)
    monkeypatch.setattr(device_direct.dist, "broadcast", Mock())

    backend._update_bucket_weights_from_distributed([("mtp.layers.0.o_proj.weight_scale_inv", torch.ones(1))])

    for rank, engine in backend.rollout_engines.items():
        endpoint, payload = engine.make_request.remote.call_args.args
        assert endpoint == "/update_weights_from_distributed"
        assert payload["weight_version"] == "1"
        if rank == 0:
            assert payload["selector"] == "all"
        else:
            assert "selector" not in payload


@pytest.mark.parametrize("generate", [False, True])
def test_rollout_health_can_probe_without_generating(monkeypatch, generate):
    cls = device_direct.RolloutEngine.__ray_metadata__.modified_class
    engine = cls.__new__(cls)
    engine.base_url = "http://engine"
    request = Mock()
    monkeypatch.setattr(device_direct.requests, "get", request)
    assert engine.health(timeout=7, generate=generate)
    request.assert_called_once_with(f"http://engine/{'health_generate' if generate else 'get_server_info'}", timeout=7)


@pytest.mark.parametrize(
    "sources,expected,rank,incomplete",
    [
        ([{"A", "B"}, {"A", "B"}], ["A", "B"], 0, False),
        ([{"A", "B"}, {"A"}], ["A", "B"], 0, True),
        ([{"A", "B", "C"}], ["A", "B"], 0, True),
        ([set()], [], 0, True),
        ([{"A"}], ["A", "B"], 1, True),
    ],
)
def test_replacement_sync_requires_every_pp_source_and_expected_engine(
    monkeypatch, sources, expected, rank, incomplete
):
    client = engine_module.CheckpointEngineClient(
        args=SimpleNamespace(), coordinator_url="http://dcs", role="actor", rank=rank
    )
    topology = {"nodes": {"rollout": {"0": {"metadata": {"actor_id": "A"}}}}}
    response = Mock()
    response.json.return_value = topology
    client._http_client = SimpleNamespace(get=AsyncMock(return_value=response))
    client._backend = Mock(
        _lora_adapter_mode=False, _is_pp_src_rank=True, rollout_topology=topology["nodes"]["rollout"]
    )
    group = object()
    monkeypatch.setattr(engine_module, "get_gloo_group", lambda: group)
    monkeypatch.setattr(engine_module.dist, "get_rank", lambda **kw: rank)
    monkeypatch.setattr(engine_module.dist, "get_world_size", lambda **kw: len(sources))
    monkeypatch.setattr(
        engine_module.dist, "all_gather_object", lambda out, ids, **kw: out.__setitem__(slice(None), sources)
    )
    broadcasts = []

    def broadcast(payload, src, group):
        broadcasts.append(payload)
        if rank == 1:
            payload[0] = (
                (topology, None)
                if len(broadcasts) == 1
                else "Replacement Rollout weight synchronization is incomplete"
            )

    monkeypatch.setattr(engine_module.dist, "broadcast_object_list", broadcast)
    if incomplete:
        with pytest.raises(RuntimeError, match="Replacement Rollout weight synchronization is incomplete"):
            asyncio.run(client.update_weights_for_rollout(rollout_only=True, expected_rollout_actor_ids=expected))
    else:
        assert asyncio.run(
            client.update_weights_for_rollout(rollout_only=True, expected_rollout_actor_ids=expected)
        ) == ["A", "B"]
    assert len(broadcasts) == 2
    client._backend.update_weights_for_rollout.assert_called_once_with(True, False)


@pytest.mark.parametrize("certified", [True, False])
def test_dcs_binds_only_the_current_head_and_its_sibling_owners(monkeypatch, certified):
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.args = SimpleNamespace(rollout_http_timeout=5)
    backend.rollout_manager = Mock()
    head, peer = Mock(), Mock()
    head._actor_id.hex.return_value = "logical-head"
    head.bind_delta_engine_owners.remote.return_value = certified
    backend.rollout_manager.get_delta_engine_owners.remote.return_value = [head, peer]
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: None)
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda **kw: 0)
    monkeypatch.setattr(device_direct.dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(device_direct.ray, "get", lambda obj, timeout: obj)
    metadata = dict(actor_id="logical-head", delta_tp_nodes=2)
    expected = {"logical-head"} if certified else set()
    assert backend._bind_delta_tp_engines([metadata]) == expected
    head.bind_delta_engine_owners.remote.assert_called_once_with([head, peer], timeout=5)
    assert not peer.bind_delta_engine_owners.remote.called
    backend.rollout_manager.get_delta_engine_owners.remote.return_value = [peer, head]
    with pytest.raises(RuntimeError, match="registration disagrees"):
        backend._bind_delta_tp_engines([metadata])


@pytest.mark.parametrize("rank", [0, 1])
def test_dcs_namespace_failure_is_shared_before_weights_or_resume(rollout_backend, monkeypatch, rank):
    backend, events, _ = rollout_backend
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda **kw: rank)
    backend.rollout_engines[0].flush_cache.remote.side_effect = RuntimeError("namespace unconfirmed")

    def broadcast(status, **kwargs):
        if rank == 1:
            status[0] = "RuntimeError: namespace unconfirmed"

    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", broadcast)
    with pytest.raises(RuntimeError, match="namespace unconfirmed"):
        backend.update_weights_for_rollout(rollout_only=True)
    assert "push" not in events
    assert ("/continue_generation", None) not in events
