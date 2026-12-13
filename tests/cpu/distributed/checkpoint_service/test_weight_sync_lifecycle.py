# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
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
    backend = Mock()
    backend.update_weights_for_rollout.return_value = ["A"] if rank == 0 else []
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
    monkeypatch.setattr(engine_module.dist, "all_gather_object", Mock(side_effect=AssertionError("duplicate gather")))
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
    backend.args = SimpleNamespace(num_experts=4, qwen_ple_skip_frozen_sync=False)
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend.quantization_config = None
    backend.rollout_engines = {0: Mock()}
    backend.rollout_topology = {0: {"metadata": {"actor_id": "A", "weight_versioned_hicache": True}}}
    events = []
    backend._named_params_and_buffers = lambda **kw: iter(())
    backend._run_expert_pass = lambda **kw: events.append("push")
    backend._batch_request = lambda endpoint, payload=None: events.append((endpoint, payload)) or [endpoint]

    def flush(**kwargs):
        metadata = backend.rollout_topology.get(0, {}).get("metadata", {})
        expected = {"weight_version": str(backend.weight_version)} if metadata.get("weight_versioned_hicache") else {}
        assert kwargs == expected
        events.append("flush")

    backend.rollout_engines[0].flush_cache.remote.side_effect = flush
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda **kw: 1)
    monkeypatch.setattr(
        device_direct.dist, "all_gather_object", Mock(side_effect=lambda out, ids, **kw: out.__setitem__(0, ids))
    )
    monkeypatch.setattr(device_direct.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *a, **kw: None)
    monkeypatch.setattr(device_direct.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: object())
    monkeypatch.setattr(engine_module, "get_gloo_group", device_direct.get_gloo_group)
    awaited = []
    monkeypatch.setattr(device_direct.ray, "get", lambda refs: awaited.append(refs))
    monkeypatch.setattr(device_direct.device_module, "empty_cache", lambda: None)
    return backend, events, awaited


@pytest.mark.parametrize("quant_method", [None, "compressed-tensors"])
@pytest.mark.parametrize("actor_fwd_only", [False, True])
def test_dcs_quantized_rollout_restores_and_repacks_before_resume(rollout_backend, quant_method, actor_fwd_only):
    backend, events, awaited = rollout_backend
    backend.quantization_config = {"quant_method": quant_method} if quant_method else None
    recipients = backend.update_weights_for_rollout(rollout_only=True, actor_fwd_only=actor_fwd_only)
    assert recipients == ([] if actor_fwd_only else ["A"])
    assert device_direct.dist.all_gather_object.call_count == (0 if actor_fwd_only else 1)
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
    assert backend.update_weights_for_rollout(rollout_only=True) == []
    assert len([e for e in events if isinstance(e, tuple) and e[0] == "/post_process_weights"]) == 2
    assert backend._lora_sync.base_sync_done
    events.clear()
    assert backend.update_weights_for_rollout(rollout_only=True) == []
    assert events == [("/pause_generation", None), "flush", "adapter", ("/continue_generation", None)]
    device_direct.dist.all_gather_object.assert_not_called()


@pytest.mark.parametrize("rank", [0, 2])
@pytest.mark.parametrize(
    "receivers",
    [
        ({"A"}, {"A"}),
        ({"A"}, {"B"}),
        ({"A", "B"}, {"B"}),
        (set(), set()),
        ({None}, {None}),
        ({"A", None}, {"A"}),
    ],
)
def test_agentic_publication_requires_complete_receivers_before_resume(rollout_backend, monkeypatch, receivers, rank):
    from ray import serve

    from relax.agentic.weight_audit import PublicationLedger, consumption_snapshot

    backend, events, _ = rollout_backend
    backend.args.use_agentic_rollout = True
    backend._is_pp_src_rank = rank == 0
    backend.rollout_topology = {i: {"metadata": {"actor_id": actor_id}} for i, actor_id in enumerate(receivers[0])}
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda *a, **kw: rank)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda **kw: 3)
    gathered = []

    def gather(out, local, **kwargs):
        gathered.append(local)
        out[:] = [*receivers, None]

    monkeypatch.setattr(device_direct.dist, "all_gather_object", gather)
    ledger = PublicationLedger()
    ledger.record("policy", 1, "0")
    if rank == 0:
        backend._agentic_publication = ("policy", 1, "0")

    def publish(epoch, sequence, version):
        events.append("publish")
        ledger.record(epoch, sequence, version)
        return Mock()

    handle = Mock()
    handle.record_publication.remote.side_effect = publish
    monkeypatch.setattr(serve, "get_app_handle", lambda name: handle)
    recipients = backend.update_weights_for_rollout(rollout_only=True)
    expected_recipients = sorted(actor_id for actor_id in set.intersection(*receivers) if actor_id)
    assert recipients == (expected_recipients if rank == 0 else [])
    valid = bool(receivers[0]) and None not in receivers[0] and receivers[0] == receivers[1]
    if valid and rank == 0:
        assert consumption_snapshot(backend)["sequence"] == ledger.sequence == 2
        assert events.index("push") < events.index("publish") < events.index(("/continue_generation", None))
    else:
        assert ledger.sequence == 1
        assert consumption_snapshot(backend) == {"audit_valid": False}
    assert gathered == [receivers[0] if rank == 0 else None]
    if not valid:
        # A later healthy topology cannot make stale completion snapshots comparable again.
        receivers = ({"A"}, {"A"})
        backend.rollout_topology = {0: {"metadata": {"actor_id": "A"}}}
        backend.update_weights_for_rollout(rollout_only=True)
        assert ledger.sequence == 1
        assert consumption_snapshot(backend) == {"audit_valid": False}


def test_dcs_client_reuses_backend_receiver_snapshot(rollout_backend, monkeypatch):
    backend, events, _ = rollout_backend
    backend.rollout_topology[1] = {"metadata": {"actor_id": "B"}}
    backend.init_process_group_for_rollout = Mock()
    client = engine_module.CheckpointEngineClient(
        args=backend.args, coordinator_url="http://dcs", role="actor", rank=0
    )
    client._backend = backend
    response = Mock()
    response.json.return_value = {"nodes": {"rollout": backend.rollout_topology}}
    client._http_client = SimpleNamespace(get=AsyncMock(return_value=response))
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda **kw: 3)
    gather = Mock(side_effect=lambda out, ids, **kw: out.__setitem__(slice(None), [{"A", "B"}, {"B"}, None]))
    monkeypatch.setattr(device_direct.dist, "all_gather_object", gather)

    assert asyncio.run(client.update_weights_for_rollout(rollout_only=True, expected_rollout_actor_ids=["B"])) == ["B"]
    gather.assert_called_once()
    assert events[-1] == ("/continue_generation", None)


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
    "recipients,expected,rank,incomplete",
    [
        (["A", "B"], ["A", "B"], 0, False),
        (["A"], ["A", "B"], 0, True),
        (["A", "B", "C"], ["A", "B"], 0, True),
        ([], [], 0, True),
        ([], ["A", "B"], 1, True),
    ],
)
def test_replacement_sync_requires_exact_confirmed_recipients(monkeypatch, recipients, expected, rank, incomplete):
    client = engine_module.CheckpointEngineClient(
        args=SimpleNamespace(), coordinator_url="http://dcs", role="actor", rank=rank
    )
    topology = {"nodes": {"rollout": {"0": {"metadata": {"actor_id": "A"}}}}}
    response = Mock()
    response.json.return_value = topology
    client._http_client = SimpleNamespace(get=AsyncMock(return_value=response))
    client._backend = Mock(_lora_adapter_mode=False)
    client._backend.update_weights_for_rollout.return_value = recipients
    group = object()
    monkeypatch.setattr(engine_module, "get_gloo_group", lambda: group)
    monkeypatch.setattr(engine_module.dist, "get_rank", lambda **kw: rank)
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
