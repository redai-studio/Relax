# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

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
    backend._raw_sync_world_size = 1
    backend._raw_target_world_size = 1
    backend._managed_lora_publisher = None
    backend._use_bridge = backend._lora_merge_mode = backend._lora_adapter_mode = False
    backend._group_name = "pp0"
    backend._is_pp_src_rank = True
    backend.args = SimpleNamespace(num_experts=4, train_backend="megatron", qwen_ple_skip_frozen_sync=False)
    backend.param_filter = WeightSyncFilter(backend.args, [])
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


def test_actor_fwd_only_sync_does_not_publish_a_new_weight_version(rollout_backend):
    """Only a rollout publish advances the ordinal generation reports back.

    An actor_fwd-only sync still runs (a failed rollout handshake does not stop
    it), but the rollout engines keep serving the old weights. Counting it
    would label the next generation one version newer than the weights it
    actually used and make every consumption age one too high.
    """
    backend, events, _ = rollout_backend
    # The end-of-push marker to actor_fwd goes through the coordinator.
    backend.coordinator_url = "http://dcs"
    backend.http_client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None))
    backend.update_weights_for_rollout(rollout_only=True)
    assert backend.weight_version == 1
    backend.update_weights_for_rollout(actor_fwd_only=True)
    assert backend.weight_version == 1
    backend.update_weights_for_rollout(rollout_only=True)
    assert backend.weight_version == 2  # not 3: the actor_fwd-only attempt was not a publish


def test_adapter_delta_skip_does_not_publish_a_new_weight_version(rollout_backend):
    """A delta-skipped adapter push publishes nothing, so it must not advance.

    The adapter push is the only transport for a LoRA update; when no adapter
    parameter moved, nothing reaches the rollout engines and generation keeps
    sampling the previous adapter. The call-level advance would otherwise label
    those tokens one version newer and inflate every consumption age by one.

    Runs the real ``_push_lora_adapter_distributed`` with only the collective
    delta decision stubbed, so the skip branch under test is production code.
    """
    backend, events, _ = rollout_backend
    backend._lora_adapter_mode = True
    backend.args.update_weight_buffer_size = 1024
    backend._megatron = SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: iter(()))
    backend._lora_sync = SimpleNamespace(
        base_sync_done=True,
        adapter_loaded=True,
        prev_state=None,
        should_skip=lambda all_params: (True, {"unchanged": True}),
    )
    backend.model = []
    broadcast_calls = []
    backend._batch_request = lambda endpoint, payload=None: broadcast_calls.append(endpoint) or []
    with patch.object(
        device_direct.dist, "broadcast", side_effect=AssertionError("a skipped push must not broadcast")
    ):
        backend.update_weights_for_rollout(rollout_only=True)

    # The rollout pause/resume control-plane calls still happen around a weight
    # sync; what must not happen is any adapter transfer to the engines.
    assert "/update_lora_from_distributed" not in broadcast_calls
    assert "/update_weight_version" not in broadcast_calls
    assert backend.weight_version == 0  # delta-skipped: no new published ordinal


def test_adapter_delta_skip_with_actor_fwd_does_not_advance_either(rollout_backend):
    """A dual-recipient call (rollout + actor_fwd) delta-skips the same way.

    The steady fully-async service check passes ``rollout_only=False`` when
    actor_fwd is healthy, but in adapter mode after the base sync that call
    still skips the rollout base broadcast — the adapter push is the only
    rollout transport. The entry advance must be suppressed on that path too,
    or a skipped push would move ``published_weight_version`` past what the
    engines serve and fresh samples would report lag=1.
    """
    backend, events, _ = rollout_backend
    backend._lora_adapter_mode = True
    backend.args.update_weight_buffer_size = 1024
    backend._megatron = SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: iter(()))
    backend._lora_sync = SimpleNamespace(
        base_sync_done=True,
        adapter_loaded=True,
        prev_state=None,
        should_skip=lambda all_params: (True, {"unchanged": True}),
    )
    backend.model = []
    backend._lora_moe_etp_checked = True
    broadcast_calls = []
    backend._batch_request = lambda endpoint, payload=None: broadcast_calls.append(endpoint) or []
    backend.coordinator_url = "http://dcs"
    backend.http_client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None))
    with patch.object(
        device_direct.dist, "broadcast", side_effect=AssertionError("a skipped push must not broadcast")
    ):
        backend.update_weights_for_rollout(rollout_only=False)

    assert "/update_lora_from_distributed" not in broadcast_calls
    assert "/update_weight_version" not in broadcast_calls
    assert backend.weight_version == 0  # delta-skipped dual-recipient call publishes nothing


def assert_same_dict(actual, expected):
    """Assertion usable inside a ``lambda`` stub: raises unless equal."""
    assert actual == expected
    return None


def _wire_adapter_publish(backend, monkeypatch, *, adapter_loaded, fail_receipt=None):
    """Drive the adapter-publish path with receipts that must actually be
    awaited.

    Returns ``(timeline, requests)`` where ``timeline`` interleaves every HTTP
    fan-out (``("request", endpoint)``) with every ``ray.get`` receipt wait
    (``("await", receipt)``), so a missing wait shows up as ordering, and
    ``requests`` maps endpoint to the last payload sent.
    """
    backend._lora_adapter_mode = True
    backend.args.update_weight_buffer_size = 1024
    backend._megatron = SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: iter(()))
    adapter = {"lora_A.weight": torch.ones(2, 2)}
    backend._lora_sync = SimpleNamespace(
        base_sync_done=True,
        adapter_loaded=adapter_loaded,
        prev_state={"stale": True},
        should_skip=lambda all_params: (False, {}),
        export_local_adapter=lambda all_params: adapter,
        gather_full_adapter=lambda local, all_gather: adapter,
        config_dict=lambda: {"r": 8},
    )
    backend.model = []
    backend.device = torch.device("cpu")
    backend._model_update_groups = object()
    backend.lock = Mock()
    backend.lock.acquire.remote.return_value = "lock_acquired"
    backend.lock.release.remote.return_value = "lock_released"

    # The versioned-hicache namespace must be prepared for the ordinal this
    # call installs, not the pre-publish counter: a first-sync push rides the
    # already-advanced base ordinal, a later adapter publish installs the next
    # one.
    published_ordinal = backend.weight_version if not adapter_loaded else backend.weight_version + 1

    def flush_cache(**kwargs):
        assert kwargs == {"weight_version": str(published_ordinal)}
        return "flush_cache"

    backend.rollout_engines[0].flush_cache.remote.side_effect = flush_cache
    timeline = []
    requests = {}

    def batch_request(endpoint, payload=None, get_rank=False):
        timeline.append(("request", endpoint))
        requests[endpoint] = payload
        return [("receipt", endpoint)]

    backend._batch_request = batch_request

    def fake_get(refs):
        # The lock spin loop reads this result, so pass every value through.
        if isinstance(refs, list) and refs and isinstance(refs[0], tuple) and refs[0][0] == "receipt":
            awaited = refs[0][1]
        elif isinstance(refs, list) and refs and refs[0] == "flush_cache":
            # The flush fans out concurrently and is awaited as one batch.
            awaited = "flush_cache"
        else:
            awaited = refs
        timeline.append(("await", awaited))
        if fail_receipt is not None and awaited == fail_receipt:
            raise RuntimeError(f"{fail_receipt} receipt failed")
        return refs

    monkeypatch.setattr(device_direct.ray, "get", fake_get)
    return timeline, requests


def test_adapter_publish_stamps_the_engine_version(rollout_backend, monkeypatch):
    """A pushed adapter moves the engines' generation label to the new ordinal.

    The adapter payload carries no version field, so the push alone leaves the
    engines labeling generation with the first base ordinal forever while
    ``weight_version`` advances every publish — every consumption age would
    read the publish count too high. The stamp must ride after the engines
    confirm the load (the ordinal describes served weights, not a hope) and
    before generation resumes, inside the lock and the try block so a failure
    keeps the adapter push's fail-every-rank-while-paused contract.

    Enters through ``update_weights_for_rollout`` so the real orchestration
    runs: pause/flush, adapter push, and the resume. The receipts are objects
    ``ray.get`` must unwrap (the lock spin loop reads its return value), so
    an implementation that fires the requests without awaiting engine
    confirmation cannot produce the recorded timeline.
    """
    backend, _, _ = rollout_backend
    backend.weight_version = 3
    timeline, requests = _wire_adapter_publish(backend, monkeypatch, adapter_loaded=True)
    with patch.object(device_direct.dist, "broadcast"):
        backend.update_weights_for_rollout(rollout_only=True)

    # The stamp rides between the load confirmation and the resume, all inside
    # the lock (acquired before /update_lora_from_distributed is even sent).
    assert timeline == [
        ("request", "/pause_generation"),
        ("await", "/pause_generation"),
        ("await", "flush_cache"),
        ("await", "lock_acquired"),
        ("request", "/update_lora_from_distributed"),
        ("await", "/update_lora_from_distributed"),
        ("request", "/update_weight_version"),
        ("await", "/update_weight_version"),
        ("await", "lock_released"),
        ("request", "/continue_generation"),
        ("await", "/continue_generation"),
    ]
    assert requests["/update_weight_version"] == {"new_version": "4", "abort_all_requests": False}
    assert backend._lora_sync.prev_state == {}  # success path stores the fresh snapshot
    assert backend.weight_version == 4
    assert backend.lock.release.remote.called


def test_adapter_publish_with_actor_fwd_advances_once(rollout_backend, monkeypatch):
    """A dual-recipient adapter publish moves the counter by one, not two.

    With actor_fwd healthy the service check passes ``rollout_only=False``, but
    in adapter mode after the base sync that call skips the rollout base
    broadcast and the adapter push is the only rollout transport. The entry
    advance is suppressed on that path, so the publish moves the counter
    exactly one step past what the engines served before: buffered samples at
    the old ordinal must read lag=1, not lag=2.
    """
    backend, _, _ = rollout_backend
    backend.weight_version = 3
    backend._lora_moe_etp_checked = True
    # The dual-recipient call finishes the actor_fwd push with the end-of-sync
    # marker to the coordinator before the adapter publish runs.
    backend.coordinator_url = "http://dcs"
    backend.http_client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None))
    timeline, requests = _wire_adapter_publish(backend, monkeypatch, adapter_loaded=True)
    with (
        patch.object(device_direct.dist, "broadcast"),
        patch.object(device_direct.dist, "all_reduce", lambda *a, **kw: None),
    ):
        backend.update_weights_for_rollout(rollout_only=False)

    assert requests["/update_weight_version"] == {"new_version": "4", "abort_all_requests": False}
    assert backend.weight_version == 4  # one publish: 3 -> 4, not 3 -> 5


def test_adapter_publish_with_param_filter_active_stamps_only_once(rollout_backend, monkeypatch):
    """``param_filter.active`` (Qwen frozen-PLE skip) must not add a second
    stamp to the adapter publish path.

    ``_broadcast_adapter`` is the single confirmed stamp for an adapter
    publish, and a delta-skip stamps nothing — the generic explicit-version
    stamp keyed only on ``param_filter.active`` would re-send the same ordinal
    after every push and also fire on a skipped one, sending control requests
    the publish path already accounted for.
    """
    backend, _, _ = rollout_backend
    backend.weight_version = 3
    backend._lora_moe_etp_checked = True
    backend.coordinator_url = "http://dcs"
    backend.http_client = SimpleNamespace(post=lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None))
    timeline, requests = _wire_adapter_publish(backend, monkeypatch, adapter_loaded=True)
    # The frozen-PLE pattern with both consumers already completed: the
    # entry's ``param_filter.begin`` re-evaluates it and lands on active=True
    # (the all_reduce inside begin is patched to a no-op, leaving ready=1).
    backend.param_filter.patterns.append(re.compile(r"ngram_embedding\.weight$"))
    backend.param_filter.completed.update(("rollout", "raw"))
    with (
        patch.object(device_direct.dist, "broadcast"),
        patch.object(device_direct.dist, "all_reduce", lambda *a, **kw: None),
    ):
        backend.update_weights_for_rollout(rollout_only=False)

    # Exactly one stamp for the publish, inside _broadcast_adapter; the
    # generic explicit-version branch stayed out of the adapter path.
    stamps = [payload for endpoint, payload in requests.items() if endpoint == "/update_weight_version"]
    assert stamps == [{"new_version": "4", "abort_all_requests": False}]
    assert timeline.count(("request", "/update_weight_version")) == 1
    assert backend.weight_version == 4


def test_adapter_stamp_receipt_failure_keeps_generation_paused(rollout_backend, monkeypatch):
    """A failed stamp receipt fails every rank while generation stays paused.

    The stamp is what lets generation labels follow each adapter publish, so a
    stamp the engines never confirmed must not look published: the push error
    is shared to every rank, the lock is still released, and generation is
    never resumed. This test covers the failed receipt and lock release.
    """
    backend, _, _ = rollout_backend
    backend.weight_version = 3
    timeline, _ = _wire_adapter_publish(
        backend, monkeypatch, adapter_loaded=False, fail_receipt="/update_weight_version"
    )
    with (
        patch.object(device_direct.dist, "broadcast"),
        pytest.raises(RuntimeError, match="LoRA adapter push to the rollout engines failed"),
    ):
        backend.update_weights_for_rollout(rollout_only=True)

    # The load was confirmed, but the stamp receipt raised inside the try
    # block, so the push unwound through the finally: the lock is released
    # even though nothing resumes generation afterwards.
    assert timeline == [
        ("request", "/pause_generation"),
        ("await", "/pause_generation"),
        ("await", "flush_cache"),
        ("await", "lock_acquired"),
        ("request", "/update_lora_from_distributed"),
        ("await", "/update_lora_from_distributed"),
        ("request", "/update_weight_version"),
        ("await", "/update_weight_version"),
        ("await", "lock_released"),
    ]
    assert backend.lock.release.remote.called
    assert all(e != ("request", "/continue_generation") for e in timeline)  # generation stays paused
    assert not backend._lora_sync.adapter_loaded  # the receipt failed, so the push never confirmed
    assert backend._lora_sync.prev_state == {"stale": True}  # the failed push stored no snapshot
    assert backend.weight_version == 3  # the stamp failed, so the ordinal never advanced


def test_adapter_first_sync_broadcasts_the_gathered_adapter(rollout_backend, monkeypatch):
    """The first-sync adapter push sends the exported HF-format adapter, not
    raw training params.

    The first push rides the base publication, but what reaches the engines is
    still an adapter payload: the bridge-exported, PP-gathered tensors whose
    names the engine's ``LoRAManager`` can match. Broadcasting the raw
    ``named_params_and_buffers`` dict instead would ship only this rank's TP
    shard under Megatron names (``vp_stages.*.self_attention.linear_qkv.*``)
    the loader cannot resolve, and the first generation batch would fail to
    fill the LoRA buffers.

    The raw params are deliberately distinct from the exported adapter, so an
    implementation that skips the export cannot satisfy the name assertion;
    and the ordinal must move exactly once (the entry base publication), with
    the stamp restating it.
    """
    backend, _, _ = rollout_backend
    backend.weight_version = 0
    raw_params = {
        "vp_stages.0.self_attention.linear_qkv.lora_a": torch.zeros(2, 2),
        "base.weight": torch.ones(1),
    }
    merged_adapter = {"base_model.model.lora_A.weight": torch.full((2, 2), 2.0)}
    backend._lora_adapter_mode = True
    backend.args.update_weight_buffer_size = 1024
    backend._megatron = SimpleNamespace(named_params_and_buffers=lambda *args, **kwargs: iter(raw_params.items()))
    backend._lora_sync = SimpleNamespace(
        base_sync_done=False,
        adapter_loaded=False,
        prev_state=None,
        should_skip=lambda all_params: (False, {}),
        export_local_adapter=lambda all_params: (
            assert_same_dict(all_params, raw_params) or {"local.marker": torch.zeros(1)}
        ),
        gather_full_adapter=lambda local, all_gather: (
            assert_same_dict(local, {"local.marker": torch.zeros(1)}) or merged_adapter
        ),
        config_dict=lambda: {"r": 8},
    )
    backend.model = []
    backend.device = torch.device("cpu")
    backend._model_update_groups = object()
    backend.lock = Mock()
    backend.lock.acquire.remote.return_value = "lock_acquired"
    backend.lock.release.remote.return_value = "lock_released"
    timeline, requests = [], {}

    def batch_request(endpoint, payload=None, get_rank=False):
        timeline.append(("request", endpoint))
        requests[endpoint] = payload
        return [("receipt", endpoint)]

    backend._batch_request = batch_request
    monkeypatch.setattr(device_direct.ray, "get", lambda refs: refs)
    with patch.object(device_direct.dist, "broadcast"):
        backend.update_weights_for_rollout(rollout_only=True)

    payload = requests["/update_lora_from_distributed"]
    assert payload["names"] == list(merged_adapter)  # the gathered adapter, not raw params
    assert payload["shapes"] == [[2, 2]]
    # The first-sync push rides the base publication: the entry advanced once
    # (0 -> 1) and the stamp restates it — no second advance.
    assert requests["/update_weight_version"] == {"new_version": "1", "abort_all_requests": False}
    assert backend.weight_version == 1
    assert backend._lora_sync.adapter_loaded  # the push confirmed, adapter mode is live
    assert backend._lora_sync.prev_state == {}  # the fresh snapshot backed the next delta-skip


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


def test_direct_rollout_control_keeps_credentials_out_of_topology(monkeypatch):
    cls = device_direct.RolloutEngine.__ray_metadata__.modified_class
    node = {"ip": "127.0.0.1", "port": 30001}
    headers = {"Authorization": "Bearer unit-test"}
    engine = cls(0, node, headers, api_key="unit-test-client")
    get = Mock()
    monkeypatch.setattr(device_direct.requests, "get", get)
    engine.get_server_info()
    get.assert_called_once_with(
        "http://127.0.0.1:30001/get_server_info", timeout=10.0, headers={"Authorization": "Bearer unit-test-client"}
    )
    post = Mock()
    monkeypatch.setattr(device_direct.requests, "post", post)
    engine.make_request("/init_weights_update_group", {"group_name": "weights"})
    post.assert_called_once_with(
        "http://127.0.0.1:30001/init_weights_update_group", json={"group_name": "weights"}, headers=headers
    )
    assert engine.node_info == {"ip": "127.0.0.1", "port": 30001}


@pytest.mark.parametrize("generate", [False, True])
def test_rollout_health_can_probe_without_generating(monkeypatch, generate):
    cls = device_direct.RolloutEngine.__ray_metadata__.modified_class
    engine = cls.__new__(cls)
    engine.base_url = "http://engine"
    request = Mock()
    request.return_value.json.return_value = {"internal_states": [{"ok": True}]}
    monkeypatch.setattr(device_direct.requests, "get", request)
    assert engine.health(timeout=7, generate=generate)
    request.assert_called_once_with(f"http://engine/{'health_generate' if generate else 'get_server_info'}", timeout=7)


def test_rollout_health_rejects_empty_internal_states_from_server_info(monkeypatch):
    cls = device_direct.RolloutEngine.__ray_metadata__.modified_class
    engine = cls.__new__(cls)
    engine.rank = 0
    engine.base_url = "http://engine"
    request = Mock()
    request.return_value.json.return_value = {"internal_states": []}
    monkeypatch.setattr(device_direct.requests, "get", request)
    with pytest.raises(RuntimeError, match="empty internal_states"):
        engine.health(timeout=5, generate=False)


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


def test_steady_reuse_uses_lightweight_healthcheck_and_avoids_duplicate_create(monkeypatch):
    backend = object.__new__(device_direct.DeviceDirectBackend)
    backend.args = SimpleNamespace(
        rollout_num_gpus_per_engine=1,
        hybrid=False,
        offload_rollout=False,
        train_backend="megatron",
        qwen_ple_skip_frozen_sync=False,
    )
    backend._megatron = SimpleNamespace(
        mpu=SimpleNamespace(
            get_data_parallel_rank=lambda **_kw: 0,
            get_tensor_model_parallel_rank=lambda: 0,
            get_pipeline_model_parallel_rank=lambda: 0,
        )
    )
    backend.param_filter = WeightSyncFilter(backend.args, [])
    backend.role_info = object()
    backend.rollout_topology = {}
    backend.rollout_engines = {}
    backend._model_update_groups = None
    backend._rollout_topology_signature = None

    calls = {"create": 0, "health_generate": [], "rebuild": 0}
    killed = []
    topo = {"nodes": {"rollout": {"0": {"ip": "127.0.0.1", "port": 8000, "metadata": {"num_gpus_per_engine": 1}}}}}
    backend._create_rollout_engines = lambda t: (
        calls.__setitem__("create", calls["create"] + 1),
        backend.rollout_engines.update({int(k): Mock() for k in t}),
    )
    backend._healthcheck_rollout_engines = lambda timeout_seconds=5, *, generate=None: (
        calls["health_generate"].append(generate) or set()
    )

    def fake_rebuild():
        calls["rebuild"] += 1
        backend._model_update_groups = object()
        backend._rollout_topology_signature = backend._rollout_topology_signature_of(backend.rollout_topology)

    backend._rebuild_rollout_process_group = fake_rebuild
    monkeypatch.setattr(device_direct.ray, "kill", lambda actor, **_kw: killed.append(actor))
    monkeypatch.setattr(device_direct, "get_gloo_group", lambda: object())
    monkeypatch.setattr(device_direct.dist, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(device_direct.dist, "get_world_size", lambda *a, **kw: 1)
    monkeypatch.setattr(device_direct.dist, "all_gather_object", lambda out, val, **kw: out.__setitem__(0, val))
    monkeypatch.setattr(device_direct.dist, "broadcast_object_list", lambda *a, **kw: None)

    # First sync: cold connect probes generate=None and creates engines once (no duplicate rebuild teardown).
    backend.init_process_group_for_rollout(topo)
    assert calls == {"create": 1, "health_generate": [None], "rebuild": 1}
    assert killed == []

    # Second sync with unchanged topology: lightweight generate=False healthcheck and no rebuild.
    backend.init_process_group_for_rollout(topo)
    assert calls == {"create": 1, "health_generate": [None, False], "rebuild": 1}
    assert killed == []
