# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter
from relax.backends.megatron.weight_update.utils import validate_colocate_ipc_completion
from relax.backends.sglang.weight_loader import NATIVE_SYNC_FENCE_LOADER


def _receiver(**overrides):
    return {
        "device": "cuda",
        "is_cuda": True,
        "tp_size": 2,
        "custom_weight_loader": [NATIVE_SYNC_FENCE_LOADER],
        "speculative_algorithm": "EAGLE",
    } | overrides


@pytest.mark.parametrize(
    "offsets,receiver_overrides",
    [
        pytest.param([0, 0], {}, id="overlapping-senders"),
        pytest.param([0, 5], {}, id="receiver-outside-actor-world"),
        pytest.param([0, 3], {}, id="cross-node-senders"),
        pytest.param([0, 4], {"is_cuda": False}, id="rocm-reports-cuda-device"),
        pytest.param([0, 4], {"tp_size": 1}, id="mismatched-receiver-tp"),
        pytest.param([0, 4], {"custom_weight_loader": []}, id="missing-fence-loader"),
    ],
)
def test_validate_colocate_ipc_completion_requires_each_receivers_contract(offsets, receiver_overrides):
    reason = validate_colocate_ipc_completion(
        ["a", "a", "b", "b", "c", "c"],
        ["a", "c"],
        [2, 2],
        offsets,
        [_receiver(), _receiver(**receiver_overrides)],
        2,
    )
    assert reason is not None


@pytest.fixture
def sync():
    pytest.importorskip("megatron.core", reason="Weight sync requires Megatron Core", exc_type=ImportError)
    pytest.importorskip("sglang.srt.utils", reason="Weight sync requires SGLang serialization", exc_type=ImportError)
    from relax.backends.megatron.weight_update import update_weight_from_tensor

    return update_weight_from_tensor


@pytest.fixture
def local_actor(sync, monkeypatch):
    """Use production connection and update flow with local transport
    substitutes."""
    updater = sync.UpdateWeightFromTensor.__new__(sync.UpdateWeightFromTensor)
    updater.actor_weight_retention_requested = updater.actor_weight_retention_enabled = False
    updater.lora_enabled = updater._route_experts = False
    updater._ipc_placement = updater._ipc_gather_group = updater._ipc_gather_src = updater._ipc_engine = None
    updater.quantization_config = None
    updater.weight_version = 0
    updater.weights_getter = lambda: {}
    updater.rollout_engines, updater.distributed_rollout_engines = [], []
    updater.args = SimpleNamespace(
        rollout_num_gpus_per_engine=2,
        colocate=True,
        offload_train=False,
        train_backend="megatron",
        qwen_ple_skip_frozen_sync=False,
    )
    updater._hf_weight_iterator = SimpleNamespace(
        param_filter=WeightSyncFilter(updater.args, []),
        get_hf_weight_chunks=lambda _: iter([[("weight", object())]]),
    )
    updater._send_hf_params = Mock(return_value=(["bucket-ack"], None))
    collect = Mock()
    monkeypatch.setattr(sync.torch.cuda, "ipc_collect", collect)
    monkeypatch.setattr(sync.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sync.device_utils, "get_accelerator_type", lambda: sync.device_utils.AcceleratorType.CUDA)
    monkeypatch.setattr(sync.device_utils, "maybe_backend_barrier_on_weight_chunk", lambda **kwargs: None)
    monkeypatch.setattr(sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(sync.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(sync.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(sync.dist, "new_group", Mock(return_value="ipc"))
    monkeypatch.setattr(sync.dist, "barrier", Mock())
    monkeypatch.setattr(sync.dist, "all_reduce", Mock())
    monkeypatch.setattr(sync.dist, "broadcast_object_list", Mock())

    def gather_actor_nodes(out, local, *, group):
        if not isinstance(local, tuple):
            out[:] = [local] * len(out)
            return
        _, *state = local
        out[:] = [(node, *state) for node in ["a", "a", "b", "b"]]

    monkeypatch.setattr(sync.dist, "all_gather_object", gather_actor_nodes)
    monkeypatch.setattr(sync.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "a"))
    monkeypatch.setattr(sync.ray, "get", lambda refs: refs)
    monkeypatch.setattr(sync.MultiprocessingSerializer, "serialize", Mock(return_value="empty"))
    return updater, collect


def _engine():
    engine = Mock()
    engine.get_pid_and_node_id.remote.return_value = {"node_id": "a"}
    engine.get_expert_weight_sync_layout.remote.return_value = _receiver()
    engine.update_weights_from_tensor.remote.return_value = {"success": True}
    return engine


@pytest.mark.parametrize("failure", ["missing_fence", "rpc_failure"])
def test_partial_colocate_automatically_reclaims_and_rechecks_on_reconnect(sync, local_actor, failure):
    updater, collect = local_actor
    first, replacement = _engine(), _engine()
    updater.connect_rollout_engines([first], None, [2], [0])
    updater.update_weights()
    first.get_expert_weight_sync_layout.remote.assert_called_once_with()
    first.update_weights_from_tensor.remote.assert_called_once_with(
        serialized_named_tensors=["empty", "empty"],
        load_format=NATIVE_SYNC_FENCE_LOADER,
        flush_cache=False,
    )
    collect.assert_called_once_with()

    if failure == "missing_fence":
        replacement.get_expert_weight_sync_layout.remote.return_value = _receiver(custom_weight_loader=[])
    else:
        replacement.get_expert_weight_sync_layout.remote.side_effect = RuntimeError("receiver query failed")
    collect.reset_mock()
    updater.connect_rollout_engines([replacement], None, [2], [0])
    updater.update_weights()
    replacement.get_expert_weight_sync_layout.remote.assert_called_once_with()
    replacement.update_weights_from_tensor.remote.assert_not_called()
    replacement.continue_generation.remote.assert_called_once_with()
    collect.assert_not_called()
    sync.dist.new_group.assert_called_once_with(ranks=[0, 1], backend="gloo")


@pytest.mark.parametrize("failure", ["non_cuda", "peer_not_ready"])
def test_partial_colocate_skips_reclaim_when_an_actor_lacks_cuda(sync, local_actor, monkeypatch, failure):
    updater, collect = local_actor
    engine = _engine()
    if failure == "non_cuda":
        monkeypatch.setattr(sync.device_utils, "get_accelerator_type", lambda: sync.device_utils.AcceleratorType.NPU)
    else:

        def peer_not_ready(readiness, *, op, group):
            assert op == sync.dist.ReduceOp.MIN and group == "gloo"
            readiness.zero_()

        monkeypatch.setattr(sync.dist, "all_reduce", peer_not_ready)

    updater.connect_rollout_engines([engine], None, [2], [0])
    updater.update_weights()
    engine.get_expert_weight_sync_layout.remote.assert_not_called()
    engine.update_weights_from_tensor.remote.assert_not_called()
    engine.continue_generation.remote.assert_called_once_with()
    collect.assert_not_called()


@pytest.mark.parametrize(
    "protocol",
    [
        {"use_distribute": True},
        {"_use_shard_p2p": True},
        {"actor_weight_retention_enabled": True},
        {"_route_experts": True},
        {"lora_enabled": True, "lora_adapter_mode": True},
    ],
)
def test_colocate_ipc_negotiation_skips_other_weight_update_protocols(sync, local_actor, protocol):
    updater, _ = local_actor
    engine = _engine()
    updater.use_distribute = False
    updater.rollout_engines = [engine]
    for name, value in protocol.items():
        setattr(updater, name, value)

    updater._configure_colocate_ipc_reclaim(["a", "a", "b", "b"], ["a"], [2], [0])
    engine.get_expert_weight_sync_layout.remote.assert_not_called()
    sync.dist.all_reduce.assert_not_called()


@pytest.mark.parametrize("direct_query_fails", [False, True])
def test_colocate_ipc_reuses_direct_expert_receiver_query_within_connection(sync, local_actor, direct_query_fails):
    updater, collect = local_actor
    configure_direct = Mock(return_value=False)
    updater._hf_weight_iterator = SimpleNamespace(
        param_filter=WeightSyncFilter(updater.args, []),
        get_hf_weight_chunks=lambda _: iter([[("weight", object())]]),
        configure_direct_experts=configure_direct,
        _bf16_expert_buckets=True,
    )
    engine = _engine()
    if direct_query_fails:
        # First query (direct experts) fails; IPC reclaim retries independently and succeeds.
        engine.get_expert_weight_sync_layout.remote.side_effect = [RuntimeError("transient"), _receiver()]
    else:
        # Receiver lacks direct-expert geometry but still advertises the generic IPC fence loader.
        engine.get_expert_weight_sync_layout.remote.return_value = _receiver()

    updater.connect_rollout_engines([engine], None, [2], [0])
    updater.update_weights()
    expected_queries = 2 if direct_query_fails else 1
    assert engine.get_expert_weight_sync_layout.remote.call_count == expected_queries
    assert updater._direct_expert_layout is None
    assert updater._colocate_ipc_reclaim is True
    engine.update_weights_from_tensor.remote.assert_called_once_with(
        serialized_named_tensors=["empty", "empty"],
        load_format=NATIVE_SYNC_FENCE_LOADER,
        flush_cache=False,
    )
    collect.assert_called_once_with()


@pytest.mark.parametrize("with_direct_experts", [False, True])
def test_colocate_ipc_recovers_after_transient_weight_retention_probe_failure(sync, local_actor, with_direct_experts):
    updater, collect = local_actor
    updater.actor_weight_retention_requested = True
    updater.actor_weight_retention_fallback_reason = None
    updater.args.use_direct_gpu_weight_sync = True
    if with_direct_experts:
        updater._hf_weight_iterator = SimpleNamespace(
            param_filter=WeightSyncFilter(updater.args, []),
            get_hf_weight_chunks=lambda _: iter([[("weight", object())]]),
            configure_direct_experts=Mock(return_value=False),
            _bf16_expert_buckets=True,
        )
    engine = _engine()
    # Retention probe fails transiently and returns []; later negotiation must not treat [] as a valid layout.
    engine.get_expert_weight_sync_layout.remote.side_effect = [RuntimeError("transient"), _receiver()]

    updater.connect_rollout_engines([engine], None, [2], [0])
    updater.update_weights()
    assert not updater.actor_weight_retention_enabled
    assert updater._colocate_ipc_reclaim is True
    assert engine.get_expert_weight_sync_layout.remote.call_count == 2
    engine.update_weights_from_tensor.remote.assert_called_once_with(
        serialized_named_tensors=["empty", "empty"],
        load_format=NATIVE_SYNC_FENCE_LOADER,
        flush_cache=False,
    )
    collect.assert_called_once_with()
