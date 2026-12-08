# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise routed IPC error handling without connecting to Ray."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter


@pytest.fixture
def module():
    pytest.importorskip("megatron.core", reason="tensor weight updates require Megatron Core", exc_type=ImportError)
    pytest.importorskip(
        "sglang.srt.utils", reason="tensor weight updates require SGLang serialization", exc_type=ImportError
    )
    from relax.backends.megatron.weight_update import update_weight_from_tensor

    return update_weight_from_tensor


def test_cpu_snapshot_recovery_reconnects_after_receiver_loses_fence(module, monkeypatch):

    updater = object.__new__(module.UpdateWeightFromTensor)
    updater.args = SimpleNamespace(rollout_num_gpus_per_engine=1, offload_train=False, use_direct_gpu_weight_sync=True)
    updater.actor_weight_retention_requested = updater.actor_weight_retention_enabled = True
    updater._hf_weight_iterator = SimpleNamespace(param_filter=WeightSyncFilter(updater.args, []))
    updater.lora_enabled = updater._route_experts = False
    updater.actor_weight_retention_fallback_reason = updater.quantization_config = None
    updater._ipc_placement = updater._ipc_gather_group = updater._ipc_gather_src = updater._ipc_engine = None
    updater._model_update_groups = None
    updater._configure_direct_experts = Mock()
    replacement = Mock()
    replacement.get_pid_and_node_id.remote.return_value = {"node_id": "local"}
    replacement.get_expert_weight_sync_layout.remote.return_value = {"device": "cuda", "tp_size": 1}
    monkeypatch.setattr(module.ray, "get", lambda refs: refs)
    monkeypatch.setattr(module.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "local"))
    monkeypatch.setattr(module, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(module.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(module.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(module.dist, "broadcast_object_list", Mock())
    monkeypatch.setattr(module.dist, "all_gather_object", lambda out, local, **kw: out.__setitem__(0, local))
    monkeypatch.setattr(module.dist, "new_group", Mock(return_value="ipc"))
    with pytest.raises(RuntimeError, match="lost its capability"):
        updater.connect_rollout_engines([replacement], None, [1], [0])
    updater.prepare_for_recovery([replacement], None, [1], [0])
    assert updater._ipc_engine is replacement
    assert not updater.actor_weight_retention_enabled


@pytest.mark.parametrize("failure", [False, True, "exception"])
def test_routed_ipc_wait_checks_receiver_results(module, failure):
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = True
    group = object()
    get = (
        Mock(side_effect=RuntimeError("RPC failed"))
        if failure == "exception"
        else Mock(return_value=[{"success": not failure}])
    )

    def collect(errors, local, group):
        errors[:] = [local, None]

    with (
        patch.object(module.ray, "get", get),
        patch.object(module, "get_gloo_group", return_value=group),
        patch.object(module.dist, "all_reduce") as reduce,
        patch.object(module.dist, "get_world_size", return_value=2),
        patch.object(module.dist, "all_gather_object", side_effect=collect),
    ):
        if failure:
            with pytest.raises(RuntimeError, match="Routed weight load failed"):
                updater._wait_for_ipc([object()])
        else:
            updater._wait_for_ipc([object()])
        assert reduce.call_args.kwargs["group"] is group
        assert reduce.call_args.args[0].device.type == "cpu"


def test_routed_ipc_empty_rank_propagates_peer_failure(module):
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = True
    with (
        patch.object(module.ray, "get") as get,
        patch.object(module, "get_gloo_group"),
        patch.object(module.dist, "all_reduce", side_effect=lambda tensor, **kw: tensor.fill_(1)),
        patch.object(module.dist, "get_world_size", return_value=2),
        patch.object(
            module.dist, "all_gather_object", side_effect=lambda errors, local, **kw: errors.__setitem__(1, "bad load")
        ),
    ):
        with pytest.raises(RuntimeError, match="bad load"):
            updater._wait_for_ipc([])
        get.assert_not_called()


def test_legacy_ipc_wait_does_not_add_collectives(module):
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = False
    with patch.object(module.ray, "get") as get, patch.object(module.dist, "all_reduce") as reduce:
        updater._wait_for_ipc([])
        get.assert_not_called()
        updater._wait_for_ipc(["ref"])
        get.assert_called_once_with(["ref"])
        reduce.assert_not_called()


@pytest.mark.parametrize("fail_load", [False, True, "conversion", "dispatch"])
@pytest.mark.parametrize("mode", ["disabled", "colocate", "hybrid"])
@pytest.mark.parametrize("automatic_bf16", [False, True])
def test_routed_update_publishes_version_only_after_all_loads(module, fail_load, mode, automatic_bf16):

    events = []
    engine = Mock()
    for method in (
        "pause_generation",
        "flush_cache",
        "post_process_weights",
        "begin_weight_update",
        "end_weight_update",
        "update_weight_version",
        "continue_generation",
    ):
        getattr(engine, method).remote.side_effect = lambda _method=method, **kw: (
            events.append((_method, kw)) or {"success": True}
        )
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = True
    updater.args = SimpleNamespace(inference_recovery=mode != "disabled", colocate=True, hybrid=mode == "hybrid")
    updater._auto_expert_routing = automatic_bf16
    updater.lora_enabled = updater.lora_merge_mode = False
    updater.rollout_engines, updater.distributed_rollout_engines = [engine], []
    updater.weight_version = 0
    updater.weights_getter = lambda: {}
    completed_reads = []

    def chunks(weights):
        yield []
        if fail_load == "conversion":
            assert completed_reads == [True]
            raise RuntimeError("next conversion failed")
        yield []

    def get(refs):
        if isinstance(refs, list) and any(result.get("payload") for result in refs):
            completed_reads.append(True)
        return refs

    updater._hf_weight_iterator = SimpleNamespace(
        get_hf_weight_chunks=chunks, param_filter=WeightSyncFilter(updater.args, [])
    )

    def send(tensors, *, dispatch_errors=None, pack_error_group=None):
        events.append(("send", {}))
        if fail_load == "dispatch":
            dispatch_errors.append("dispatch failed")
        return [{"success": fail_load is not True, "payload": True}], None

    updater._send_hf_params = send
    with (
        patch.object(module.ray, "get", side_effect=get),
        patch.object(module.dist, "get_rank", return_value=0),
        patch.object(module.dist, "all_reduce"),
        patch.object(module.dist, "barrier"),
        patch.object(module.dist, "get_world_size", return_value=1),
        patch.object(module.dist, "all_gather_object", side_effect=lambda out, local, **kw: out.__setitem__(0, local)),
        patch.object(module, "get_gloo_group"),
        patch.object(module.device_utils, "maybe_backend_barrier_on_weight_chunk"),
    ):
        if fail_load:
            with pytest.raises(
                RuntimeError,
                match="next conversion failed" if fail_load == "conversion" else "Routed weight load failed",
            ):
                updater.update_weights()
            assert sum(name == "send" for name, _ in events) == 1
            assert not engine.update_weight_version.remote.called
            assert not engine.continue_generation.remote.called
            if fail_load == "dispatch":
                assert completed_reads == [True]
        else:
            updater.update_weights()
            expected = [
                "pause_generation",
                "flush_cache",
                "begin_weight_update" if automatic_bf16 else "post_process_weights",
                "send",
                "send",
                "end_weight_update" if automatic_bf16 else "post_process_weights",
                "update_weight_version",
                "continue_generation",
            ]
            if mode == "colocate":
                expected.remove("continue_generation")
            assert [name for name, _ in events] == expected
            if not automatic_bf16:
                assert events[2][1]["restore_weights_before_load"] is True
                assert events[5][1]["post_process_quantization"] is True
            engine.update_weight_version.remote.assert_called_once_with(weight_version="1")


@pytest.mark.parametrize("failure", [None, "fence", "repack"])
def test_retained_sync_drains_ipc_before_fencing_and_closing(module, monkeypatch, failure):

    import torch

    events = []
    engine = Mock()
    data_acks = ("first_ack", "second_ack")
    pending_acks = iter(data_acks)

    def record(method, success=True):
        events.append(method)
        return {"success": success}

    for method in ("pause_generation", "flush_cache", "begin_weight_update", "end_weight_update"):
        getattr(engine, method).remote.side_effect = lambda name=method, **kw: record(name)
    engine.post_process_weights.remote.side_effect = lambda **kw: record(
        "restore" if kw["restore_weights_before_load"] else "repack",
        kw["restore_weights_before_load"] or failure != "repack",
    )

    def receive(**kwargs):
        if kwargs["load_format"] == module.NATIVE_SYNC_FENCE_LOADER:
            return record("fence", failure != "fence")
        events.append("send")
        return next(pending_acks)

    engine.update_weights_from_tensor.remote.side_effect = receive
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = updater.lora_enabled = updater.use_distribute = False
    updater.quantization_config = {"quant_method": "compressed-tensors"}
    updater.args = SimpleNamespace(rollout_num_gpus_per_engine=1, update_weight_buffer_size=16)
    updater.rollout_engines, updater.distributed_rollout_engines = [engine], []
    updater.weight_version = 0
    updater.weights_getter = Mock(side_effect=AssertionError("retained sync read CPU backup"))
    updater._ipc_engine, updater._ipc_gather_src, updater._ipc_gather_group = engine, 0, object()
    chunk = [("weight", torch.ones(1))]
    updater._hf_weight_iterator = SimpleNamespace(
        get_hf_weight_chunks=lambda *a, **kw: iter([chunk, chunk]), param_filter=WeightSyncFilter(updater.args, [])
    )

    monkeypatch.setattr(module.ray, "get", lambda refs: [record(ref) if ref in data_acks else ref for ref in refs])
    monkeypatch.setattr(module, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(module.MultiprocessingSerializer, "serialize", Mock(return_value="empty"))
    monkeypatch.setattr(module, "get_gloo_group", lambda: None)
    monkeypatch.setattr(module.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(module.dist, "get_world_size", lambda *_: 1)
    monkeypatch.setattr(
        module.dist, "gather_object", lambda value, object_gather_list, **kw: object_gather_list.__setitem__(0, value)
    )
    monkeypatch.setattr(module.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(module.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(module.dist, "all_gather_object", lambda out, value, **kw: out.__setitem__(0, value))
    monkeypatch.setattr(module.device_utils, "maybe_backend_barrier_on_weight_chunk", lambda *a, **kw: None)
    if failure is None:
        updater.update_weights(live_weights={}, backup_done=object())
    else:
        with pytest.raises(RuntimeError, match="Routed weight load failed"):
            updater.update_weights(live_weights={}, backup_done=object())
    expected = [
        "pause_generation",
        "flush_cache",
        "restore",
        "begin_weight_update",
        "send",
        "send",
        *data_acks,
        "fence",
    ]
    if failure != "fence":
        expected.append("repack")
    if failure is None:
        expected.append("end_weight_update")
    assert events == expected
    module.MultiprocessingSerializer.serialize.assert_called_with([], output_str=True)
    engine.update_weights_from_tensor.remote.assert_called_with(
        serialized_named_tensors=["empty"], load_format=module.NATIVE_SYNC_FENCE_LOADER, flush_cache=False
    )
    engine.continue_generation.remote.assert_not_called()


@pytest.mark.parametrize("case", ["producer", "peer", "rejected_fence"])
@pytest.mark.parametrize("debug", [False, True])
def test_standard_colocate_reclaims_only_after_receiver_fence(module, monkeypatch, case, debug):
    from weakref import ref

    class Chunk(list):
        pass

    rank = int(case == "peer")
    events, exported = [], []
    engine = Mock()
    for method in (
        "pause_generation",
        "flush_cache",
        "begin_weight_update",
        "end_weight_update",
        "continue_generation",
    ):
        getattr(engine, method).remote.side_effect = lambda name=method: events.append(name) or {"success": True}

    def chunks(_weights):
        chunk = Chunk()
        exported.append(ref(chunk))
        yield chunk

    def fence(**kwargs):
        assert kwargs["load_format"] == module.NATIVE_SYNC_FENCE_LOADER
        assert "weight_version" not in kwargs
        return "fence"

    def get(refs):
        if isinstance(refs, str):
            refs = [refs]
        results = []
        for item in refs:
            if isinstance(item, str):
                events.append(item)
                results.append({"success": item != "fence" or case != "rejected_fence"})
            else:
                results.append(item)
        return results

    def collect():
        assert exported and exported[0]() is None
        events.append("reclaim")

    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = updater.lora_enabled = updater.use_distribute = False
    updater._ipc_engine = engine if rank == 0 else None
    updater.quantization_config = None
    updater.args = SimpleNamespace(rollout_num_gpus_per_engine=1, colocate=True)
    updater.rollout_engines, updater.distributed_rollout_engines = [engine], []
    updater.weight_version = 0
    updater.weights_getter = lambda: {}
    updater._hf_weight_iterator = SimpleNamespace(
        get_hf_weight_chunks=chunks, param_filter=WeightSyncFilter(updater.args, [])
    )
    updater._send_hf_params = lambda *args, **kwargs: (["bucket_ack"] if rank == 0 else [], None)
    engine.update_weights_from_tensor.remote.side_effect = fence
    monkeypatch.setenv("RELAX_COLOCATE_IPC_RECLAIM", "1")
    monkeypatch.setenv("RELAX_DEBUG_IPC_MEMORY", str(int(debug)))
    monkeypatch.delenv("RELAX_DEBUG_IPC_MEMORY_HISTORY", raising=False)
    monkeypatch.delenv("RELAX_DEBUG_IPC_FENCE_LOADER", raising=False)
    log_memory = Mock(side_effect=RuntimeError("snapshot unavailable"))
    monkeypatch.setattr(module, "_log_cuda_ipc_memory", log_memory)
    monkeypatch.setattr(module.torch.cuda, "ipc_collect", collect)
    empty_cache = Mock()
    monkeypatch.setattr(module.torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(module.ray, "get", get)
    monkeypatch.setattr(module.MultiprocessingSerializer, "serialize", Mock(return_value="empty"))
    monkeypatch.setattr(module, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(module.dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(module.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(module.dist, "all_reduce", lambda *args, **kwargs: events.append("agree"))
    monkeypatch.setattr(module.dist, "all_gather_object", lambda out, local, **kw: out.__setitem__(rank, local))
    monkeypatch.setattr(module.device_utils, "maybe_backend_barrier_on_weight_chunk", lambda **kwargs: None)

    if case == "rejected_fence":
        with pytest.raises(RuntimeError, match="Routed weight load failed"):
            updater.update_weights()
        assert events == [
            "pause_generation",
            "flush_cache",
            "begin_weight_update",
            "bucket_ack",
            "fence",
            "fence",
            "agree",
        ]
    else:
        updater.update_weights()
        updater._report_ipc_memory("after_disable_scope")
        if case == "producer":
            assert events == [
                "pause_generation",
                "flush_cache",
                "begin_weight_update",
                "bucket_ack",
                "fence",
                "agree",
                "reclaim",
                "agree",
                "end_weight_update",
                "continue_generation",
            ]
            assert updater.weight_version == 1
        else:
            assert events == ["agree", "agree"]
            engine.update_weights_from_tensor.remote.assert_not_called()

    assert updater._debug_ipc_memory is (debug and case != "peer")
    assert empty_cache.call_count == int(debug and case == "producer")
    expected_stages = []
    if debug and case != "peer":
        expected_stages.extend(("before_send", "after_drain"))
        if case == "producer":
            expected_stages.extend(("after_fence", "after_ipc_collect", "after_empty_cache", "after_disable_scope"))
    assert log_memory.call_args_list == [call(stage, 1, rank) for stage in expected_stages]


def test_ipc_memory_groups_segments_by_pool_without_addresses(module, monkeypatch):
    def segment(device, pool_id, blocks):
        return {
            "device": device,
            "segment_pool_id": pool_id,
            "address": 987654321,
            "total_size": sum(size for _, size in blocks),
            "active_size": sum(size for state, size in blocks if state != "inactive"),
            "blocks": [{"state": state, "size": size, "address": 987654322} for state, size in blocks],
        }

    snapshot = [
        segment(3, (0, 0), [("active_allocated", 10), ("inactive", 10)]),
        segment(3, (0, 7), [("inactive", 40)]),
        segment(3, (0, 7), [("active_awaiting_free", 3), ("inactive", 27)]),
        segment(3, None, [("inactive", 5)]),
        segment(4, (0, 0), [("inactive", 99)]),
    ]
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(module.torch.cuda, "memory_stats", lambda _device: {})
    monkeypatch.setattr(module.torch.cuda, "mem_get_info", lambda _device: (100, 200))
    monkeypatch.setattr(module.torch.cuda, "memory_snapshot", lambda: snapshot)
    monkeypatch.setattr(module.torch.cuda.memory, "get_allocator_backend", lambda: "native")
    log = Mock()
    monkeypatch.setattr(module, "logger", log)

    module._log_cuda_ipc_memory("after_disable_scope", 2, 3)

    logged_json = log.info.call_args.args[-1]
    assert "98765432" not in logged_json
    record = json.loads(logged_json)
    assert record["stage"] == "after_disable_scope"
    assert record["mixed_inactive_bytes"] == 37
    assert record["segment_pool_bytes"] == {
        "0:0": {"total_bytes": 20, "active_bytes": 10, "fully_inactive_bytes": 0},
        "0:7": {"total_bytes": 70, "active_bytes": 3, "fully_inactive_bytes": 40},
        "unknown": {"total_bytes": 5, "active_bytes": 0, "fully_inactive_bytes": 5},
    }


@pytest.mark.parametrize("shareable,source", [(True, "scratch"), (True, "live")])
def test_native_large_bf16_singleton_can_use_export_storage(module, shareable, source):
    import torch

    live = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    original = live.clone()
    scratch = live.clone()
    tensor = {"scratch": scratch, "transposed": scratch.T, "live": live, "offset": live[1:]}[source]
    allocator = module.IpcBucketAllocator(live.device, [live], reuse_singleton_min_bytes=12)
    allocator.source_allocations_shareable = shareable
    payload = module._pack_native_bucket([("weight", tensor)], allocator)
    aliases = payload["flattened_tensor"].untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
    assert aliases == (shareable and source == "scratch")
    [(name, restored)] = module.FlattenedTensorBucket(**payload).reconstruct_tensors()
    assert name == "weight" and torch.equal(restored, tensor)
    restored.zero_()
    assert torch.equal(live, original)


@pytest.mark.parametrize("version", [None, 3])
def test_routed_ipc_payload_omits_uncommitted_version(module, version):
    import torch

    engine = Mock()
    with (
        patch.object(module, "make_current_torch_device", return_value=torch.device("cpu")),
        patch.object(module.MultiprocessingSerializer, "serialize", return_value="test-bucket"),
        patch.object(module.dist, "get_rank", return_value=0),
        patch.object(module.dist, "get_world_size", return_value=1),
        patch.object(
            module.dist,
            "gather_object",
            side_effect=lambda value, object_gather_list, **kw: object_gather_list.__setitem__(0, value),
        ),
    ):
        module._send_to_colocated_engine(
            [("weight", torch.ones(4))],
            ipc_engine=engine,
            ipc_gather_src=0,
            ipc_gather_group=object(),
            weight_version=version,
        )
    kwargs = engine.update_weights_from_tensor.remote.call_args.kwargs
    assert kwargs["serialized_named_tensors"] == ["test-bucket"]
    assert ("weight_version" in kwargs) is (version is not None)
    if version is not None:
        assert kwargs["weight_version"] == "3"


def test_routed_ipc_exception_drains_all_readers_before_raising(module):
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._route_experts = True
    calls = []

    def get(refs):
        calls.append(refs)
        if isinstance(refs, list) or refs == "failed":
            raise RuntimeError("reader failed")
        return {"success": True}

    with (
        patch.object(module.ray, "get", side_effect=get),
        patch.object(module, "get_gloo_group"),
        patch.object(module.dist, "all_reduce"),
        patch.object(module.dist, "get_world_size", return_value=1),
        patch.object(module.dist, "all_gather_object", side_effect=lambda out, local, **kw: out.__setitem__(0, local)),
    ):
        with pytest.raises(RuntimeError, match="reader failed"):
            updater._wait_for_ipc(["failed", "still-reading"])
    assert calls == [["failed", "still-reading"], "failed", "still-reading"]


@pytest.mark.parametrize("successful_dispatches", [0, 1])
def test_routed_ipc_dispatch_failure_preserves_submitted_readers(module, successful_dispatches):
    import torch

    engine = Mock()
    engine.update_weights_from_tensor.remote.side_effect = ["reader"] * successful_dispatches + [
        RuntimeError("dispatch failed")
    ]
    errors = []
    with (
        patch.object(module, "make_current_torch_device", return_value=torch.device("cpu")),
        patch.object(module.FlattenedTensorBucket, "supports_multi_dtypes", False, create=True),
        patch.object(module.MultiprocessingSerializer, "serialize", return_value="test-bucket"),
        patch.object(module.dist, "get_rank", return_value=0),
        patch.object(module.dist, "get_world_size", return_value=1),
        patch.object(
            module.dist,
            "gather_object",
            side_effect=lambda value, object_gather_list, **kw: object_gather_list.__setitem__(0, value),
        ),
    ):
        refs, buffers = module._send_to_colocated_engine(
            [("packed", torch.ones(4, dtype=torch.uint8)), ("scale", torch.ones(4))],
            ipc_engine=engine,
            ipc_gather_src=0,
            ipc_gather_group=object(),
            weight_version=None,
            dispatch_errors=errors,
        )
    assert refs == ["reader"] * successful_dispatches
    assert len(buffers) == 2
    assert errors == ["dispatch failed"]
