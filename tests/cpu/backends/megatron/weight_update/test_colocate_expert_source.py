# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


pytest.importorskip("megatron.core")


@pytest.fixture
def module(monkeypatch):
    from relax.backends.megatron.weight_update import update_weight_from_tensor

    monkeypatch.setattr(update_weight_from_tensor, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(update_weight_from_tensor.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(
        update_weight_from_tensor.dist,
        "all_gather_object",
        lambda out, local, **kwargs: out.__setitem__(slice(None), [local] * len(out)),
    )
    return update_weight_from_tensor


def test_incomplete_quantized_projection_stays_native():
    from relax.backends.megatron.weight_update.combined_shard_source import CombinedShardSource
    from relax.backends.megatron.weight_update.quantized_expert_source import QuantizedExpertSource

    source = object.__new__(CombinedShardSource)
    source.rank = 0
    source.quantized = object.__new__(QuantizedExpertSource)
    source.quantized._families = {"fc1": {"fc1.weight0", "fc1.weight1"}}
    left, right = ["packed0", "scale0"], ["packed1", "scale1"]
    specs = {name: dict(shape=[4, 2], dtype="torch.uint8") for name in left + right}
    records = [{"groups": {"fc1.weight0": left}}, {"groups": {"fc1.weight1": right}}]
    description = dict(records=records, native_specs=specs)
    left_reply = dict(components=[], target_shapes={}, writes=[], selected_hf=left, unowned_experts=right)
    right_reply = dict(left_reply, selected_hf=right, unowned_experts=left)
    selected = source.select_targets(description, [left_reply, right_reply], engine_count=1)
    assert selected["names"] == [["fc1.weight0"], ["fc1.weight1"]]
    incomplete = source.select_targets(
        description, [left_reply, dict(right_reply, selected_hf=right[:1])], engine_count=1
    )
    assert incomplete["names"] == [[], []]


@pytest.mark.parametrize(
    ("failure", "has_initial_specs", "auditing"),
    [(None, False, False), (None, True, False), ("prepare", False, False), ("copy", True, False), (None, True, True)],
)
def test_first_direct_update_uses_one_native_transaction(module, monkeypatch, failure, has_initial_specs, auditing):
    from relax.backends.megatron.weight_update.param_filter import WeightSyncFilter

    updater = object.__new__(module.UpdateWeightFromTensor)
    updater.shard_p2p_requested = True
    updater.actor_weight_retention_enabled = True
    updater._colocate_expert_ipc_enabled = True
    updater._colocate_tp_ipc_enabled = has_initial_specs
    specs = {"weight": {"shape": [1], "dtype": "torch.bfloat16"}}
    updater._initial_native_tp_specs = specs if has_initial_specs else None
    updater._route_experts, updater.quantization_config = False, None
    updater.lora_enabled = updater.lora_merge_mode = updater.lora_adapter_mode = updater.use_distribute = False
    updater.rollout_engines, updater.distributed_rollout_engines = [object()], []
    updater.args = SimpleNamespace(
        rollout_num_gpus_per_engine=1,
        pipeline_model_parallel_size=1,
        check_shard_p2p_weight_consistency=auditing,
    )
    updater.weight_version = 0
    weights = {"expert": torch.ones(1)}
    backup_done = object()
    updater.weights_getter = Mock(side_effect=AssertionError("Shard P2P must read the live Actor weights"))
    events = []
    updater._call_engines_and_wait = lambda engines, method, **kwargs: events.append(method)
    updater._send_hf_params = lambda chunk, **kwargs: (["nonexpert"], chunk)
    updater._wait_for_ipc = lambda refs, **kwargs: events.append("ack") if refs else None
    native_chunks = Mock(return_value=iter([[("dense", torch.ones(1))]]))
    unexpected_export = Mock(side_effect=AssertionError("Wrong native export for this audit mode"))
    updater._hf_weight_iterator = SimpleNamespace(
        param_filter=WeightSyncFilter(updater.args, []),
        get_non_expert_hf_weight_chunks=unexpected_export if auditing else native_chunks,
        get_hf_weight_chunks=native_chunks if auditing else unexpected_export,
    )
    from relax.distributed.checkpoint_service.backends.shard_p2p.synchronizer import ShardP2PSynchronizer

    helper = object.__new__(ShardP2PSynchronizer)
    helper.needs_seed, helper.failed, helper._pending = True, False, None
    helper.disabled = False
    helper.source = SimpleNamespace(
        has_experts=True,
        has_ordinary=has_initial_specs,
        quantized=None,
        begin_native_seed=lambda: None,
        observe_native=Mock(),
        ordinary=SimpleNamespace(),
        native_skip_names=frozenset({"weight"}),
    )
    helper._phase = lambda operation: operation()

    def transfer(current, phase):
        assert current is weights and updater.weight_version == 1
        assert events.count("begin_weight_update") == 1
        assert "end_weight_update" not in events
        if phase == "prepare":
            assert ("ack" in events) == auditing
            if has_initial_specs and not auditing:
                assert helper.source.ordinary.native_specs == specs
            helper.needs_seed = False
        events.append(phase)
        if failure == phase:
            raise RuntimeError("expert " + phase + " failed")

    helper.prepare = Mock(side_effect=lambda current, **kwargs: transfer(current, "prepare"))
    helper.update = lambda current, **kwargs: transfer(current, "copy")
    helper.start = helper.update
    helper.wait_for_apply = Mock()
    helper.finish = Mock()
    updater._colocate_expert_ipc = helper
    monkeypatch.setattr(module.dist, "get_rank", lambda *args: 0)
    monkeypatch.setattr(module.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(module.device_utils, "maybe_backend_barrier_on_weight_chunk", lambda **kwargs: None)
    if failure:
        with pytest.raises(RuntimeError, match="expert .* failed"):
            updater.update_weights(live_weights=weights, backup_done=backup_done)
        assert helper.failed and "end_weight_update" not in events
        assert "update_weight_version" not in events
    else:
        updater.update_weights(live_weights=weights, backup_done=backup_done)
        assert native_chunks.call_args.kwargs["backup_done"] is backup_done
        helper.prepare.assert_called_once_with(weights, version=1, audit_native=auditing)
        assert events.index("prepare") < events.index("copy") < events.index("end_weight_update")
        assert events.index("end_weight_update") < events.index("update_weight_version")
        assert events.count("update_weights_from_tensor") == 1
        if has_initial_specs and not auditing:
            assert events.index("copy") < events.index("ack")
            helper.wait_for_apply.assert_called_once_with(version=1)
            helper.finish.assert_called_once_with(version=1)
    assert updater.weight_version == 1
    updater.weights_getter.assert_not_called()
    assert updater._initial_native_tp_specs is None
    assert "continue_generation" not in events


def _expert_partial_dispatch_worker(rank, rendezvous, directory, failure):
    from datetime import timedelta
    from pathlib import Path

    import torch.distributed as dist

    from relax.backends.megatron.weight_update import update_weight_from_tensor as module
    from relax.distributed.checkpoint_service.backends.shard_p2p.synchronizer import (
        ShardP2PSynchronizer,
        _PendingUpdate,
    )

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    student_group = dist.new_group(ranks=[0], backend="gloo")
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater._ipc_engine = Mock() if rank == 0 else None
    updater._ipc_allocator_version = updater.weight_version = 1
    updater._ipc_bucket_allocator = object()
    updater._ipc_gather_src, updater._ipc_gather_group = 0, student_group if rank == 0 else None
    updater._route_experts = updater.use_distribute = False
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "make_current_torch_device", lambda: torch.device("cpu"))
        patch.setattr(module, "_pack_native_bucket", Mock(side_effect=ValueError("student packing failed")))
        with pytest.raises(RuntimeError, match="student packing failed"):
            updater._send_hf_params([("p", torch.ones(1))], pack_error_group=dist.group.WORLD)
    marker = Path(directory) / "late-reader-fenced"
    helper = object.__new__(ShardP2PSynchronizer)
    held = {"source": object()}
    helper.group, helper.failed, helper.completed_version = dist.group.WORLD, False, 6
    dispatch_error = "partial submit" if rank == 0 and failure == "dispatch" else None
    helper._pending = _PendingUpdate(7, held, ["late-reader"] if rank == 0 else [], dispatch_error)

    def get(ref):
        assert helper.retained_sources is held
        if isinstance(ref, list):
            if failure == "receiver":
                return [{"success": False, "message": "receiver rejected the load"}]
            raise RuntimeError("partial submit acknowledgement failed")
        assert ref == "late-reader"
        # Both failure drain paths can observe this same completed reader.
        # Publish atomically so the peer cannot read a second write's truncate.
        temporary = marker.with_suffix(".tmp")
        temporary.write_text("fenced")
        temporary.replace(marker)

    module.ray.get = get
    native_reduce = dist.all_reduce
    collect = Mock(side_effect=AssertionError("failed readers must retain IPC storage"))
    torch.cuda.ipc_collect = collect

    def agree_after_drain(value, **kwargs):
        if rank == 0:
            assert marker.read_text() == "fenced" and helper.retained_sources is held
        return native_reduce(value, **kwargs)

    dist.all_reduce = agree_after_drain
    try:
        expected = "partial submit" if failure == "dispatch" else "receiver rejected the load"
        with pytest.raises(RuntimeError, match=expected):
            helper.finish(version=7)
        assert marker.read_text() == "fenced"
        assert helper.failed and helper.completed_version == 6 and helper.retained_sources is held
        with pytest.raises(RuntimeError, match="reconnect"):
            helper.invalidate_receivers()
        collect.assert_not_called()
        value = torch.tensor(1)
        native_reduce(value, group=dist.group.WORLD)
        assert value.item() == 2 and not torch.cuda.is_initialized()
        Path(directory, f"actor-{rank}.done").write_text("retained")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("failure", ["dispatch", "receiver"])
def test_partial_dispatch_real_actor_agreement_retains_sources(tmp_path, failure):
    import torch.multiprocessing as mp

    mp.spawn(
        _expert_partial_dispatch_worker,
        args=((tmp_path / "rdzv").as_uri(), str(tmp_path), failure),
        nprocs=2,
        join=True,
    )
    assert all((tmp_path / f"actor-{rank}.done").read_text() == "retained" for rank in range(2))


@pytest.mark.parametrize("fault", [None, "missing", "duplicate", "content"])
def test_expert_replica_audit_uses_real_permuted_groups(module, fault):
    from relax.backends.megatron.weight_update.shard_p2p_source import _validate_replicas

    records = [
        dict(rank=rank, role=(group, replica, ()), parameters={"expert": ((4, 6), "torch.bfloat16", "digest")})
        for group in ((6, 1), (3, 0))
        for replica, rank in enumerate(group)
    ]
    if fault == "missing":
        records.pop()
    elif fault == "duplicate":
        records.append(records[0])
    elif fault == "content":
        records[0]["parameters"] = {"expert": ((4, 6), "torch.bfloat16", "different")}
    if fault:
        with pytest.raises(ValueError, match="replica|Replica"):
            _validate_replicas(records)
    else:
        _validate_replicas(records)


@pytest.mark.parametrize("replica", [0, 1])
def test_source_role_reads_expert_dp_coordinates_not_dense_dp_or_global_order(module, monkeypatch, replica):
    from megatron.core import parallel_state as mpu

    from relax.backends.megatron.weight_update import shard_p2p_source as ipc

    expert_group, actor_group = object(), object()
    ranks = (6, 1)
    helper = object.__new__(ipc.MegatronShardP2PSource)
    helper.group, helper.rank = actor_group, ranks[replica]
    monkeypatch.setattr(mpu, "get_expert_data_parallel_group", lambda: expert_group)
    monkeypatch.setattr(
        ipc.dist, "get_process_group_ranks", lambda group: list(ranks) if group is expert_group else list(range(8))
    )
    monkeypatch.setattr(ipc.dist, "get_rank", lambda group: replica if group is expert_group else helper.rank)
    monkeypatch.setattr(ipc.dist, "get_global_rank", lambda group, rank: rank)
    for axis in (
        "expert_model_parallel",
        "expert_tensor_parallel",
        "tensor_model_parallel",
        "pipeline_model_parallel",
        "context_parallel",
    ):
        monkeypatch.setattr(mpu, "get_" + axis + "_world_size", lambda: 1)
        monkeypatch.setattr(mpu, "get_" + axis + "_rank", lambda: 0)
    role = helper.source_role()
    assert role[:2] == (ranks, replica)
    if replica:
        helper._replica_signature, helper.raw_recipe_enabled = role, False
        helper.iterator, helper.layout = object(), SimpleNamespace(tp_size=2)
        helper._raw_source_recipe = None
        monkeypatch.setattr(ipc, "local_expert_plan", Mock(side_effect=AssertionError("Nonowner duplicate export")))
        assert helper.local_plan({}) == ({}, [[], []])
        assert helper.local_plan({}, sources_only=True) == ({}, None)


@pytest.mark.parametrize("rejected", [None, "receiver", "dp_attention", "peer", "remote_source", "partial"])
def test_expert_consumer_qualifies_without_enabling_backup_overlap(module, monkeypatch, rejected):
    updater = object.__new__(module.UpdateWeightFromTensor)
    updater.shard_p2p_requested = True
    updater.args = SimpleNamespace(
        use_direct_gpu_weight_sync=False,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    updater.actor_weight_retention_enabled = True
    updater._colocate_expert_ipc = None
    updater.lora_enabled = updater._route_experts = updater.use_distribute = False
    updater.quantization_config = None
    updater._direct_expert_layout = SimpleNamespace(ep_size=1, moe_dp_size=1, tp_size=1)
    updater.args.megatron_to_hf_mode = "bridge"
    updater.args.rollout_num_gpus_per_engine = 1
    updater.rollout_engines = [object()]
    monkeypatch.setattr(module.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        module.dist, "all_reduce", lambda value, **kwargs: value.zero_() if rejected == "peer" else None
    )
    loaders = [] if rejected == "receiver" else [module.EXPERT_IPC_LOADER, module.TP_IPC_LOADER]
    dp_attention = rejected == "dp_attention"
    receiver = dict(
        custom_weight_loader=loaders,
        dp_size=2 if dp_attention else 1,
        ep_size=1,
        enable_dp_attention=dp_attention,
        ordinary_tp_protocol=1,
    )
    actor_nodes = {"remote_source": ["node", "other-node"], "partial": ["node", "node"]}.get(rejected, ["node"])
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: len(actor_nodes))
    updater._configure_colocate_expert_ipc(actor_nodes, [receiver])
    assert updater._colocate_expert_ipc_enabled == (rejected is None)
    assert updater._colocate_tp_ipc_enabled == (rejected in (None, "dp_attention", "partial"))
    assert updater.actor_weight_retention_enabled
