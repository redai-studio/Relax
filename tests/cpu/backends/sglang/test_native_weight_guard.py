# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from relax.backends.sglang.shard_p2p_weight_loader import _complete_epoch, _control_tp
from relax.backends.sglang.weight_sync_guard import (
    _guard_native_weights,
    commit_native_weight_lease,
    install_native_weight_guard,
)


NATIVE_MUTATIONS = (
    "release_memory_occupation",
    "resume_memory_occupation",
    "begin_weight_update",
    "end_weight_update",
    "post_process_weights",
    "finalize_pending_bf16_weights",
    "update_weights_from_disk",
    "update_weights_from_distributed",
    "update_weights_from_tensor",
    "update_weights_from_ipc",
    "check_weights",
)


def _guarded_manager_type():
    class Manager:
        def __init__(self, group):
            self.tp_cpu_group, self.effects = group, []
            self.runners = []
            for _ in range(2):
                runner = SimpleNamespace(model=torch.nn.Linear(2, 2))
                runner.weight_updater = SimpleNamespace(get_model=lambda runner=runner: runner.model)
                self.runners.append(runner)
            self.tp_worker = SimpleNamespace()
            self.action = None

        def _select_runners(self, selector="all"):
            return list(zip(("target", "draft")[: len(self.runners)], self.runners, strict=True))

    def operation(name):
        def body(self, recv_req):
            self.effects.append(name)
            if self.action is not None:
                result = self.action(self)
                if result is not None:
                    return result
            return name

        return body

    def finalize(self):
        self.effects.append("finalize_pending_bf16_weights")

    for name in NATIVE_MUTATIONS:
        setattr(Manager, name, finalize if name == "finalize_pending_bf16_weights" else operation(name))
    return Manager


@pytest.fixture
def native_guard(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "all_gather_object", lambda output, value, group: output.__setitem__(0, value))
    manager_type = _guarded_manager_type()
    install_native_weight_guard(manager_type)
    manager = manager_type(object())
    guard = _guard_native_weights(manager, "initial")
    return manager, guard


@pytest.mark.parametrize("update", ["in_place", "replace", "mxfp4_repack"])
def test_postprocess_reuses_only_unchanged_registered_storage(native_guard, update):
    from relax.distributed.checkpoint_service.backends.shard_p2p.remote.transport import RegisteredMemory

    manager, guard = native_guard
    model = guard.models[0]
    loading_weight = model.weight
    agent = SimpleNamespace(get_reg_descs=lambda values: values, register_memory=Mock(), deregister_memory=Mock())
    registration = RegisteredMemory(agent, {"weight": model.weight})
    registration.register(batched=True)
    model._relax_expert_ipc = dict(
        persistent_targets=True,
        failed=False,
        epoch=None,
        persistent_registration=registration,
        persistent_parameters={"weight": model.weight},
        persistent_storage_ids={"weight": model.weight.untyped_storage()._cdata},
    )

    def postprocess(manager):
        assert not registration.released
        if update == "mxfp4_repack":
            model._mxfp4_pristine_params = {"weight": loading_weight}
        if update == "in_place":
            with torch.no_grad():
                model.weight.add_(1)
        else:
            model.weight = torch.nn.Parameter(model.weight.detach().clone())

    manager.action = postprocess
    manager.post_process_weights(None)
    replace = update == "replace"
    assert registration.released == replace
    assert ("persistent_registration" in model._relax_expert_ipc) != replace
    if replace:
        agent.deregister_memory.assert_called_once()
    else:
        registration.validate({"weight": loading_weight})
        agent.deregister_memory.assert_not_called()
    if update == "mxfp4_repack":
        loading_weight.data = loading_weight.detach().clone()
        manager.action = None
        manager.post_process_weights(None)
        assert registration.released
        agent.deregister_memory.assert_called_once()


@pytest.mark.parametrize("pending_repack", [False, True])
def test_bf16_finalization_retires_registration_only_for_pending_repack(native_guard, pending_repack):
    manager, guard = native_guard
    model = guard.models[0]
    model._relax_trtllm_bf16_needs_repack = pending_repack
    registration = SimpleNamespace(release=Mock())
    model._relax_expert_ipc = dict(
        persistent_targets=True, failed=False, epoch=None, persistent_registration=registration
    )
    model._relax_async_shard_layout = object()

    manager.finalize_pending_bf16_weights()

    assert manager.effects == ["finalize_pending_bf16_weights"]
    assert registration.release.call_count == int(pending_repack)
    assert ("persistent_registration" in model._relax_expert_ipc) != pending_repack
    assert hasattr(model, "_relax_async_shard_layout") != pending_repack


def _native_guard_worker(rank, rendezvous, output):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        manager_type = _guarded_manager_type()
        install_native_weight_guard(manager_type)
        checked = []
        for name in NATIVE_MUTATIONS:
            manager = manager_type(dist.group.WORLD)
            guard = _guard_native_weights(manager, "initial")
            if rank == 0:
                guard.lease.begin("one remote reader", 2, "delivery")
            try:
                getattr(manager, name)(*(() if name == "finalize_pending_bf16_weights" else (None,)))
            except RuntimeError as error:
                assert "lifetime guard rejected" in str(error)
            else:
                raise AssertionError("A peer freed an allocation before remote completion")
            assert not manager.effects and guard.lease.failed
            checked.append(name)
        # Completing this rank's native registrations alone cannot unlock it.
        # A peer still waiting on DONE must keep the whole group quarantined.
        for complete in (False, True):
            manager = manager_type(dist.group.WORLD)
            guard = _guard_native_weights(manager, "initial")
            identity = guard.lease.begin("session", 2, f"delivery-{rank}")
            target = object()
            guard.lease.add(target, 2)
            if rank == 0 or complete:
                guard.lease.complete(target)
            if complete:
                model = manager.runners[0].model
                epoch = dict(identity=identity, version=2, ready=True)
                guard.colocate_owner = epoch
                model._relax_expert_ipc = dict(epoch=epoch, audit_native=True)
                _complete_epoch(model, {"version": 2, "nonce": "apply"}, dist.group.WORLD)
                assert "audit_native" not in model._relax_expert_ipc
                assert manager.release_memory_occupation(None) == "release_memory_occupation"
                assert guard.lease.active is None and not guard.lease.failed
            else:
                with pytest.raises(RuntimeError, match="completion was not agreed"):
                    commit_native_weight_lease(manager.runners[0].model, identity, dist.group.WORLD)
                assert guard.lease.active == identity and guard.lease.failed and not manager.effects
        Path(output, f"{rank}.json").write_text(json.dumps(checked))
    finally:
        dist.destroy_process_group()


def test_native_guard_one_busy_rank_rejects_all_tp_mutations_without_hanging(tmp_path):
    rendezvous = (tmp_path / "gloo-store").as_uri()
    mp.spawn(_native_guard_worker, args=(rendezvous, str(tmp_path)), nprocs=2, join=True)
    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == list(NATIVE_MUTATIONS)


def test_real_scheduler_manager_rejects_mutations_after_ipc_failure(monkeypatch):
    updater = pytest.importorskip("sglang.srt.managers.scheduler_components.weight_updater")
    manager_type = updater.SchedulerWeightUpdaterManager
    operations = [name for name in NATIVE_MUTATIONS if callable(getattr(manager_type, name, None))]
    for name in operations:
        monkeypatch.setattr(manager_type, name, getattr(manager_type, name))
    install_native_weight_guard(manager_type)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "all_gather_object", lambda output, value, group: output.__setitem__(0, value))
    target, draft = (SimpleNamespace(model=torch.nn.Linear(2, 2)) for _ in range(2))
    if callable(getattr(manager_type, "_select_runners", None)):
        for runner in (target, draft):
            runner.weight_updater = SimpleNamespace(get_model=lambda runner=runner: runner.model)
        tp_worker = SimpleNamespace(weight_update_runners=lambda: [("target", target)])
        draft_worker = SimpleNamespace(weight_update_runners=lambda: [("draft", draft)])
    else:
        tp_worker = SimpleNamespace(model_runner=target)
        draft_worker = SimpleNamespace(draft_model_runner=draft)
    manager = manager_type(
        tp_worker=tp_worker,
        draft_worker=draft_worker,
        tp_cpu_group=None,
        memory_saver_adapter=Mock(),
        flush_cache=Mock(),
        is_fully_idle=Mock(),
    )
    _guard_native_weights(manager, "initial")
    weights = [(json.dumps({"op": "prepare"}), torch.empty(0))]
    with pytest.raises(RuntimeError, match="receiver requires"):
        _control_tp(target.model, weights, SimpleNamespace(tp_size=1, pp_size=2, dp_size=1, ep_size=1), 0, None)
    for name in operations:
        with pytest.raises(RuntimeError, match="lifetime guard rejected"):
            getattr(manager, name)(*(() if name == "finalize_pending_bf16_weights" else (SimpleNamespace(),)))
    assert not manager.offload_tags
    manager.memory_saver_adapter.pause.assert_not_called()
    manager.memory_saver_adapter.resume.assert_not_called()
    manager.flush_cache.assert_not_called()


@pytest.mark.parametrize("success", [True, False])
def test_prepare_reply_uses_real_sglang_response_and_never_replays(native_guard, success):
    pytest.importorskip("sglang.srt.managers.communicator")
    from sglang.srt.managers.communicator import FanOutCommunicator
    from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqOutput

    manager, guard = native_guard
    model = guard.models[0]
    model._relax_weight_sync_reply = "stale"
    payload = json.dumps({"shard_p2p_receivers": [{"identity": {"nonce": "current"}}]})

    def prepare(manager):
        assert not hasattr(model, "_relax_weight_sync_reply")
        model._relax_weight_sync_reply = payload
        return UpdateWeightsFromTensorReqOutput(success=success, message="native result")

    manager.action = prepare
    result = manager.update_weights_from_tensor(None)
    assert FanOutCommunicator.merge_results([result]) == (success, payload if success else "native result")
    assert not hasattr(model, "_relax_weight_sync_reply")
    manager.action = None
    assert manager.update_weights_from_tensor(None) == "update_weights_from_tensor"

    def fail(manager):
        model._relax_weight_sync_reply = payload
        raise RuntimeError("native failure")

    manager.action = fail
    with pytest.raises(RuntimeError, match="native failure"):
        manager.update_weights_from_tensor(None)
    assert not hasattr(model, "_relax_weight_sync_reply") and guard.lease.failed


@pytest.mark.parametrize("operation", ["replica_ready", "replica_gather"])
def test_replica_continuation_retains_only_its_matching_native_lease(native_guard, monkeypatch, operation):
    from sglang.srt.managers.io_struct import UpdateWeightsFromTensorReqOutput
    from sglang.srt.utils import MultiprocessingSerializer

    from relax.backends.sglang.weight_loader import COLOCATE_NIXL_LOADER

    manager, guard = native_guard
    manager.runners = manager.runners[:1]
    guard.refresh()
    model = guard.models[0]
    identity = guard.lease.begin("session", 2, "delivery")
    token = (0, 0, "epoch")
    guard.lease.add(token, 2)
    epoch = dict(
        model=model,
        identity=identity,
        token=token,
        version=2,
        generation="epoch",
        registration=None,
        parameters={"weight": model.weight},
    )
    guard.colocate_owner = epoch
    model._relax_expert_ipc = dict(
        session="session",
        engine=0,
        version=1,
        epoch=epoch,
        delivery_hash="delivery",
        geometry=dict(expert_enabled=False, ordinary_targets={"weight": list(model.weight.shape)}),
    )
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)

    def worker(request):
        guard.control_entry_seen = True
        if operation == "replica_ready":
            model._relax_weight_sync_reply = '{"shard_p2p_replica_ready": []}'
        return True, "ok"

    manager.tp_worker.update_weights_from_tensor = worker

    def native(manager):
        success, message = manager.tp_worker.update_weights_from_tensor(None)
        return UpdateWeightsFromTensorReqOutput(success=success, message=message)

    manager.action = native
    command = dict(
        op=operation, session="session", engine=0, version=2, delivery_hash="delivery", epoch_generation="epoch"
    )

    def request():
        return SimpleNamespace(
            load_format=COLOCATE_NIXL_LOADER,
            serialized_named_tensors=[
                MultiprocessingSerializer.serialize([(json.dumps(command), torch.empty(0))], output_str=True)
            ],
        )

    assert manager.update_weights_from_tensor(request()).success
    assert guard.lease.active == identity and guard.lease.pending == {token} and not guard.lease.failed
    command["epoch_generation"] = "stale"
    with pytest.raises(RuntimeError, match="unrelated native request"):
        manager.update_weights_from_tensor(request())
    assert manager.effects == ["update_weights_from_tensor"] and guard.lease.failed
