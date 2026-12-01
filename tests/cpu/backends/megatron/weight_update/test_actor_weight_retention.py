# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


pytest.importorskip("megatron.core")
try:
    from relax.backends.megatron import actor as module
    from relax.backends.megatron.weight_update.common import named_params_and_buffers
except (ImportError, AssertionError) as error:
    pytest.skip(f"Megatron actor dependencies unavailable: {error}", allow_module_level=True)


@pytest.mark.parametrize(
    "mode,failure",
    [
        ("overlap", None),
        ("recovery", None),
        ("recovery", "admission"),
        ("recovery", "admission_peer_backup"),
        ("native", None),
        ("cold_reject", None),
        ("cold_query", None),
        ("serial", None),
        ("overlap", "update"),
        ("overlap", "finish"),
        ("overlap", "kv"),
    ],
)
def test_retained_weights_release_after_both_readers_and_never_resume_on_failure(monkeypatch, mode, failure):
    from relax.utils.training.tensor_backper import _TensorBackuperNormal

    cold = mode.startswith("cold_")
    recovery = mode == "recovery"
    retain_actor_weights = mode in ("overlap", "serial", "recovery")
    overlap = mode in ("overlap", "recovery") or cold
    monkeypatch.setattr(module.device_module, "synchronize", lambda: None)
    monkeypatch.setattr(module.device_module, "current_device", lambda: 0)
    actor = object.__new__(module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        offload_train=True,
        offload_rollout=True,
        use_fault_tolerance=False,
        inference_recovery=recovery,
        fully_async=False,
        enable_weights_backuper=True,
        use_critic=False,
        colocate=True,
        selective_offload=True,
        use_direct_gpu_weight_sync=overlap,
        distributed_timeout_minutes=5,
        ci_test=False,
        keep_old_actor=False,
    )
    model = torch.nn.Linear(4, 3, bias=False)
    model.register_buffer("persistent", torch.ones(3))
    actor.role = "actor"
    actor.model = [model]
    getter = lambda: named_params_and_buffers(
        actor.args, actor.model, convert_to_global_name=False, include_persistent_buffers=True
    )
    expected = {name: tensor.detach().clone() for name, tensor in getter()}
    actor.weights_backuper = _TensorBackuperNormal(getter)
    actor.weights_backuper._backups["actor"] = expected
    actor._active_model_tag, actor._actor_weights_pending_sync = "actor", False
    actor._resident_sft_params_pending = False
    actor._training_state_parked = False
    actor.genrm_manager = None
    monkeypatch.setattr(module.MegatronTrainRayActor, "_per_step_rollout", property(lambda self: True))
    actor._flush_resident_sft_parameters = Mock()
    events = []
    onload_handle = object()
    backup_event = object()

    def get_result(value):
        if value is onload_handle or (isinstance(value, list) and value == [onload_handle]):
            events.append("weights_ready")
        return value

    def begin(weights, *, overlap):
        assert overlap == (mode in ("overlap", "recovery"))
        assert set(weights) == set(expected)
        events.append("begin")
        return backup_event

    def update(*, live_weights=None, backup_done=None):
        assert backup_done is (backup_event if retain_actor_weights else None)
        # Simulate a checkpoint having destroyed NCCL groups before this call.
        assert "reload_groups" in events
        if retain_actor_weights:
            assert all(live_weights[name] is tensor for name, tensor in getter())
            with pytest.raises(RuntimeError, match="awaiting completion"):
                actor.weight_updater.weights_getter()
        else:
            assert live_weights is None and set(actor.weight_updater.weights_getter()) == set(expected)
        if failure == "update":
            raise RuntimeError("injected update failure")
        events.append("copy_and_close_ack")

    def finish():
        assert "copy_and_close_ack" in events
        if failure == "finish":
            raise RuntimeError("injected D2H completion failure")
        events.append("release_actor")
        return expected

    actor._train_state_offloader = SimpleNamespace(
        begin_weight_sync=begin,
        finish_weight_sync=finish,
        disable_during_update=nullcontext,
    )
    actor.weight_updater = SimpleNamespace(
        weight_version=1,
        weights_getter=lambda: actor.weights_backuper.get("actor"),
        actor_weight_retention_enabled=retain_actor_weights,
        update_weights=update,
        resume_generation_after_sync=lambda: events.append("continue"),
    )

    def kv():
        if failure == "kv":
            raise RuntimeError("injected kv failure")
        events.append("kv")
        if recovery:
            events.append("manager_continue")

    actor.rollout_manager = SimpleNamespace(
        onload_weights=SimpleNamespace(remote=lambda: events.append("weights") or onload_handle),
        onload_kv=SimpleNamespace(remote=kv),
        get_rollout_engines_and_lock=SimpleNamespace(remote=lambda: ([], None, 0, [], [])),
    )
    monkeypatch.setattr(module, "get_gloo_group", lambda: None)
    monkeypatch.setattr("relax.utils.distributed_utils.get_gloo_group", lambda: None)
    monkeypatch.setattr(module.dist, "get_rank", lambda *a, **k: 0)
    monkeypatch.setattr(module.dist, "get_world_size", lambda *a, **k: 1)
    monkeypatch.setattr(module.dist, "all_gather_object", lambda output, value, **k: output.__setitem__(0, value))
    monkeypatch.setattr(module.dist, "barrier", lambda **k: None)
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda *a, **k: None)
    monkeypatch.setattr(module.ray, "get", get_result)
    cleanup = []
    monkeypatch.setattr(
        module,
        "print_memory",
        lambda label, **kwargs: (
            cleanup.append(kwargs["clear_before_print"]) if label == "after update_weights" else None
        ),
    )
    monkeypatch.setattr(module, "append_managed_opd_teacher_onload_handle", lambda *a: None)
    monkeypatch.setattr(module, "reload_process_groups", lambda **k: events.append("reload_groups"))
    monkeypatch.setattr(module, "destroy_process_groups", lambda: None)
    if cold:
        from relax.backends.megatron.weight_update import update_weight_from_tensor as sync_module

        def query():
            if mode == "cold_query":
                raise TimeoutError("receiver query timed out")
            return dict(device="cuda", tp_size=1, custom_weight_loader=[])

        updater = actor.weight_updater
        updater.actor_weight_retention_requested = True
        updater.args = SimpleNamespace(rollout_num_gpus_per_engine=1)
        updater.quantization_config, updater.lora_enabled, updater._route_experts = None, False, False
        updater.rollout_engines = [SimpleNamespace(get_expert_weight_sync_layout=SimpleNamespace(remote=query))]
        monkeypatch.setattr(sync_module, "get_gloo_group", lambda: None)
        sync_module.UpdateWeightFromTensor._check_receivers_for_actor_weight_retention(
            updater, ["node"], ["node"], [1], [0]
        )
        assert not updater.actor_weight_retention_enabled
        offloader = actor._train_state_offloader
        offloader.offload = lambda: events.append("offload")
        monkeypatch.setattr(module, "clear_memory", lambda **kwargs: None)
        with torch.no_grad():
            model.weight.add_(1)
        module.MegatronTrainRayActor._backup_actor_weights_after_train.__wrapped__(actor)
        assert all(torch.equal(actor.weights_backuper.get("actor")[name], value) for name, value in getter())
        assert not actor._actor_weights_pending_sync
        module.MegatronTrainRayActor.sleep.__wrapped__(actor)
        assert actor.args.selective_offload and actor._train_state_offloader is offloader
    if retain_actor_weights:
        module.MegatronTrainRayActor._backup_actor_weights_after_train.__wrapped__(actor)
        with pytest.raises(RuntimeError, match="Cannot sleep"):
            module.MegatronTrainRayActor.sleep.__wrapped__(actor)
        assert not events  # No memory cleanup or process-group teardown before the guard.

    def replay_cpu_snapshot():
        updater = object.__new__(module.UpdateWeightFromTensor)
        updater.weights_getter = actor.weight_updater.weights_getter
        updater.prepare_for_recovery = Mock(side_effect=lambda *_: events.append("recover_topology"))

        def replay():
            assert updater.weights_getter() is expected
            events.append("replay_cpu_backup")

        updater.update_weights = replay
        actor.weight_updater = updater
        monkeypatch.setattr(module, "clear_memory", lambda: None)
        engines, lock = [object()], object()
        actor.recovery_update_weights_colocate(engines, lock, [1], [0])
        updater.prepare_for_recovery.assert_called_once_with(engines, lock, [1], [0])
        assert events[-2:] == ["recover_topology", "replay_cpu_backup"]

    if failure in ("admission", "admission_peer_backup"):
        with torch.no_grad():
            model.weight.add_(1)
            model.persistent.add_(2)
        actor._train_state_offloader.offload = lambda: events.append("offload")
        actor.finish_training_metrics = lambda _: events.append("flushed")
        monkeypatch.setattr(module, "clear_memory", lambda **kwargs: None)
        if failure == "admission_peer_backup":
            monkeypatch.setattr(module.dist, "get_world_size", lambda *a, **kw: 2)

            def peer_failed(out, value, **kwargs):
                out[:] = [value, "peer backup failed"]

            monkeypatch.setattr(module.dist, "all_gather_object", peer_failed)
            with pytest.raises(RuntimeError, match="peer backup failed"):
                actor.finish_training_after_skipped_sync(0)
            assert actor._actor_weights_pending_sync and not actor._training_state_parked
            assert not events
            return
        actor.finish_training_after_skipped_sync(0)
        assert events == ["offload", "flushed"]
        assert actor._training_state_parked and not actor._actor_weights_pending_sync
        torch.testing.assert_close(
            actor.weights_backuper.get("actor"),
            {"vp_stages.0.weight": model.weight, "vp_stages.0.persistent": model.persistent},
            rtol=0,
            atol=0,
        )
        replay_cpu_snapshot()
        return
    if failure is not None:
        with pytest.raises(RuntimeError, match="injected"):
            module.MegatronTrainRayActor.update_weights.__wrapped__(actor)
        assert "continue" not in events
        if failure == "kv":
            assert actor._actor_weights_pending_sync is False
            assert "release_actor" in events and actor.weights_backuper.get("actor") is expected
            return
        assert "release_actor" not in events
        assert actor._actor_weights_pending_sync == retain_actor_weights
        if retain_actor_weights:
            with pytest.raises(RuntimeError, match="awaiting completion"):
                actor.weights_backuper.get("actor")
        return
    module.MegatronTrainRayActor.update_weights.__wrapped__(actor)
    if cold:
        assert events.index("offload") < events.index("weights_ready")
    assert events.index("weights_ready") < events.index("copy_and_close_ack") < events.index("kv")
    if retain_actor_weights:
        assert events.index("begin") < events.index("copy_and_close_ack") < events.index("release_actor")
        resumed_by = "manager_continue" if recovery else "continue"
        assert events.index("release_actor") < events.index("kv") < events.index(resumed_by)
        assert events.count("continue") == int(not recovery)
    else:
        assert not {"begin", "release_actor", "continue"}.intersection(events)
    assert actor.weights_backuper.get("actor") is expected
    assert actor._actor_weights_pending_sync is False
    assert cleanup == [not (retain_actor_weights and overlap)]

    if recovery:
        replay_cpu_snapshot()
