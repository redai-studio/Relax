# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


def test_selective_offload_keeps_chunked_optimizer_state_owned_by_megatron(monkeypatch):
    optimizer_module = pytest.importorskip("megatron.core.optimizer", exc_type=ImportError)
    from relax.backends.megatron.weight_update import train_offload

    managed, resident, legacy = [torch.nn.Parameter(torch.ones(3)) for _ in range(3)]
    flat = torch.arange(3, dtype=torch.float32)
    model = SimpleNamespace(buffers=[SimpleNamespace(param_data=flat, grad_data=torch.zeros_like(flat))])
    events = []

    class State(dict):
        def __init__(self, owner, **values):
            super().__init__(values)
            self.owner = owner

        def __setitem__(self, name, value):
            events.append((self.owner, name))
            super().__setitem__(name, value)

    managed_state = State("managed", exp_avg=torch.ones(3), exp_avg_sq=torch.full((3,), 2.0))
    resident_state = State("resident", exp_avg=torch.ones(3), master_param=torch.full((3,), 3.0))
    legacy_state = State("legacy", exp_avg_sq=torch.full((3,), 4.0))
    managed_before = dict(managed_state)
    flat_before = flat.clone()

    def finish_native_copies():
        assert flat.untyped_storage().nbytes() > 0
        events.append("native")

    chunked = SimpleNamespace(
        optimizer=SimpleNamespace(state={managed: managed_state, resident: resident_state}),
        _optimizer_state_offloader=SimpleNamespace(is_param_offloaded=lambda param: param is managed),
        synchronize_optimizer_state_for_checkpoint=finish_native_copies,
    )
    ordinary = SimpleNamespace(optimizer=SimpleNamespace(state={legacy: legacy_state}))
    optimizer = object.__new__(optimizer_module.ChainedOptimizer)
    optimizer.chained_optimizers = [chunked, ordinary]
    monkeypatch.setattr(train_offload.device_utils, "make_current_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(train_offload, "_PIN_MEMORY", False)
    monkeypatch.setattr(train_offload, "_NON_BLOCKING", False)
    strategy = train_offload._SelectiveOffloadStrategy([model], optimizer, SimpleNamespace())

    strategy.offload()
    assert flat.untyped_storage().nbytes() == 0
    assert events[0] == "native"
    strategy.reload()

    torch.testing.assert_close(flat, flat_before)
    assert events.count("native") == 1
    assert events.count(("resident", "exp_avg")) == events.count(("resident", "master_param")) == 2
    assert events.count(("legacy", "exp_avg_sq")) == 2
    assert not any(isinstance(event, tuple) and event[0] == "managed" for event in events)
    assert all(managed_state[name] is value for name, value in managed_before.items())


@pytest.mark.parametrize("kind", ["frozen_ple", "trainable_ple", "other_cpu_weight"])
def test_retained_weight_backup_borrows_only_frozen_host_ple(monkeypatch, kind):
    from relax.backends.megatron.weight_update import train_offload as module

    name = "decoder.layers.0.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    if kind == "other_cpu_weight":
        name = "decoder.layers.0.weight"
    table = torch.ones(2, 2, requires_grad=kind == "trainable_ple")
    strategy = module._SelectiveOffloadStrategy([], None, SimpleNamespace())
    monkeypatch.setattr(strategy, "validate_optimizer_storage_aliases", lambda: None)
    monkeypatch.setattr(strategy, "_clear_moe_dispatcher_caches", lambda: None)
    monkeypatch.setattr(strategy, "_offload_training_state", lambda **kwargs: None)
    monkeypatch.setattr(module.device_module, "empty_cache", lambda: None)
    # Exercise the CPU-only host-buffer branch; no CUDA tensor or allocation.
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    done = Mock()
    monkeypatch.setattr(torch.cuda, "Event", lambda: done)
    if kind != "frozen_ple":
        with pytest.raises(RuntimeError, match="requires CUDA weights"):
            strategy.begin_weight_sync({name: table}, overlap=True)
        return
    assert strategy.begin_weight_sync({name: table}, overlap=True) is done
    snapshot = strategy.finish_weight_sync()
    assert snapshot[name].data_ptr() == table.data_ptr()
    torch.testing.assert_close(snapshot[name], table)
    cached = strategy._standalone_cpu_weights.get(name)
    assert cached is None or cached.data_ptr() == table.data_ptr()
    done.synchronize.assert_called_once()


@pytest.mark.parametrize(
    ("failure", "keep_process_groups"),
    [(None, False), (None, True), ("receiver", False), ("backup", False), ("skipped", False)],
)
def test_actor_retains_weights_until_sync_and_backup_finish(monkeypatch, failure, keep_process_groups):
    pytest.importorskip("megatron.core", exc_type=ImportError)
    from relax.backends.megatron import actor as module
    from relax.backends.megatron.weight_update.common import named_params_and_buffers
    from relax.utils.training.tensor_backuper import _TensorBackuperNormal

    actor = object.__new__(module.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        offload_train=True,
        offload_rollout=True,
        use_fault_tolerance=False,
        use_critic=False,
        colocate=True,
        use_direct_gpu_weight_sync=True,
        distributed_timeout_minutes=5,
        ci_test=False,
        keep_old_actor=False,
    )
    model = torch.nn.Linear(4, 3, bias=False)
    model.register_buffer("persistent", torch.ones(3))
    actor.model, actor.role = [model], "actor"

    def weights():
        return named_params_and_buffers(
            actor.args, actor.model, convert_to_global_name=False, include_persistent_buffers=True
        )

    actor.weights_backuper = _TensorBackuperNormal(weights)
    actor.weights_backuper.get("actor").update({name: value.detach().clone() for name, value in weights()})
    with torch.no_grad():
        model.weight.add_(1)
        model.persistent.add_(2)
    snapshot = {
        "vp_stages.0.weight": model.weight.detach().clone(),
        "vp_stages.0.persistent": model.persistent.clone(),
    }

    actor._active_model_tag, actor._actor_weights_pending_sync = "actor", False
    actor._keep_train_process_groups = keep_process_groups
    actor._resident_sft_params_pending = actor._training_state_parked = False
    actor.genrm_manager = None
    actor._flush_resident_sft_parameters = Mock()
    events, backup_event = [], object()

    def begin(live_weights, *, overlap):
        assert overlap and all(live_weights[name] is value for name, value in weights())
        events.append("backup")
        return backup_event

    def send(live_weights, backup_done):
        assert set(live_weights) == set(snapshot)
        assert backup_done is backup_event
        with pytest.raises(RuntimeError, match="awaiting completion"):
            actor.weights_backuper.get("actor")
        if failure == "receiver":
            raise RuntimeError("injected receiver error")
        events.append("ack")

    def finish():
        assert events[-1] == "ack"
        if failure == "backup":
            raise RuntimeError("injected backup error")
        events.append("release")
        return snapshot

    actor._train_state_offloader = SimpleNamespace(
        begin_weight_sync=begin, finish_weight_sync=finish, disable_during_update=nullcontext
    )
    actor.weight_updater = SimpleNamespace(
        actor_weight_retention_enabled=True,
        connect_rollout_engines=Mock(),
        update_weights=send,
        resume_generation_after_sync=lambda: events.append("resume"),
    )
    actor.rollout_manager = Mock()
    actor.rollout_manager.onload_weights.remote.side_effect = lambda: events.append("onload")
    actor.rollout_manager.onload_kv.remote.side_effect = lambda: events.append("kv")
    actor.rollout_manager.get_rollout_engines_and_lock.remote.return_value = ([], None, 0, [], [])

    monkeypatch.setattr(module.device_module, "synchronize", lambda: None)
    monkeypatch.setattr(module, "get_gloo_group", lambda: None)
    monkeypatch.setattr(module.dist, "get_rank", lambda *_: 0)
    monkeypatch.setattr(module.dist, "get_world_size", lambda *_: 1)
    monkeypatch.setattr(module.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(module.dist, "all_gather_object", lambda out, value, **kw: out.__setitem__(0, value))
    monkeypatch.setattr(module.dist, "barrier", lambda **kw: None)
    monkeypatch.setattr(module.ray, "get", lambda value: value)
    monkeypatch.setattr(module, "reload_process_groups", lambda **kw: None)
    destroy_groups = Mock()
    monkeypatch.setattr(module, "destroy_process_groups", destroy_groups)
    monkeypatch.setattr(module, "print_memory", lambda *a, **kw: None)

    module.MegatronTrainRayActor._backup_actor_weights_after_train.__wrapped__(actor)
    with pytest.raises(RuntimeError, match="Cannot sleep"):
        module.MegatronTrainRayActor.sleep.__wrapped__(actor)
    if failure == "skipped":
        actor.sleep = lambda: events.append(("sleep", actor.weights_backuper.get("actor")))
        actor.finish_training_metrics = Mock()
        actor.finish_training_after_skipped_sync(0)
        assert not actor._actor_weights_pending_sync
        assert len(events) == 1 and events[0][0] == "sleep"
        torch.testing.assert_close(events[0][1], snapshot)
    elif failure:
        with pytest.raises(RuntimeError, match=f"injected {failure} error"):
            module.MegatronTrainRayActor.update_weights.__wrapped__(actor)
        assert actor._actor_weights_pending_sync and not actor._training_state_parked
        assert "release" not in events and "resume" not in events
    else:
        module.MegatronTrainRayActor.update_weights.__wrapped__(actor)
        actor.weight_updater.connect_rollout_engines.assert_called_once()
        assert events == ["backup", "onload", "ack", "release", "kv", "resume"]
        assert destroy_groups.call_count == (0 if keep_process_groups else 1)
        assert actor.weights_backuper.get("actor") is snapshot
        assert not actor._actor_weights_pending_sync and actor._training_state_parked
