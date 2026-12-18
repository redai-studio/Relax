from types import SimpleNamespace

import torch

from relax.backends.fsdp_turbo.train_offload import HostBackups


def test_shared_storage_survives_two_rollouts():
    base = torch.arange(16)
    view = base[3:9]
    storage = view.untyped_storage()
    backups = HostBackups()
    for _ in range(2):
        expected = base.clone()
        backups.offload([storage, base.untyped_storage()])
        assert storage.nbytes() == 0
        backups.restore()
        backups.restore()
        torch.testing.assert_close(base, expected)
        torch.testing.assert_close(view, expected[3:9])
        view.add_(1)


class _FakeRemoteMethod:
    """A Ray actor method stand-in: ``remote()`` records the call and returns a
    handle the patched ``ray.get`` passes through unchanged."""

    def __init__(self, calls, name, result=None):
        self._calls = calls
        self._name = name
        self._result = result

    def remote(self):
        self._calls.append(self._name)
        return self._result


class _FakeGenrmManager:
    def __init__(self, calls):
        self.offload = _FakeRemoteMethod(calls, "genrm_offload")
        self.onload = _FakeRemoteMethod(calls, "genrm_onload")


class _FakeRolloutManager:
    def __init__(self, calls):
        self.onload_weights = _FakeRemoteMethod(calls, "onload_weights")
        self.onload_kv = _FakeRemoteMethod(calls, "onload_kv")
        # num_new_engines=0 keeps update_weights from reconnecting engines.
        self.get_rollout_engines_and_lock = _FakeRemoteMethod(calls, "engines", ([], None, 0, [], []))


def _patch_actor_rpc_and_dist(monkeypatch, actor, calls):
    """Isolate the actor's rank-0 RPC and collective calls: ``ray.get`` passes
    handles through, every rank is rank 0, and the collectives record or no-
    op."""
    monkeypatch.setattr(actor, "ray", SimpleNamespace(get=lambda handles: handles))
    monkeypatch.setattr(actor, "get_gloo_group", lambda: None)
    monkeypatch.setattr(actor.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(actor.dist, "all_gather_object", lambda counts, count, group: counts.__setitem__(0, count))
    monkeypatch.setattr(actor.dist, "broadcast_object_list", lambda obj, src, group: obj.__setitem__(0, None))
    monkeypatch.setattr(actor.dist, "barrier", lambda group=None: calls.append("barrier"))


def test_empty_rollout_keeps_training_storage_offloaded(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=False
    )
    trainer._dp_size = 1
    trainer.genrm_manager = None
    trainer._phase_offload = True
    trainer._model_backup = HostBackups()
    trainer._optimizer_backup = HostBackups()
    model, optimizer = torch.ones(8).untyped_storage(), torch.ones(4).untyped_storage()
    trainer._model_backup.offload([model])
    trainer._optimizer_backup.offload([optimizer])
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    monkeypatch.setattr(actor, "get_gloo_group", lambda: None)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(actor.dist, "all_gather_object", lambda counts, count, group: counts.__setitem__(0, count))

    trainer.train(0)
    assert model.nbytes() == optimizer.nbytes() == 0
    trainer.wake_up()
    assert model.nbytes() == 32 and optimizer.nbytes() == 16


def test_train_offloads_genrm_before_the_all_rank_gate(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=True
    )
    trainer._dp_size = 1
    trainer.genrm_manager = [_FakeGenrmManager(calls)]
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls)

    trainer.train(0)
    # Rank 0 must finish offloading GenRM before any rank passes the gate; a
    # barrier-first order recreates the wake-up race the gate exists for.
    assert calls == ["genrm_offload", "barrier"]


def test_train_without_genrm_manager_skips_offload_and_gate(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=True
    )
    trainer._dp_size = 1
    trainer.genrm_manager = None
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls)

    trainer.train(0)
    # The gate exists only for colocated GenRM: no manager, no extra barrier on
    # the plain training path.
    assert calls == []


def test_update_weights_onloads_genrm_with_rollout_kv(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        offload_rollout=True,
        use_fault_tolerance=False,
        defer_reward_to_post_process=False,
    )
    trainer._phase_offload = False
    trainer.genrm_manager = [_FakeGenrmManager(calls)]
    trainer.rollout_manager = _FakeRolloutManager(calls)
    trainer.weight_updater = SimpleNamespace(update_weights=lambda: calls.append("weight_update"))
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls)

    trainer.update_weights()
    # GenRM joins the rank-0 warm-up after the rollout KV, never before it.
    assert calls == ["onload_weights", "barrier", "engines", "weight_update", "onload_kv", "genrm_onload"]


def test_update_weights_deferred_reward_keeps_genrm_offloaded(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False,
        debug_rollout_only=False,
        offload_rollout=True,
        use_fault_tolerance=False,
        defer_reward_to_post_process=True,
    )
    trainer._phase_offload = False
    trainer.genrm_manager = [_FakeGenrmManager(calls)]
    trainer.rollout_manager = _FakeRolloutManager(calls)
    trainer.weight_updater = SimpleNamespace(update_weights=lambda: calls.append("weight_update"))
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls)

    trainer.update_weights()
    # The userland scorer owns the GenRM lifecycle when the reward is deferred.
    assert calls[-1] == "onload_kv"
    assert "genrm_onload" not in calls
