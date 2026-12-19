import weakref
from types import SimpleNamespace

import pytest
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


class _RpcHandle:
    """A stand-in for Ray's ObjectRef: ``remote()`` records the call and the
    patched ``ray.get`` records the completion — two distinct events the
    ordering assertions hang on (rank 0 must *finish* the RPC before the
    collective releases the other ranks)."""

    def __init__(self, name, result=None, error=None):
        self.name = name
        self.result = result
        self.error = error


class _FakeRemoteMethod:
    """A Ray actor method stand-in: ``remote()`` records the call and returns a
    handle the patched ``ray.get`` unwraps."""

    def __init__(self, calls, name, result=None, error=None):
        self._calls = calls
        self._name = name
        self._result = result
        self._error = error

    def remote(self):
        self._calls.append(self._name)
        return _RpcHandle(self._name, self._result, self._error)


class _FakeGenrmManager:
    def __init__(self, calls, offload_error=None):
        self.offload = _FakeRemoteMethod(calls, "genrm_offload", error=offload_error)
        self.onload = _FakeRemoteMethod(calls, "genrm_onload")


class _FakeRolloutManager:
    def __init__(self, calls):
        self.onload_weights = _FakeRemoteMethod(calls, "onload_weights")
        self.start_kv_onload = _FakeRemoteMethod(calls, "start_kv_onload")
        # num_new_engines=0 keeps update_weights from reconnecting engines.
        self.get_rollout_engines_and_lock = _FakeRemoteMethod(calls, "engines", ([], None, 0, [], []))


def _patch_actor_rpc_and_dist(monkeypatch, actor, calls, rank=0):
    """Isolate the actor's rank-0 RPC and collective calls: ``ray.get`` unwraps
    handle tokens while recording the completion, the tested rank is
    configurable, and the collectives record or no-op."""

    def fake_ray_get(refs):
        single = not isinstance(refs, list)
        handles = [refs] if single else refs
        for handle in handles:
            calls.append(f"get:{handle.name}")
        for handle in handles:
            if handle.error is not None:
                raise handle.error
        return refs.result if single else [handle.result for handle in handles]

    def record_broadcast(obj, src, group=None):
        calls.append("broadcast")
        # Rank 0 is the broadcast source: production code already wrote its
        # outcome into obj; the stand-in only simulates non-zero ranks
        # receiving it.
        if rank != 0:
            obj.__setitem__(0, None)

    monkeypatch.setattr(actor, "ray", SimpleNamespace(get=fake_ray_get))
    monkeypatch.setattr(actor, "get_gloo_group", lambda: None)
    # The CPU-only torch build has no torch.cpu.empty_cache (update_weights
    # flushes the caching allocator through the active device module).
    monkeypatch.setattr(actor, "get_torch_device_module", lambda: SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setattr(actor.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(actor.dist, "all_gather_object", lambda counts, count, group: counts.__setitem__(0, count))
    monkeypatch.setattr(actor.dist, "broadcast_object_list", record_broadcast)
    monkeypatch.setattr(actor.dist, "barrier", lambda group=None: calls.append("barrier"))


def test_empty_rollout_keeps_training_storage_offloaded_and_runs_final_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.backends.fsdp_turbo import actor

    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False,
        global_batch_size=1,
        loss_type="policy_loss",
        offload_rollout=False,
        num_rollout=2,
        manual_gc=True,
        manual_gc_interval=0,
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
    # With automatic GC suspended, only a final collection can release the cycle.
    cycle: list[object] = [torch.ones(1)]
    tensor_ref = weakref.ref(cycle[0])
    cycle.append(cycle)
    del cycle
    trainer.train(1)
    assert tensor_ref() is None
    assert model.nbytes() == optimizer.nbytes() == 0
    trainer.wake_up()
    assert model.nbytes() == 32 and optimizer.nbytes() == 16


def test_train_offloads_genrm_before_the_all_rank_gate(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=True, num_rollout=1
    )
    trainer._dp_size = 1
    trainer.genrm_manager = [_FakeGenrmManager(calls)]
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls)

    trainer.train(0)
    # Rank 0 must finish offloading GenRM before the gate releases any rank;
    # a barrier/broadcast-first order recreates the wake-up race the gate
    # exists for, and a broadcast that outruns the RPC completion would
    # release the ranks while the engines still hold their memory.
    assert calls == ["genrm_offload", "get:genrm_offload", "broadcast"]


def test_train_rank_one_skips_the_rpc_but_joins_the_gate(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=True, num_rollout=1
    )
    trainer._dp_size = 1
    trainer.genrm_manager = [_FakeGenrmManager(calls)]
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls, rank=1)

    trainer.train(0)
    # Non-zero ranks never touch the RPC — the GenRM manager is rank 0's job —
    # but they still join the gate, so a rank-0 offload outcome (including a
    # failure) reaches this rank too instead of letting it march into the
    # training phase without rank 0.
    assert calls == ["broadcast"]


def test_train_broadcasts_rank_zero_genrm_offload_failure(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=True, num_rollout=1
    )
    trainer._dp_size = 1
    trainer.genrm_manager = [_FakeGenrmManager(calls, offload_error=RuntimeError("engine died mid-offload"))]
    monkeypatch.setattr(trainer, "all_consumed", lambda *args: True)
    monkeypatch.setattr(actor, "build_data_fields", lambda *args, **kwargs: [])
    _patch_actor_rpc_and_dist(monkeypatch, actor, calls)

    with pytest.raises(RuntimeError, match="engine died mid-offload"):
        trainer.train(0)
    # The gate observed the failed RPC: a bare collective (barrier) would
    # leave rank 0 raising alone while the others wait in it forever.
    assert calls == ["genrm_offload", "get:genrm_offload", "broadcast"]


def test_train_without_genrm_manager_skips_offload_and_gate(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    calls = []
    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        debug_train_only=False, global_batch_size=1, loss_type="policy_loss", offload_rollout=True, num_rollout=1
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
    # Fixed prefix: wake the engines, broadcast the recovery outcome, sync on
    # the barrier, discover the engines, then the weight update — the tail is
    # rank 0's onload batch. The KV onload registers the background drain
    # (fire-and-forget since #1055) and GenRM must be fully back before the
    # response returns, so their submission order is unconstrained — but the
    # broadcast that releases the ranks must come after both RPCs completed.
    assert calls[:7] == [
        "onload_weights",
        "get:onload_weights",
        "broadcast",
        "barrier",
        "engines",
        "get:engines",
        "weight_update",
    ]
    assert set(calls[7:-1]) == {"start_kv_onload", "get:start_kv_onload", "genrm_onload", "get:genrm_onload"}
    assert calls[-1] == "broadcast"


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
    # The userland scorer owns the GenRM lifecycle when the reward is
    # deferred: the onload batch registers the KV drain only, and the
    # broadcast still releases the ranks after it completed.
    assert calls[-3:] == ["start_kv_onload", "get:start_kv_onload", "broadcast"]
    assert "genrm_onload" not in calls
