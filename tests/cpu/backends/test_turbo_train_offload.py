from types import SimpleNamespace

import pytest
import torch

from relax.backends.fsdp_turbo import train_offload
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


def test_pin_failure_keeps_pool_reusing_pageable_backups(monkeypatch):
    """A pin failure downgrades only that allocation; the pool must keep
    reusing it."""
    monkeypatch.setenv("RELAX_FSDPTURBO_HOST_POOL", "1")
    real_empty = torch.empty

    def fail_pin(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("simulated pin_memory failure")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_pin)

    real_storage = torch.UntypedStorage
    pageable_allocations = []

    def count_pageable(*args, **kwargs):
        pageable_allocations.append(args)
        return real_storage(*args, **kwargs)

    monkeypatch.setattr(torch, "UntypedStorage", count_pageable)

    backups = HostBackups()
    base = torch.arange(16)
    view = base[3:9]
    storage = view.untyped_storage()
    for _ in range(3):
        expected = base.clone()
        backups.offload([storage, base.untyped_storage()])
        assert storage.nbytes() == 0
        backups.restore()
        torch.testing.assert_close(base, expected)
        view.add_(1)
    assert len(pageable_allocations) == 1


def test_pooled_pageable_backup_repins_once_pinning_recovers(monkeypatch):
    """Once pinning works again, the pooled pageable backup is swapped back for
    a pinned one and the new buffer is reused by the next cycle."""
    monkeypatch.setenv("RELAX_FSDPTURBO_HOST_POOL", "1")
    # Let the retry backoff window expire immediately so the next offload retries.
    monkeypatch.setattr(train_offload, "_PIN_RETRY_INTERVAL_S", 0.0)
    real_empty = torch.empty
    pin_ok = False
    pinned_buffers = []

    def flaky_pin(*args, **kwargs):
        if kwargs.get("pin_memory"):
            if not pin_ok:
                raise RuntimeError("simulated pin_memory failure")
            # A real pin needs an accelerator-backed allocator; simulate the
            # pinned buffer with a pageable one so the swap stays observable
            # on hosts without a pin allocator.
            pinned_buffers.append(real_empty(*args, **{**kwargs, "pin_memory": False}))
            return pinned_buffers[-1]
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", flaky_pin)

    backups = HostBackups()
    base = torch.arange(16)
    storage = base.untyped_storage()

    expected = base.clone()
    backups.offload([storage])  # pin fails -> pageable backup
    backups.restore()
    torch.testing.assert_close(base, expected)

    base.add_(1)  # next step's parameter update
    expected = base.clone()
    pin_ok = True  # host memory pressure is gone
    backups.offload([storage])
    assert len(pinned_buffers) == 1  # the pooled pageable backup was swapped for a pinned one
    torch.testing.assert_close(pinned_buffers[0].view(base.dtype), expected)  # the swap target got the bytes
    backups.restore()

    base.add_(2)
    expected = base.clone()
    backups.offload([storage])
    assert len(pinned_buffers) == 1  # the pinned buffer is reused, not reallocated
    torch.testing.assert_close(pinned_buffers[0].view(base.dtype), expected)  # and it carries the latest bytes
    backups.restore()
    torch.testing.assert_close(base, expected)


def test_pin_backoff_does_not_starve_smaller_storages(monkeypatch):
    """One oversized storage failing to pin must not block smaller ones (the
    window only skips allocations at least as large as the failed one), and a
    slow failure must not burn through the window: the cooldown starts at the
    failure's return, so a full interval separates it from the retry."""
    monkeypatch.setenv("RELAX_FSDPTURBO_HOST_POOL", "1")
    clock = {"now": 0.0}
    monkeypatch.setattr(train_offload, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
    real_empty = torch.empty
    pinned_buffers = []
    pin_attempts = []

    def fail_oversized(*args, **kwargs):
        if kwargs.get("pin_memory"):
            pin_attempts.append(args[0])
            if args[0] >= 128:
                # A failed multi-GiB pin stalls for a long time before raising;
                # the stall advances the clock (host memory reclaim).
                clock["now"] += 61.0
                raise RuntimeError("simulated pin_memory failure")
            pinned_buffers.append(real_empty(*args, **{**kwargs, "pin_memory": False}))
            return pinned_buffers[-1]
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_oversized)

    backups = HostBackups()
    big = torch.arange(16)  # 128 B storage
    small = torch.arange(4)  # 32 B storage

    expected_big, expected_small = big.clone(), small.clone()
    backups.offload([big.untyped_storage(), small.untyped_storage()])
    # The oversized storage went pageable (after a 61 s stall), the smaller
    # one still pinned in the same round.
    assert pin_attempts == [128, 32]
    assert len(pinned_buffers) == 1
    backups.restore()
    torch.testing.assert_close(big, expected_big)
    torch.testing.assert_close(small, expected_small)

    clock["now"] = 70.0  # only 9 s after the failure returned: inside the window
    big.add_(10)
    small.add_(10)
    expected_big, expected_small = big.clone(), small.clone()
    backups.offload([big.untyped_storage(), small.untyped_storage()])
    # The window starts at the failure's return (t=61), so t=70 stays inside
    # it: the big storage reuses its pooled pageable buffer without a retry,
    # the small one reuses its pinned buffer.
    assert pin_attempts == [128, 32]
    assert len(pinned_buffers) == 1
    backups.restore()
    torch.testing.assert_close(big, expected_big)
    torch.testing.assert_close(small, expected_small)

    clock["now"] = 200.0  # past the 61 s failure + 60 s cooldown: retry due
    big.add_(1)
    expected_big = big.clone()
    backups.offload([big.untyped_storage(), small.untyped_storage()])
    # The expired window retries the oversized allocation (and fails again);
    # the small one keeps its pinned buffer.
    assert pin_attempts == [128, 32, 128]
    assert len(pinned_buffers) == 1
    backups.restore()
    torch.testing.assert_close(big, expected_big)
    torch.testing.assert_close(small, expected_small)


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
    monkeypatch.setattr(
        actor,
        "get_torch_device_module",
        lambda: SimpleNamespace(
            synchronize=lambda: calls.append("synchronize"),
            empty_cache=lambda: calls.append("empty_cache"),
        ),
    )
    monkeypatch.setattr(actor.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(actor.dist, "all_reduce", lambda tensor, op=None, group=None: calls.append("all_reduce"))
    monkeypatch.setattr(
        actor.dist, "all_gather_object", lambda counts, count, group=None: counts.__setitem__(0, count)
    )
    monkeypatch.setattr(actor.dist, "broadcast_object_list", record_broadcast)
    monkeypatch.setattr(actor.dist, "barrier", lambda group=None: calls.append("barrier"))


def _make_train_actor(*, offload_rollout):
    from relax.backends.fsdp_turbo import actor
    from relax.backends.fsdp_turbo.memory_snapshot import TurboTrainMemorySnapshot
    from relax.backends.fsdp_turbo.profiling import TurboTrainProfiler

    trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
    trainer.args = SimpleNamespace(
        offload_rollout=offload_rollout,
        debug_train_only=False,
        num_rollout=1,
        global_batch_size=1,
        loss_type="policy_loss",
    )
    trainer._manual_gc = None
    trainer._turbo_profiler = TurboTrainProfiler(SimpleNamespace(enabled=False))
    trainer._turbo_memory_snapshot = TurboTrainMemorySnapshot(
        SimpleNamespace(enable=False, mem_info=False, end_step=None), "."
    )
    trainer._dp_size = 1
    return trainer


def test_empty_rollout_keeps_training_storage_offloaded(monkeypatch):
    from relax.backends.fsdp_turbo import actor

    trainer = _make_train_actor(offload_rollout=False)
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
    trainer = _make_train_actor(offload_rollout=True)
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
    trainer = _make_train_actor(offload_rollout=True)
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
    trainer = _make_train_actor(offload_rollout=True)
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
    trainer = _make_train_actor(offload_rollout=True)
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
    # Fixed prefix: colocate cache-flush (synchronize + empty_cache +
    # distributed error-checked all_reduce on every rank) before rank 0 wakes
    # the engines, broadcasts the recovery outcome, syncs on the barrier,
    # discovers the engines, then runs the weight update — the tail is rank 0's
    # onload batch. The KV onload registers the background drain
    # (fire-and-forget since #1055) and GenRM must be fully back before the
    # response returns, so their submission order is unconstrained — but the
    # broadcast that releases the ranks must come after both RPCs completed.
    assert calls[:10] == [
        "synchronize",
        "empty_cache",
        "all_reduce",
        "onload_weights",
        "get:onload_weights",
        "broadcast",
        "barrier",
        "engines",
        "get:engines",
        "weight_update",
    ]
    assert set(calls[10:-1]) == {"start_kv_onload", "get:start_kv_onload", "genrm_onload", "get:genrm_onload"}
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


def _drain_failure_worker(rank: int, world_size: int, init_file: str) -> None:
    import torch.distributed as dist

    from relax.backends.fsdp_turbo import actor

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    orig_get_gloo = actor.get_gloo_group
    orig_get_dev = actor.get_torch_device_module
    try:
        calls: list[str] = []
        trainer = actor.FSDPTurboTrainRayActor.__new__(actor.FSDPTurboTrainRayActor)
        trainer.args = SimpleNamespace(
            debug_train_only=False,
            debug_rollout_only=False,
            offload_rollout=True,
            use_fault_tolerance=False,
            defer_reward_to_post_process=False,
        )
        trainer._phase_offload = False
        trainer.genrm_manager = None
        trainer.rollout_manager = _FakeRolloutManager(calls)
        trainer.weight_updater = SimpleNamespace(update_weights=lambda: calls.append("weight_update"))

        def _sync():
            calls.append("synchronize")
            if rank == 1:
                raise RuntimeError("async device error on rank 1")

        actor.get_gloo_group = lambda: dist.group.WORLD
        actor.get_torch_device_module = lambda: SimpleNamespace(
            synchronize=_sync,
            empty_cache=lambda: calls.append("empty_cache"),
        )
        with pytest.raises(RuntimeError, match="async device error on rank 1"):
            trainer.update_weights()
        assert "onload_weights" not in calls
        assert "weight_update" not in calls
    finally:
        actor.get_gloo_group = orig_get_gloo
        actor.get_torch_device_module = orig_get_dev
        dist.destroy_process_group()


def test_update_weights_propagates_nonzero_rank_drain_failure_without_onload(tmp_path) -> None:
    import torch.multiprocessing as mp

    init_file = str(tmp_path / "gloo_drain_fail")
    mp.spawn(_drain_failure_worker, args=(2, init_file), nprocs=2, join=True)
