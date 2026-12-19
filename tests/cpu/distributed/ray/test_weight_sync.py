# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for weight synchronization: seed engine selection, single engine sync,
parallel sync with fallback, and validate_seed_engine."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest


try:
    from relax.distributed.ray.rollout import ScaleOutStatus, _WeightSyncTimeoutError  # noqa

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

from conftest import (
    AwaitableValue,
    create_test_manager,
    make_engine_group,
    make_mock_args,
    make_mock_engine,
    make_rollout_server,
)


pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="Missing ray/sglang dependencies")


# =================== _get_healthy_seed_engines =============================


class TestGetHealthySeedEngines:
    def test_prefers_initial_engines(self, patch_ray_get):
        """Initial (non-scaled-out) engines come first in the list."""
        e_init = make_mock_engine(weight_version="v1")
        e_scaled = make_mock_engine(weight_version="v1")
        g_init = make_engine_group(engines=[e_init])
        g_scaled = make_engine_group(engines=[e_scaled], is_scaled_out=True)
        srv = make_rollout_server(engine_groups=[g_init, g_scaled])
        manager = create_test_manager(servers={"default": srv})

        candidates = manager._get_healthy_seed_engines("default")
        assert len(candidates) == 2
        assert candidates[0] is e_init

    def test_filters_default_version(self, patch_ray_get):
        """Engines with weight_version='default' are excluded."""
        e1 = make_mock_engine(weight_version="default")
        e2 = make_mock_engine(weight_version="v1")
        g = make_engine_group(engines=[e1, e2])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        candidates = manager._get_healthy_seed_engines("default")
        assert len(candidates) == 1
        assert candidates[0] is e2

    def test_filters_none_version(self, patch_ray_get):
        e1 = make_mock_engine(weight_version=None)
        g = make_engine_group(engines=[e1])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        candidates = manager._get_healthy_seed_engines("default")
        assert len(candidates) == 0

    def test_handles_dead_engines(self, patch_ray_get):
        g = make_engine_group(engines=[None, None])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        candidates = manager._get_healthy_seed_engines("default")
        assert len(candidates) == 0

    def test_handles_exception(self, patch_ray_get):
        e1 = make_mock_engine()
        e1.get_weight_version.remote.side_effect = Exception("dead")
        g = make_engine_group(engines=[e1])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        candidates = manager._get_healthy_seed_engines("default")
        assert len(candidates) == 0

    def test_model_not_found(self, patch_ray_get):
        manager = create_test_manager(servers={})
        assert manager._get_healthy_seed_engines("default") == []

    def test_get_healthy_seed_engine_delegates(self, patch_ray_get):
        """The singular version returns the first candidate."""
        e1 = make_mock_engine(weight_version="v1")
        g = make_engine_group(engines=[e1])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        result = manager._get_healthy_seed_engine("default")
        assert result is e1

    def test_get_healthy_seed_engine_returns_none(self, patch_ray_get):
        manager = create_test_manager(servers={})
        assert manager._get_healthy_seed_engine("default") is None

    def test_filters_stale_engine_missing_from_last_synced_actor_ids(self, patch_ray_get):
        """Engines that missed the latest Actor DCS publication must not be
        chosen as seed even if they are alive and have a non-default
        version."""
        e_stale = make_mock_engine(weight_version="v8")
        e_stale._actor_id.hex.return_value = "actor-stale-v8"
        e_fresh = make_mock_engine(weight_version="v9")
        e_fresh._actor_id.hex.return_value = "actor-fresh-v9"
        g = make_engine_group(engines=[e_stale, e_fresh])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})
        manager._last_synced_actor_ids = {"actor-fresh-v9"}

        candidates = manager._get_healthy_seed_engines("default")
        assert candidates == [e_fresh]

    def test_empty_full_dcs_recipient_intersection_invalidates_cached_seeds(self, patch_ray_get, monkeypatch):
        """F13: When a full DCS weight publication has an empty PP-stage
        recipient intersection (synced_actor_ids=[]), CheckpointEngineClient +
        Actor must report register_recovered_engines([]) and clear
        _last_synced_actor_ids to an empty set so partially updated engines
        from the previous step cannot be selected as seed."""
        import relax.distributed.checkpoint_service.client.engine as client_module
        from relax.distributed.checkpoint_service.client.engine import CheckpointEngineClient

        e_partial = make_mock_engine(weight_version="v8")
        e_partial._actor_id.hex.return_value = "actor-a"
        g = make_engine_group(engines=[e_partial])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        # Before any full publication, initial engine is eligible
        assert manager._get_healthy_seed_engines("default") == [e_partial]

        # Step 1 full publication succeeds on actor-a
        manager.register_recovered_engines(["actor-a"])
        assert manager._get_healthy_seed_engines("default") == [e_partial]

        # Step 2 full publication has disjoint PP stage recipients: stage 0 -> actor-a, stage 1 -> actor-b
        client = object.__new__(CheckpointEngineClient)
        client.role_info = SimpleNamespace(role_name="actor", rank=0)
        client.coordinator_url = "http://coordinator"
        resp = SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"nodes": {"rollout": {"0": {}, "1": {}}}},
        )
        client._http_client = SimpleNamespace(get=AsyncMock(return_value=resp))
        client._backend = SimpleNamespace(
            _is_pp_src_rank=True,
            _lora_adapter_mode=False,
            managed_lora_publication_enabled=False,
            rollout_topology={"0": {"metadata": {"actor_id": "actor-a"}}},
            init_process_group_for_rollout=lambda *_a: None,
            update_weights_for_rollout=lambda *_a: None,
        )
        monkeypatch.setattr(client_module, "get_gloo_group", lambda: "gloo")
        monkeypatch.setattr(client_module.dist, "get_rank", lambda **kw: 0)
        monkeypatch.setattr(client_module.dist, "get_world_size", lambda **kw: 2)
        monkeypatch.setattr(client_module.dist, "broadcast_object_list", lambda *a, **kw: None)
        monkeypatch.setattr(
            client_module.dist,
            "all_gather_object",
            lambda out, val, **kw: out.__setitem__(slice(None), [{"actor-a"}, {"actor-b"}]),
        )
        synced = asyncio.run(client.update_weights_for_rollout(rollout_only=True))
        assert synced == []
        assert synced.full_sync is True

        manager.register_recovered_engines(synced, weight_version=synced.weight_version)
        assert manager._get_healthy_seed_engines("default") == []


# =================== _validate_seed_engine =================================


class TestValidateSeedEngine:
    @pytest.mark.asyncio
    async def test_valid_seed(self):
        engine = make_mock_engine(
            url="http://10.0.0.1:30000",
            weight_version="v1",
        )
        manager = create_test_manager()
        result = await manager._validate_seed_engine(engine)
        assert result is not None
        version, addr = result
        assert version == "v1"
        assert addr == "10.0.0.1"

    @pytest.mark.asyncio
    async def test_invalid_weight_version_default(self):
        engine = make_mock_engine(weight_version="default")
        manager = create_test_manager()
        result = await manager._validate_seed_engine(engine)
        assert result is None

    @pytest.mark.asyncio
    async def test_invalid_weight_version_none(self):
        engine = make_mock_engine(weight_version=None)
        manager = create_test_manager()
        result = await manager._validate_seed_engine(engine)
        assert result is None

    @pytest.mark.asyncio
    async def test_no_url(self):
        engine = make_mock_engine(url=None, weight_version="v1")
        manager = create_test_manager()
        result = await manager._validate_seed_engine(engine)
        assert result is None

    @pytest.mark.asyncio
    async def test_exception_on_get_version(self):
        engine = make_mock_engine(weight_version="v1")
        engine.get_weight_version.remote.side_effect = Exception("dead")
        manager = create_test_manager()
        result = await manager._validate_seed_engine(engine)
        assert result is None


# ================= _sync_single_engine_weights ==============================


class TestSyncSingleEngineWeights:
    @pytest.mark.asyncio
    async def test_successful_sync(self, patch_async_helpers):
        seed = make_mock_engine()
        new = make_mock_engine()
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=2,
            timeout=60,
        )
        assert ok is True
        seed.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        new.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        seed.send_weights_to_remote_instance.remote.assert_called_once()
        new.send_weights_to_remote_instance.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_nccl_init_failure(self, patch_async_helpers):
        seed = make_mock_engine()
        new = make_mock_engine()
        # Simulate NCCL init failure on the new engine
        new.init_weights_send_group_for_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "NCCL error"}
        )
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=1,
            timeout=60,
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_send_weights_failure(self, patch_async_helpers):
        seed = make_mock_engine()
        new = make_mock_engine()
        new.send_weights_to_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "send failed"}
        )
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=1,
            timeout=60,
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_exception_returns_false(self, patch_async_helpers):
        seed = make_mock_engine()
        new = make_mock_engine()
        seed.init_weights_send_group_for_remote_instance.remote.side_effect = RuntimeError("actor dead")
        manager = create_test_manager()

        ok = await manager._sync_single_engine_weights(
            seed_engine=seed,
            new_engine=new,
            engine_index=0,
            total_engines=1,
            master_address="10.0.0.1",
            tp_size=1,
            timeout=60,
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_init_timeout_does_not_retry(self, patch_async_helpers):
        seed = make_mock_engine()
        new = make_mock_engine()

        def hang(**kwargs):
            return asyncio.get_running_loop().create_future()

        seed.init_weights_send_group_for_remote_instance.remote.side_effect = hang
        new.init_weights_send_group_for_remote_instance.remote.side_effect = hang
        manager = create_test_manager()

        with pytest.raises(TimeoutError):
            await manager._sync_single_engine_weights(
                seed_engine=seed,
                new_engine=new,
                engine_index=0,
                total_engines=1,
                master_address="10.0.0.1",
                tp_size=1,
                timeout=0.01,
            )

        seed.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        new.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        seed.send_weights_to_remote_instance.remote.assert_not_called()
        new.send_weights_to_remote_instance.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_send_timeout_does_not_retry(self, patch_async_helpers):
        seed = make_mock_engine()
        new = make_mock_engine()

        def hang(**kwargs):
            return asyncio.get_running_loop().create_future()

        seed.send_weights_to_remote_instance.remote.side_effect = hang
        new.send_weights_to_remote_instance.remote.side_effect = hang
        manager = create_test_manager()

        with pytest.raises(TimeoutError):
            await manager._sync_single_engine_weights(
                seed_engine=seed,
                new_engine=new,
                engine_index=0,
                total_engines=1,
                master_address="10.0.0.1",
                tp_size=1,
                timeout=0.01,
            )

        seed.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        new.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        seed.send_weights_to_remote_instance.remote.assert_called_once()
        new.send_weights_to_remote_instance.remote.assert_called_once()


# ================ _sync_weights_from_seed_engine ===========================


class TestSyncWeightsFromSeedEngine:
    @pytest.mark.asyncio
    async def test_empty_engines_returns_true(self, patch_async_helpers):
        manager = create_test_manager()
        ok = await manager._sync_weights_from_seed_engine([], timeout=10)
        assert ok is True

    @pytest.mark.asyncio
    async def test_no_seed_candidates_returns_false(self, patch_async_helpers):
        # No servers -> no seed candidates
        manager = create_test_manager(servers={})
        new_engine = make_mock_engine()
        ok = await manager._sync_weights_from_seed_engine([new_engine], timeout=10)
        assert ok is False

    @pytest.mark.asyncio
    async def test_timeout_does_not_fall_back_to_another_seed(self, patch_async_helpers):
        seed1 = make_mock_engine(url="http://seed1:1", weight_version="v1")
        seed2 = make_mock_engine(url="http://seed2:1", weight_version="v1")
        new = make_mock_engine()
        group = make_engine_group(engines=[seed1, seed2])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})

        with patch.object(
            manager,
            "_sync_single_engine_weights",
            new_callable=AsyncMock,
            side_effect=_WeightSyncTimeoutError("remote operation timed out"),
        ) as sync:
            ok = await manager._sync_weights_from_seed_engine([new], timeout=60)

        assert ok is False
        sync.assert_awaited_once()
        manager._weight_sync_lock.release.remote.assert_called_once()
        new.continue_generation.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_successful_parallel_sync(self, patch_async_helpers):
        """All engines sync successfully from a single seed."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        new_engines = [make_mock_engine() for _ in range(3)]
        ok = await manager._sync_weights_from_seed_engine(
            new_engines,
            timeout=60,
            model_name="default",
        )
        assert ok is True
        # All new engines should have had flush_cache called
        for e in new_engines:
            e.flush_cache.remote.assert_called()

    @pytest.mark.asyncio
    async def test_seed_fallback_on_failure(self, patch_async_helpers):
        """When the primary seed fails, the next candidate is tried."""
        # First seed: valid but sync will fail
        bad_seed = make_mock_engine(url="http://bad:1", weight_version="v1")
        bad_seed.init_weights_send_group_for_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "NCCL error"}
        )
        # Second seed: good
        good_seed = make_mock_engine(url="http://good:2", weight_version="v1")

        g = make_engine_group(engines=[bad_seed, good_seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        new_engines = [make_mock_engine()]
        ok = await manager._sync_weights_from_seed_engine(
            new_engines,
            timeout=60,
            model_name="default",
        )
        assert ok is True

    @pytest.mark.asyncio
    async def test_all_seeds_fail(self, patch_async_helpers):
        """When all seed candidates fail, sync returns False."""
        bad_seed = make_mock_engine(url="http://bad:1", weight_version="v1")
        bad_seed.init_weights_send_group_for_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "err"}
        )
        g = make_engine_group(engines=[bad_seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        new_engines = [make_mock_engine()]
        ok = await manager._sync_weights_from_seed_engine(
            new_engines,
            timeout=60,
            model_name="default",
        )
        assert ok is False

    @pytest.mark.asyncio
    async def test_none_engines_filtered(self, patch_async_helpers):
        """None entries in new_engines are skipped."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        ok = await manager._sync_weights_from_seed_engine(
            [None, make_mock_engine(), None],
            timeout=60,
            model_name="default",
        )
        assert ok is True

    @pytest.mark.asyncio
    async def test_all_none_engines(self, patch_async_helpers):
        """All-None engine list is treated as empty -> True."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        # The pending list after filtering None is empty, so no sync needed
        # But total_live = 0, so success_count == total_live -> True
        ok = await manager._sync_weights_from_seed_engine(
            [None, None],
            timeout=60,
            model_name="default",
        )
        assert ok is True

    @pytest.mark.asyncio
    async def test_pause_resume_on_new_engines(self, patch_async_helpers):
        """New engines are paused before sync and resumed after."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        new_engine = make_mock_engine()
        await manager._sync_weights_from_seed_engine(
            [new_engine],
            timeout=60,
            model_name="default",
        )
        new_engine.pause_generation.remote.assert_called()
        new_engine.continue_generation.remote.assert_called()

    @pytest.mark.asyncio
    async def test_failed_engine_remains_paused_for_rollback(self, patch_async_helpers):
        """A failed engine must not resume before the caller rolls it back."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        seed.init_weights_send_group_for_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "NCCL error"}
        )
        group = make_engine_group(engines=[seed])
        server = make_rollout_server(engine_groups=[group])
        manager = create_test_manager(servers={"default": server})
        new_engine = make_mock_engine()
        ok = await manager._sync_weights_from_seed_engine(
            [new_engine],
            timeout=60,
            model_name="default",
        )

        assert ok is False
        new_engine.pause_generation.remote.assert_called_once()
        new_engine.continue_generation.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_pause_failure_prevents_weight_sync(self, patch_async_helpers):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        group = make_engine_group(engines=[seed])
        server = make_rollout_server(engine_groups=[group])
        manager = create_test_manager(servers={"default": server})
        new_engine = make_mock_engine()
        new_engine.pause_generation.remote.return_value = AwaitableValue(RuntimeError("pause failed"))

        ok = await manager._sync_weights_from_seed_engine(
            [new_engine],
            timeout=60,
            model_name="default",
        )

        assert ok is False
        seed.init_weights_send_group_for_remote_instance.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_lock_acquired_and_released(self, patch_async_helpers):
        """The weight_sync_lock is acquired and released."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        await manager._sync_weights_from_seed_engine(
            [make_mock_engine()],
            timeout=60,
            model_name="default",
        )
        manager._weight_sync_lock.acquire.remote.assert_called()
        manager._weight_sync_lock.release.remote.assert_called()

    @pytest.mark.asyncio
    async def test_scale_out_claims_lifecycle_owner_before_weight_sync_lock(self, patch_async_helpers):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        group = make_engine_group(engines=[seed])
        server = make_rollout_server(engine_groups=[group])
        manager = create_test_manager(servers={"default": server})

        def acquire_lock():
            assert manager._scale_out_weight_updating is True
            return AwaitableValue(True)

        manager._weight_sync_lock.acquire.remote.side_effect = acquire_lock

        ok = await manager._sync_weights_from_seed_engine(
            [make_mock_engine()],
            timeout=60,
            model_name="default",
        )

        assert ok is True
        assert manager._scale_out_weight_updating is False
        manager._weight_sync_lock.release.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_tent_seed_sync_canonical_finalizer_and_parallel_lock_ownership(self, patch_async_helpers):
        """Canonical TENT clone admits continue_generation/DCS/Router inside
        _weight_sync_lock, and a failing concurrent sibling replica never
        releases an active replica's lock."""
        from relax.distributed.ray.rollout import ScaleOutRequest

        events: list[str] = []
        seed = make_mock_engine(url="http://seed-node:30000", weight_version="v9")
        seed._actor_id.hex.return_value = "seed-actor"
        new = make_mock_engine(url="http://target-node:30000", weight_version="v9")
        new._actor_id.hex.return_value = "new-actor"
        rank_meta = {
            "tp_rank": 0,
            "ok": True,
            "session_id": "target-node:15000",
            "protocol": "tent:rdma",
            "layout_digest": "digest_tp0",
            "segments": [(1000, 4096)],
            "ptrs": [1000],
            "lengths": [1024],
        }

        def _tent_ctrl(prefix):
            def _fn(cmds, **kw):
                events.append(f"{prefix}:{cmds[0]['op']}")
                return AwaitableValue(
                    {
                        "success": True,
                        "phase": "completed",
                        "all_terminated_confirmed": True,
                        "failed_ranks": [],
                        "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                    }
                )

            return _fn

        seed.tent_seed_sync_control.remote.side_effect = _tent_ctrl("seed")
        new.tent_seed_sync_control.remote.side_effect = _tent_ctrl("new")
        new.continue_generation.remote.side_effect = lambda: (
            events.append("continue_generation"),
            AwaitableValue(None),
        )[1]
        new.register_dcs.remote.side_effect = lambda: (events.append("register_dcs"), AwaitableValue(None))[1]
        new.register_to_router.remote.side_effect = lambda: (
            events.append("register_to_router"),
            AwaitableValue(True),
        )[1]

        srv = make_rollout_server(engine_groups=[make_engine_group(engines=[seed])])
        manager = create_test_manager(servers={"default": srv})
        manager.args.scale_weight_sync_precheck = False
        manager._last_synced_actor_ids = {"seed-actor"}
        manager._weight_sync_lock.acquire.remote.side_effect = lambda: (
            events.append("lock_acquire"),
            AwaitableValue(True),
        )[1]
        manager._weight_sync_lock.release.remote.side_effect = lambda: (
            events.append("lock_release"),
            AwaitableValue(None),
        )[1]

        req = ScaleOutRequest(request_id="req-tent-1", model_name="default", status=ScaleOutStatus.CREATING)
        res = await manager._finalize_engine_group_registration(request=req, srv=srv, engines=[new])
        assert res.success is True and "new-actor" in manager._last_synced_actor_ids
        assert events == [
            "new:prepare_target",
            "seed:export_seed",
            "lock_acquire",
            "seed:export_seed",
            "seed:transfer_push",
            "new:finalize_target",
            "continue_generation",
            "register_dcs",
            "register_to_router",
            "lock_release",
        ]
        seed.init_weights_send_group_for_remote_instance.remote.assert_not_called()

        # Parallel sibling failure must not release active replica's _weight_sync_lock
        new_a = make_mock_engine(url="http://target-a:30000", weight_version="v9")
        new_b = make_mock_engine(url="http://target-b:30000", weight_version="v9")
        new_b.pause_generation.remote.return_value = AwaitableValue(RuntimeError("pause failed"))
        a_in_dcs, release_a = asyncio.Event(), asyncio.Event()

        class _GatedRef:
            def __await__(self):
                async def _w():
                    a_in_dcs.set()
                    await release_a.wait()

                return _w().__await__()

        new_a.register_dcs.remote.side_effect = _GatedRef
        srv2 = make_rollout_server(
            engine_groups=[make_engine_group(engines=[make_mock_engine(url="http://s:1", weight_version="v1")])]
        )
        mgr2 = create_test_manager(servers={"default": srv2})
        mgr2.args.scale_weight_sync_precheck = False
        task_a = asyncio.create_task(
            mgr2._finalize_engine_group_registration(request=req, srv=srv2, engines=[new_a], replica_idx=0)
        )
        try:
            await asyncio.wait_for(a_in_dcs.wait(), timeout=3.0)
            res_b = await mgr2._finalize_engine_group_registration(
                request=req, srv=srv2, engines=[new_b], replica_idx=1
            )
            assert res_b.success is False and mgr2._weight_sync_lock.release.remote.call_count == 0
            release_a.set()
            assert (await asyncio.wait_for(task_a, timeout=3.0)).success is True
            assert mgr2._weight_sync_lock.release.remote.call_count == 1
        finally:
            release_a.set()
            await asyncio.gather(task_a, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_in_lock_seed_invalidation_replacement_precheck_and_actor_wait(
        self, patch_async_helpers, monkeypatch
    ):
        """Cover in-lock seed invalidation (retires target MRs), replacement
        seed precheck, and releasing _weight_sync_lock while awaiting active
        Actor publication."""
        from relax.distributed.ray import rollout as rollout_mod

        # 1. No current seed remains in-lock -> retire prepared target MRs and release lock
        seed_a = make_mock_engine(url="http://seed-a:30000", weight_version="v8")
        seed_a._actor_id.hex.return_value = "actor-a"
        seed_b = make_mock_engine(url="http://seed-b:30000", weight_version="v8")
        seed_b._actor_id.hex.return_value = "actor-b"
        target_ops: list[str] = []
        new1 = make_mock_engine(url="http://t1:30000")
        new1.tent_seed_sync_control.remote.side_effect = lambda cmds, **kw: (
            target_ops.append(cmds[0]["op"]),
            AwaitableValue(
                {
                    "success": True,
                    "phase": "pre_write",
                    "all_terminated_confirmed": True,
                    "ranks": [{"tp_rank": r, "ok": True, "session_id": "t:1"} for r in range(len(cmds))],
                }
            ),
        )[1]
        mgr1 = create_test_manager(
            servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[seed_a, seed_b])])}
        )
        mgr1._last_synced_actor_ids = {"actor-a"}
        mgr1._weight_sync_lock.acquire.remote.side_effect = lambda: (
            setattr(mgr1, "_last_synced_actor_ids", {"actor-b"}),
            setattr(seed_b.get_weight_version.remote, "side_effect", RuntimeError("dead")),
            AwaitableValue(True),
        )[2]
        assert await mgr1._sync_weights_from_seed_engine([new1], timeout=60) is False
        assert target_ops == ["prepare_target", "retire_target"]
        mgr1._weight_sync_lock.release.remote.assert_called_once()

        # 2. Replacement seed B runs precheck and waits for active Actor publication after releasing lock
        seed_old = make_mock_engine(url="http://seed-old:30000", weight_version="v8")
        seed_old._actor_id.hex.return_value = "actor-old"
        seed_new = make_mock_engine(url="http://seed-new:30000", weight_version="v8")
        seed_new._actor_id.hex.return_value = "actor-new"
        target2 = make_mock_engine(url="http://t2:30000")
        target2.tent_seed_sync_control.remote.side_effect = lambda cmds, **kw: AwaitableValue(
            {
                "success": True,
                "all_terminated_confirmed": True,
                "ranks": [{"tp_rank": r, "ok": True, "session_id": f"t2:{15000 + r}"} for r in range(len(cmds))],
            }
            if cmds[0]["op"] == "prepare_target"
            else {"success": True, "all_terminated_confirmed": True, "ranks": []}
        )
        mgr2 = create_test_manager(
            servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[seed_old, seed_new])])}
        )
        mgr2.register_recovered_engines(["actor-old"], weight_version="v8")

        prechecked: list[str] = []
        orig_precheck = mgr2._run_scale_weight_sync_precheck
        mgr2._run_scale_weight_sync_precheck = lambda eng, *a, **kw: (
            prechecked.append(eng._actor_id.hex()),
            orig_precheck(eng, *a, **kw),
        )[1]

        lock_events: list[str] = []
        acq_n = 0

        def _acq():
            nonlocal acq_n
            acq_n += 1
            lock_events.append(f"acq:{acq_n}")
            if acq_n == 1:
                mgr2._training_weight_updating = True
            return AwaitableValue(True)

        async def _fake_sleep(_d):
            if acq_n > 0 and mgr2._training_weight_updating:
                assert lock_events[-1] == "rel:1"
                lock_events.append("wait_pub")
                seed_new.get_weight_version.remote.return_value = AwaitableValue("v9")
                mgr2.register_recovered_engines(["actor-new"], weight_version="v9")
                mgr2.set_weight_updating(False)

        monkeypatch.setattr(rollout_mod.asyncio, "sleep", _fake_sleep)
        mgr2._weight_sync_lock.acquire.remote.side_effect = _acq
        mgr2._weight_sync_lock.release.remote.side_effect = lambda: (
            lock_events.append(f"rel:{acq_n}"),
            AwaitableValue(None),
        )[1]

        assert await mgr2._sync_weights_from_seed_engine([target2], timeout=60, run_precheck=True) is True
        assert lock_events == ["acq:1", "rel:1", "wait_pub", "acq:2", "rel:2"]
        assert prechecked == ["actor-old", "actor-new"]
        seed_old.init_weights_send_group_for_remote_instance.remote.assert_not_called()
        seed_new.init_weights_send_group_for_remote_instance.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_tent_failure_classification_eplb_fallback_and_version_read_guard(self, patch_async_helpers):
        """Cover layout mismatch & Dynamic EPLB rejection without NCCL fallback
        (F57), confirmed terminated fallback to NCCL, uncertain in-flight fail-
        closed, unretired export_seed failure, and post-finalize version-read
        timeout guard."""
        rank_meta = {
            "tp_rank": 0,
            "ok": True,
            "session_id": "target:15000",
            "layout_digest": "digest_same",
            "segments": [(1000, 4096)],
            "ptrs": [1000],
            "lengths": [1024],
        }

        # 1. Layout digest mismatch & Dynamic EPLB pre-write error reject without NCCL fallback
        for seed_reply, expected_reason in [
            (
                {"success": True, "all_terminated_confirmed": True, "ranks": [dict(rank_meta, layout_digest="diff")]},
                "layout_mismatch",
            ),
            (
                {"success": False, "error": "Dynamic EPLB is incompatible with physical-slot seed weight cloning"},
                "Dynamic EPLB",
            ),
        ]:
            s = make_mock_engine(url="http://s:1", weight_version="v1")
            t = make_mock_engine(url="http://t:1")
            s.tent_seed_sync_control.remote.return_value = AwaitableValue(seed_reply)
            t.tent_seed_sync_control.remote.return_value = AwaitableValue(
                {
                    "success": True,
                    "all_terminated_confirmed": True,
                    "ranks": [dict(rank_meta, tp_rank=r) for r in range(2)],
                }
            )
            mgr = create_test_manager(
                servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[s])])}
            )
            reasons = []
            assert await mgr._sync_weights_from_seed_engine([t], timeout=60, reason_sink=reasons) is False
            assert any(expected_reason in r.detail for r in reasons)
            s.init_weights_send_group_for_remote_instance.remote.assert_not_called()

        # 2. Terminated transfer failure falls back to in-place NCCL, while uncertain failure fails closed
        for terminated, expect_ok in [(True, True), (False, False)]:
            s1 = make_mock_engine(url="http://s1:1", weight_version="v5")
            s2 = make_mock_engine(url="http://s2:1", weight_version="v5")
            t = make_mock_engine(url="http://t:1")
            s1.tent_seed_sync_control.remote.side_effect = lambda cmds, _term=terminated, **kw: AwaitableValue(
                {
                    "success": True,
                    "all_terminated_confirmed": True,
                    "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                }
                if cmds[0]["op"] == "export_seed"
                else {
                    "success": False,
                    "phase": "in_flight_terminated" if _term else "in_flight_uncertain",
                    "all_terminated_confirmed": _term,
                    "failed_ranks": [1],
                    "error": "transfer failed",
                    "ranks": [],
                }
            )
            t.tent_seed_sync_control.remote.return_value = AwaitableValue(
                {
                    "success": True,
                    "all_terminated_confirmed": True,
                    "ranks": [dict(rank_meta, tp_rank=r) for r in range(2)],
                }
            )
            mgr = create_test_manager(
                servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[s1, s2])])}
            )
            assert await mgr._sync_weights_from_seed_engine([t], timeout=60) is expect_ok
            assert s1.init_weights_send_group_for_remote_instance.remote.called is expect_ok
            s2.tent_seed_sync_control.remote.assert_not_called()

        # 3. export_seed failure with unretired target raises _WeightSyncTimeoutError
        s_unret = make_mock_engine(url="http://s:1", weight_version="v7")
        t_unret = make_mock_engine(url="http://t:1")
        s_unret.tent_seed_sync_control.remote.return_value = AwaitableValue({"success": False, "error": "export err"})
        t_unret.tent_seed_sync_control.remote.return_value = AwaitableValue(
            {"success": False, "all_terminated_confirmed": False}
        )
        mgr_u = create_test_manager(
            servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[s_unret])])}
        )
        with pytest.raises(_WeightSyncTimeoutError, match="Could not confirm target MR retirement"):
            await mgr_u._sync_single_engine_weights_tent(
                s_unret,
                t_unret,
                0,
                1,
                "127.0.0.1",
                "v7",
                tp_size=2,
                timeout=30,
                prepared_target_reply={"success": True, "ranks": [dict(rank_meta, tp_rank=r) for r in range(2)]},
            )

        # 4. Post-finalize get_weight_version timeout retries read once and never retries second seed
        s_p1 = make_mock_engine(url="http://s1:1", weight_version="v5")
        s_p2 = make_mock_engine(url="http://s2:1", weight_version="v5")
        t_p = make_mock_engine(url="http://tp:1")
        ok_reply = AwaitableValue(
            {
                "success": True,
                "all_terminated_confirmed": True,
                "ranks": [dict(rank_meta, tp_rank=r) for r in range(2)],
            }
        )
        s_p1.tent_seed_sync_control.remote.return_value = ok_reply
        t_p.tent_seed_sync_control.remote.return_value = ok_reply
        t_p.get_weight_version.remote.side_effect = [asyncio.TimeoutError(), asyncio.TimeoutError()]
        mgr_p = create_test_manager(
            servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[s_p1, s_p2])])}
        )
        assert await mgr_p._sync_weights_from_seed_engine([t_p], timeout=60, run_precheck=False) is False
        assert t_p.get_weight_version.remote.call_count == 2
        s_p2.tent_seed_sync_control.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_sync_failure_releases_weight_sync_lock(self, patch_async_helpers):
        """A sync that fails on every attempt always releases
        _weight_sync_lock."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        seed.init_weights_send_group_for_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "NCCL error"}
        )
        manager = create_test_manager(
            servers={"default": make_rollout_server(engine_groups=[make_engine_group(engines=[seed])])}
        )
        assert await manager._sync_weights_from_seed_engine([make_mock_engine()], timeout=60) is False
        manager._weight_sync_lock.acquire.remote.assert_called()
        manager._weight_sync_lock.release.remote.assert_called()


# ============= sync_weights_for_scaled_out_engines & rollback ==============


class TestSyncWeightsForScaledOutEngines:
    @pytest.mark.asyncio
    async def test_scaled_out_resync_and_nccl_atomic_refresh_post_load(self, patch_async_helpers):
        """F48: Scaled-out re-sync and NCCL scale-out commit flush_cache and
        weight_version atomically inside refresh_post_load when supported,
        aborting before version commit on refresh failure and falling back to
        explicit flush_cache + update_weight_version when loader_unavailable."""
        manager_empty = create_test_manager(servers={})
        assert (await manager_empty.sync_weights_for_scaled_out_engines("missing"))["success"] is False

        srv_init_only = make_rollout_server(
            engine_groups=[make_engine_group(engines=[make_mock_engine()], is_scaled_out=False)]
        )
        res_none = await create_test_manager(servers={"default": srv_init_only}).sync_weights_for_scaled_out_engines()
        assert res_none["success"] is True and res_none["synced_count"] == 0

        seed = make_mock_engine(url="http://seed:1", weight_version="v11")
        target = make_mock_engine(url="http://target:1", weight_version="default")
        calls: list[tuple] = []
        reply_box = {
            "val": {"success": False, "phase": "pre_write", "loader_unavailable": False, "error": "derived err"}
        }

        def _ctrl(cmds, **kw):
            calls.append(("tent_ctrl", cmds[0]["op"], kw.get("flush_cache"), kw.get("weight_version")))
            return AwaitableValue(dict(reply_box["val"]))

        target.tent_seed_sync_control.remote.side_effect = _ctrl
        target.flush_cache.remote.side_effect = lambda: (calls.append(("flush_cache",)), AwaitableValue(True))[1]
        target.update_weight_version.remote.side_effect = lambda v: (
            calls.append(("version", v)),
            AwaitableValue({"success": True}),
        )[1]

        srv = make_rollout_server(
            engine_groups=[make_engine_group(engines=[seed]), make_engine_group(engines=[target], is_scaled_out=True)]
        )
        mgr = create_test_manager(args=make_mock_args(scale_weight_sync_backend="nccl"), servers={"default": srv})

        # 1. refresh_post_load failure aborts without committing version
        assert (await mgr.sync_weights_for_scaled_out_engines())["success"] is False
        assert calls == [("tent_ctrl", "refresh_post_load", True, "v11")]
        seed.tent_seed_sync_control.remote.assert_not_called()

        # 2. Atomic refresh_post_load commits flush_cache=True and weight_version="v11" in one collective call
        calls.clear()
        reply_box["val"] = {"success": True, "phase": "completed"}
        res_ok = await mgr.sync_weights_for_scaled_out_engines()
        assert res_ok["success"] is True and res_ok["synced_count"] == 1
        assert calls == [("tent_ctrl", "refresh_post_load", True, "v11")]

        # 3. External/loader_unavailable target falls back to explicit flush_cache -> update_weight_version
        calls.clear()
        reply_box["val"] = {"success": False, "loader_unavailable": True}
        assert await mgr._sync_weights_from_seed_engine([target], timeout=60, allow_tent=False) is True
        assert calls == [("tent_ctrl", "refresh_post_load", True, "v11"), ("flush_cache",), ("version", "v11")]

    @pytest.mark.asyncio
    async def test_admission_abort_and_partial_prepare_or_registration_rollback(self, patch_async_helpers):
        """Cover continue_generation/flush_cache abort, partial prepare_target
        retire before NCCL fallback, partial DCS/Router rollback before lock
        release, and unconfirmed v9 recipient report seed rejection."""
        from relax.distributed.ray.rollout import ScaleOutRequest

        seed_a = make_mock_engine(url="http://a:1", weight_version="v8")
        seed_a._actor_id.hex.return_value = "actor-a"
        seed_b = make_mock_engine(url="http://b:1", weight_version="v8")
        seed_b._actor_id.hex.return_value = "actor-b"
        srv = make_rollout_server(engine_groups=[make_engine_group(engines=[seed_a, seed_b])])
        mgr = create_test_manager(servers={"default": srv})

        # Unconfirmed recipient report at v9 rejects stale v8 seed
        mgr.register_recovered_engines(["actor-a", "actor-b"], weight_version="v8")
        seed_b.get_weight_version.remote.return_value = AwaitableValue("v9")
        assert mgr._get_healthy_seed_engines() == []
        mgr.register_recovered_engines(["actor-b"], weight_version="v9")
        assert mgr._get_healthy_seed_engines() == [seed_b]

        # Partial prepare_target failure retires target before NCCL fallback
        prep_ops: list[str] = []
        t_partial = make_mock_engine(url="http://tp:1")
        t_partial.tent_seed_sync_control.remote.side_effect = lambda cmds, **kw: (
            prep_ops.append(cmds[0]["op"]),
            AwaitableValue(
                {
                    "success": False,
                    "phase": "pre_write",
                    "all_terminated_confirmed": True,
                    "failed_ranks": [1],
                    "ranks": [],
                }
                if cmds[0]["op"] == "prepare_target"
                else {"success": True, "all_terminated_confirmed": True, "ranks": []}
            ),
        )[1]
        assert await mgr._sync_weights_from_seed_engine([t_partial], timeout=60) is True
        assert prep_ops == ["prepare_target", "retire_target", "refresh_post_load"]

        # Partial Router failure unregisters both Router and DCS inside _weight_sync_lock
        events: list[str] = []
        mgr._weight_sync_lock.release.remote.side_effect = lambda: (
            events.append("lock_released"),
            AwaitableValue(None),
        )[1]
        r0, r1 = make_mock_engine(url="http://r0:1"), make_mock_engine(url="http://r1:1")
        r0.register_to_router.remote.return_value = AwaitableValue(True)
        r1.register_to_router.remote.return_value = AwaitableValue(False)
        for name, eng in [("r0", r0), ("r1", r1)]:
            eng.unregister_from_router = SimpleNamespace(
                remote=lambda wait_for_removal=False, _n=name: (
                    events.append(f"{_n}_router:{wait_for_removal}"),
                    AwaitableValue(True),
                )[1]
            )
            eng.unregister_dcs.remote.side_effect = lambda _n=name: (events.append(f"{_n}_dcs"), AwaitableValue(True))[
                1
            ]
        req = ScaleOutRequest(
            request_id="req-r", status=ScaleOutStatus.CREATING, model_name="default", timeout_secs=60
        )
        assert (await mgr._finalize_engine_group_registration(req, srv, engines=[r0, r1])).success is False
        assert events.index("r0_router:True") < events.index("lock_released")
        assert events.index("r0_dcs") < events.index("lock_released")

    @pytest.mark.asyncio
    async def test_dcs_quarantine_client_cancel_and_external_router_readmission_guard(
        self, patch_ray_get, patch_async_helpers
    ):
        """Cover DCS rollback actor kill + post-lock confirm_dcs_topology_clean
        quarantine (F25), CheckpointEngineClient cancel/temp-client retry,
        keep_partial actual assigned rank (F50), and external Router quarantine
        blocking/reconciling same-URL re-admission without touching active
        admitted owners (F49 + F56)."""
        from relax.distributed.checkpoint_service.client.engine import CheckpointEngineClient
        from relax.distributed.checkpoint_service.config import DCSConfig
        from relax.distributed.ray.rollout import ScaleOutRequest

        # 1. CheckpointEngineClient cancel_registration + closed _http_client retry
        client = CheckpointEngineClient(
            args=SimpleNamespace(),
            coordinator_url="http://coord:9000",
            role="rollout",
            rank=4,
            ip="127.0.0.1",
            port=25000,
            metadata={"actor_id": "actor-delayed"},
            config=DCSConfig(max_retries=3, retry_delay_seconds=0.01),
        )
        post_calls = 0

        class _FakeHttp:
            async def post(self, url, json=None):
                nonlocal post_calls
                post_calls += 1
                raise ConnectionError("first register timed out")

            async def delete(self, url, params=None):
                return SimpleNamespace(
                    status_code=404, json=lambda: {"detail": "Node not found"}, raise_for_status=lambda: None
                )

        client._http_client = _FakeHttp()
        reg_task = asyncio.create_task(client._register())
        await asyncio.sleep(0.002)
        assert await client.unregister() is True
        with pytest.raises(RuntimeError, match="DCS registration cancelled"):
            await reg_task
        assert post_calls == 1 and client.is_registered is False

        client._registered = True
        client._http_client = None
        codes = [503, 200]

        class _TempClient:
            def __init__(self, *a, **kw):
                pass

            async def delete(self, url, params=None):
                code = codes.pop(0)
                return SimpleNamespace(
                    status_code=code,
                    json=lambda: {},
                    raise_for_status=lambda: (_ for _ in ()).throw(RuntimeError("503")) if code >= 400 else None,
                )

            async def aclose(self):
                pass

        with patch("relax.distributed.checkpoint_service.client.engine.httpx.AsyncClient", _TempClient):
            assert await client.unregister() is False and client.is_registered is True
            assert await client.unregister() is True and client.is_registered is False

        # 2. External Router quarantine + F50 actual rank + F56 same-URL re-admission guard
        e_seed = make_mock_engine(url="http://10.0.0.1:30000", weight_version="v1")
        srv = make_rollout_server(
            engine_groups=[make_engine_group(engines=[e_seed], num_gpus_per_engine=1)],
            router_ip="127.0.0.1",
            router_port=3000,
        )
        args = make_mock_args(
            rollout_external=True,
            scale_out_partial_success_policy="keep_partial",
            coordinator_url="http://coord:9000",
            rollout_num_gpus_per_engine=1,
        )
        mgr = create_test_manager(args=args, servers={"default": srv})
        mgr._active_generations = 0
        mgr._draining = False

        ext_url = "http://127.0.0.1:30011"
        e_ext = make_mock_engine(url=ext_url, weight_version="v1")
        e_ext._actor_id = SimpleNamespace(hex=lambda: "actor-ext-rank2")
        pause_calls = 0

        def _pause_on_rollback():
            nonlocal pause_calls
            pause_calls += 1
            if pause_calls == 1:
                return AwaitableValue(None)
            raise RuntimeError("actor dead")

        e_ext.pause_generation.remote.side_effect = _pause_on_rollback
        e_ext.register_to_router.remote.return_value = AwaitableValue(False)
        e_ext.unregister_from_router.remote.return_value = AwaitableValue(False)
        e_ext.unregister_dcs.remote.side_effect = asyncio.TimeoutError("wedged")
        e_ext.shutdown.remote.side_effect = asyncio.TimeoutError("wedged")

        coord_ok, router_ok = {"v": False}, {"v": False}
        router_workers: list[dict] = [{"id": "w-ext-11", "url": ext_url}]
        delete_ranks: list[int] = []
        paused_urls: list[str] = []

        def fake_post(url, *a, **kw):
            paused_urls.append(url)
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

        def fake_get(url, *a, **kw):
            if not router_ok["v"]:
                raise ConnectionError("router unreachable")
            return SimpleNamespace(
                status_code=200, raise_for_status=lambda: None, json=lambda: {"workers": list(router_workers)}
            )

        def fake_delete(url, params=None, *a, **kw):
            if "/workers/" in url:
                if not router_ok["v"]:
                    raise ConnectionError("router unreachable")
                wid = url.rsplit("/workers/", 1)[-1]
                router_workers[:] = [w for w in router_workers if w.get("id") != wid]
                return SimpleNamespace(status_code=200, raise_for_status=lambda: None)
            if params and "rank" in params:
                delete_ranks.append(int(params["rank"]))
            if not coord_ok["v"]:
                raise ConnectionError("coord 503")
            return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

        req = ScaleOutRequest(
            request_id="req-ext", status=ScaleOutStatus.CREATING, model_name="default", timeout_secs=60
        )
        with (
            patch("relax.distributed.ray.rollout.requests.post", side_effect=fake_post),
            patch("relax.distributed.ray.rollout.requests.get", side_effect=fake_get),
            patch("relax.distributed.ray.rollout.requests.delete", side_effect=fake_delete),
            patch("relax.backends.sglang.sglang_engine.requests.get", side_effect=fake_get),
            patch("relax.backends.sglang.sglang_engine.requests.delete", side_effect=fake_delete),
            patch("relax.distributed.ray.rollout.ray.kill") as mock_kill,
        ):
            res = await mgr._finalize_engine_group_registration(
                req,
                srv,
                engines=[e_ext],
                rank_offset=1,
                router_ip="127.0.0.1",
                router_port=3000,
                engine_ranks={e_ext: 2},
                engine_worker_urls={e_ext: ext_url},
            )
            assert res.success is False
            assert mock_kill.called
            assert delete_ranks == [2]
            assert (2, "actor-ext-rank2") in mgr._pending_failed_dcs_revocations
            assert ("http://127.0.0.1:3000", ext_url) in mgr._pending_failed_router_removals
            assert f"{ext_url}/pause_generation" in paused_urls

            # Both confirm_dcs_topology_clean and same-URL scale-out re-admission fail closed while Router is unreachable (F56)
            coord_ok["v"] = True
            assert mgr.confirm_dcs_topology_clean() is False
            readmit_conflict = mgr.create_scale_out_request(engine_urls=[ext_url], model_name="default")
            assert readmit_conflict["status"] == "CONFLICT"

            # Once Router recovers, create_scale_out_request reconciles stale worker removal and admits the URL cleanly
            router_ok["v"] = True
            readmit_ok = mgr.create_scale_out_request(engine_urls=[ext_url], model_name="default")
            assert readmit_ok["status"] == "PENDING"
            assert mgr._pending_failed_router_removals == {}
            assert router_workers == []

            # F56 active-owner guard: if an active engine owns a URL, stale quarantine drops without pausing or deleting it
            paused_urls.clear()
            router_workers.append({"id": "w-seed", "url": "http://10.0.0.1:30000"})
            mgr._pending_failed_router_removals[("http://127.0.0.1:3000", "http://10.0.0.1:30000")] = {
                "actor_id": "stale-old-actor"
            }
            assert mgr._reconcile_pending_failed_router_removals() is True
            assert paused_urls == []
            assert router_workers == [{"id": "w-seed", "url": "http://10.0.0.1:30000"}]
