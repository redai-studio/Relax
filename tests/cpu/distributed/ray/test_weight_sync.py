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
    async def test_tent_seed_sync_admits_dcs_and_router_before_releasing_lock(self, patch_async_helpers):
        """F5: When _finalize_engines runs with TENT seed cloning,
        continue_generation, register_dcs, and register_to_router must all
        complete through the single canonical finalizer flow BEFORE
        _weight_sync_lock is released."""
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
            "t_reg_ms": 5.0,
        }

        def seed_tent_ctrl(cmds, **kwargs):
            op = cmds[0]["op"]
            events.append(f"seed:{op}")
            return AwaitableValue(
                {
                    "success": True,
                    "phase": "completed",
                    "all_terminated_confirmed": True,
                    "failed_ranks": [],
                    "ranks": [dict(rank_meta, tp_rank=r, session_id="seed-node:15000") for r in range(len(cmds))],
                }
            )

        def new_tent_ctrl(cmds, **kwargs):
            op = cmds[0]["op"]
            events.append(f"new:{op}")
            return AwaitableValue(
                {
                    "success": True,
                    "phase": "completed",
                    "all_terminated_confirmed": True,
                    "failed_ranks": [],
                    "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                }
            )

        seed.tent_seed_sync_control.remote.side_effect = seed_tent_ctrl
        new.tent_seed_sync_control.remote.side_effect = new_tent_ctrl
        new.continue_generation.remote.side_effect = lambda: (
            events.append("continue_generation"),
            AwaitableValue(None),
        )[1]
        new.register_dcs.remote.side_effect = lambda: (events.append("register_dcs"), AwaitableValue(None))[1]
        new.register_to_router.remote.side_effect = lambda: (
            events.append("register_to_router"),
            AwaitableValue(True),
        )[1]

        group = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[group])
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
        result = await manager._finalize_engine_group_registration(request=req, srv=srv, engines=[new])

        assert result.success is True
        assert "new-actor" in manager._last_synced_actor_ids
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

    @pytest.mark.asyncio
    async def test_aborts_scale_out_when_no_current_seed_remains_in_lock(self, patch_async_helpers):
        """F4: If out-of-lock preparation selects seed A (v8) and prepares target
        TENT MRs, but while waiting for _weight_sync_lock Actor publishes v9
        only to B and B is dead/unavailable when in_lock_candidates is
        refreshed, scale-out must abort, retire prepared target MRs, and
        reliably release _weight_sync_lock without reusing stale candidate A."""
        seed_a = make_mock_engine(url="http://seed-a:30000", weight_version="v8")
        seed_a._actor_id.hex.return_value = "actor-a"
        seed_b = make_mock_engine(url="http://seed-b:30000", weight_version="v8")
        seed_b._actor_id.hex.return_value = "actor-b"
        new = make_mock_engine(url="http://target-node:30000", weight_version="default")

        new_ops: list[str] = []

        def new_tent_ctrl(cmds, **kwargs):
            new_ops.append(cmds[0]["op"])
            return AwaitableValue(
                {
                    "success": True,
                    "phase": "pre_write",
                    "all_terminated_confirmed": True,
                    "ranks": [{"tp_rank": r, "ok": True, "session_id": "target-node:15000"} for r in range(len(cmds))],
                }
            )

        new.tent_seed_sync_control.remote.side_effect = new_tent_ctrl

        group = make_engine_group(engines=[seed_a, seed_b])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})
        manager._last_synced_actor_ids = {"actor-a"}

        def acquire_and_invalidate_seeds():
            # Actor published v9 only to actor-b, and seed_b then crashed before in-lock refresh
            manager._last_synced_actor_ids = {"actor-b"}
            seed_b.get_weight_version.remote.side_effect = RuntimeError("seed_b crashed")
            return AwaitableValue(True)

        manager._weight_sync_lock.acquire.remote.side_effect = acquire_and_invalidate_seeds
        ok = await manager._sync_weights_from_seed_engine([new], timeout=60)

        assert ok is False
        assert new_ops == ["prepare_target", "retire_target"]
        seed_a.init_weights_send_group_for_remote_instance.remote.assert_not_called()
        new.continue_generation.remote.assert_not_called()
        manager._weight_sync_lock.release.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_parallel_scale_out_failed_sibling_does_not_release_active_replica_lock(self, patch_async_helpers):
        """When two replica finalizers A and B run concurrently and B fails
        before acquiring _weight_sync_lock while A is holding the lock and
        awaiting register_dcs, B's cleanup must not release A's lock."""
        from relax.distributed.ray.rollout import ScaleOutRequest

        seed = make_mock_engine(url="http://seed-node:30000", weight_version="v1")
        seed._actor_id.hex.return_value = "seed-actor"
        new_a = make_mock_engine(url="http://target-a:30000", weight_version="v1")
        new_a._actor_id.hex.return_value = "new-actor-a"
        new_b = make_mock_engine(url="http://target-b:30000", weight_version="v1")
        new_b._actor_id.hex.return_value = "new-actor-b"
        new_b.pause_generation.remote.return_value = AwaitableValue(RuntimeError("pause failed on B"))

        a_in_dcs = asyncio.Event()
        release_a_dcs = asyncio.Event()

        class _GatedDcsRef:
            def __await__(self):
                async def _wait():
                    a_in_dcs.set()
                    await release_a_dcs.wait()

                return _wait().__await__()

        new_a.register_dcs.remote.side_effect = lambda: _GatedDcsRef()

        group = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[group])
        manager = create_test_manager(servers={"default": srv})
        manager.args.scale_weight_sync_precheck = False

        req = ScaleOutRequest(request_id="req-parallel", model_name="default", status=ScaleOutStatus.CREATING)
        task_a = asyncio.create_task(
            manager._finalize_engine_group_registration(request=req, srv=srv, engines=[new_a], replica_idx=0)
        )
        wait_dcs_task = asyncio.create_task(a_in_dcs.wait())
        try:
            done, _ = await asyncio.wait(
                {task_a, wait_dcs_task},
                timeout=5.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if task_a in done:
                await task_a
                pytest.fail("Replica A exited before reaching register_dcs")
            assert a_in_dcs.is_set(), "Timed out waiting for Replica A to reach register_dcs"
            assert manager._weight_sync_lock.acquire.remote.call_count == 1
            assert manager._weight_sync_lock.release.remote.call_count == 0

            # Replica B fails at pause_generation before acquiring _weight_sync_lock
            res_b = await manager._finalize_engine_group_registration(
                request=req, srv=srv, engines=[new_b], replica_idx=1
            )
            assert res_b.success is False
            # Replica B MUST NOT have released Replica A's lock while A is still awaiting register_dcs
            assert manager._weight_sync_lock.release.remote.call_count == 0
            assert manager._is_weight_updating is True

            release_a_dcs.set()
            res_a = await asyncio.wait_for(task_a, timeout=5.0)
            assert res_a.success is True
            assert manager._weight_sync_lock.release.remote.call_count == 1
            assert manager._is_weight_updating is False
        finally:
            wait_dcs_task.cancel()
            release_a_dcs.set()
            if not task_a.done():
                task_a.cancel()
            await asyncio.gather(task_a, wait_dcs_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_in_lock_replacement_seed_runs_precheck_before_sync(self, patch_async_helpers):
        """F6: When run_precheck=True and the out-of-lock prechecked seed A is
        superseded by B while waiting for _weight_sync_lock, RolloutManager must
        run precheck on replacement seed B before syncing from B."""
        seed_a = make_mock_engine(url="http://seed-a:30000", weight_version="v8")
        seed_a._actor_id.hex.return_value = "actor-a"
        seed_b = make_mock_engine(url="http://seed-b:30000", weight_version="v8")
        seed_b._actor_id.hex.return_value = "actor-b"
        new = make_mock_engine(url="http://target-node:30000", weight_version="default")
        new.tent_seed_sync_control.remote.return_value = AwaitableValue(
            {
                "success": True,
                "phase": "pre_write",
                "all_terminated_confirmed": True,
                "ranks": [{"tp_rank": r, "ok": True, "session_id": "target-node:15000"} for r in range(2)],
            }
        )

        group = make_engine_group(engines=[seed_a, seed_b])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})
        manager._last_synced_actor_ids = {"actor-a"}

        prechecked_seeds: list[str] = []
        orig_precheck = manager._run_scale_weight_sync_precheck

        async def record_precheck(seed_eng, *args, **kwargs):
            prechecked_seeds.append(seed_eng._actor_id.hex())
            return await orig_precheck(seed_eng, *args, **kwargs)

        manager._run_scale_weight_sync_precheck = record_precheck
        manager._weight_sync_lock.acquire.remote.side_effect = lambda: (
            setattr(seed_b.get_weight_version.remote, "return_value", AwaitableValue("v9")),
            setattr(manager, "_last_synced_actor_ids", {"actor-b"}),
            AwaitableValue(True),
        )[2]

        ok = await manager._sync_weights_from_seed_engine([new], timeout=60, run_precheck=True)
        assert ok is True
        assert prechecked_seeds == ["actor-a", "actor-b"]
        seed_a.init_weights_send_group_for_remote_instance.remote.assert_not_called()
        seed_b.init_weights_send_group_for_remote_instance.remote.assert_called_once()

    @pytest.mark.asyncio
    async def test_tent_layout_mismatch_rejects_without_nccl_fallback(self, patch_async_helpers):
        """A parameter layout digest mismatch between seed and target must fail
        immediately without falling back to NCCL broadcast."""
        seed = make_mock_engine(url="http://seed-node:30000", weight_version="v1")
        new = make_mock_engine(url="http://target-node:30000", weight_version="default")

        seed.tent_seed_sync_control.remote.return_value = AwaitableValue(
            {
                "success": True,
                "phase": "pre_write",
                "all_terminated_confirmed": True,
                "ranks": [
                    {
                        "tp_rank": 0,
                        "ok": True,
                        "layout_digest": "digest_seed",
                        "ptrs": [1],
                        "lengths": [4],
                        "segments": [(1, 4)],
                    }
                ],
            }
        )
        new.tent_seed_sync_control.remote.return_value = AwaitableValue(
            {
                "success": True,
                "phase": "pre_write",
                "all_terminated_confirmed": True,
                "ranks": [
                    {
                        "tp_rank": 0,
                        "ok": True,
                        "layout_digest": "digest_target_different",
                        "ptrs": [1],
                        "lengths": [4],
                        "segments": [(1, 4)],
                    }
                ],
            }
        )

        group = make_engine_group(engines=[seed])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})
        reasons = []
        ok = await manager._sync_weights_from_seed_engine([new], timeout=60, reason_sink=reasons)

        assert ok is False
        assert any("layout_mismatch" in r.detail for r in reasons)
        seed.init_weights_send_group_for_remote_instance.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_tent_partial_write_confirmed_terminated_falls_back_to_inplace_nccl(self, patch_async_helpers):
        """When TP rank 1 fails mid-transfer with confirmed batch termination
        and target MR retirement, RolloutManager must fall back in-place to
        NCCL overwrite and update weight_version."""
        seed = make_mock_engine(url="http://seed-node:30000", weight_version="v5")
        new = make_mock_engine(url="http://target-node:30000", weight_version="default")
        new.update_weight_version.remote.return_value = AwaitableValue({"success": True})

        rank_meta = {
            "tp_rank": 0,
            "ok": True,
            "session_id": "target-node:15000",
            "layout_digest": "digest_same",
            "segments": [(1000, 4096)],
            "ptrs": [1000],
            "lengths": [1024],
        }

        def seed_ctrl(cmds, **kwargs):
            if cmds[0]["op"] == "export_seed":
                return AwaitableValue(
                    {
                        "success": True,
                        "all_terminated_confirmed": True,
                        "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                    }
                )
            return AwaitableValue(
                {
                    "success": False,
                    "phase": "in_flight_terminated",
                    "all_terminated_confirmed": True,
                    "failed_ranks": [1],
                    "error": "rank 1 pre-submit error",
                    "ranks": [
                        {"tp_rank": 0, "ok": True, "terminated_confirmed": True},
                        {"tp_rank": 1, "ok": False, "terminated_confirmed": True},
                    ],
                }
            )

        def new_ctrl(cmds, **kwargs):
            return AwaitableValue(
                {
                    "success": True,
                    "all_terminated_confirmed": True,
                    "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                }
            )

        seed.tent_seed_sync_control.remote.side_effect = seed_ctrl
        new.tent_seed_sync_control.remote.side_effect = new_ctrl

        group = make_engine_group(engines=[seed])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})
        ok = await manager._sync_weights_from_seed_engine([new], timeout=60)

        assert ok is True
        seed.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        seed.send_weights_to_remote_instance.remote.assert_called_once()
        new.update_weight_version.remote.assert_called_once_with("v5")

    @pytest.mark.asyncio
    async def test_tent_uncertain_inflight_failure_fails_closed_without_fallback(self, patch_async_helpers):
        """An unconfirmed in-flight TENT transfer failure must fail closed
        without falling back to NCCL or trying another seed, keeping the target
        paused."""
        seed1 = make_mock_engine(url="http://seed-node1:30000", weight_version="v5")
        seed2 = make_mock_engine(url="http://seed-node2:30000", weight_version="v5")
        new = make_mock_engine(url="http://target-node:30000", weight_version="default")

        rank_meta = {
            "tp_rank": 0,
            "ok": True,
            "session_id": "target-node:15000",
            "layout_digest": "digest_same",
            "segments": [(1000, 4096)],
            "ptrs": [1000],
            "lengths": [1024],
        }

        def seed_ctrl(cmds, **kwargs):
            if cmds[0]["op"] == "export_seed":
                return AwaitableValue(
                    {
                        "success": True,
                        "all_terminated_confirmed": True,
                        "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                    }
                )
            return AwaitableValue(
                {
                    "success": False,
                    "phase": "in_flight_uncertain",
                    "all_terminated_confirmed": False,
                    "failed_ranks": [1],
                    "error": "TENT transfer timed out",
                    "ranks": [],
                }
            )

        seed1.tent_seed_sync_control.remote.side_effect = seed_ctrl
        new.tent_seed_sync_control.remote.return_value = AwaitableValue(
            {
                "success": True,
                "all_terminated_confirmed": True,
                "ranks": [dict(rank_meta, tp_rank=r) for r in range(2)],
            }
        )

        group = make_engine_group(engines=[seed1, seed2])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})
        ok = await manager._sync_weights_from_seed_engine([new], timeout=60)

        assert ok is False
        seed1.init_weights_send_group_for_remote_instance.remote.assert_not_called()
        seed2.tent_seed_sync_control.remote.assert_not_called()
        new.continue_generation.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_sync_failure_releases_weight_sync_lock(self, patch_async_helpers):
        """A sync that fails on every attempt still ALWAYS releases the shared
        weight-sync lock (P0 invariant).

        The lock is the SAME distributed lock every training weight update
        acquires; retaining it on failure would hang training forever. The
        finally block must release it unconditionally regardless of why sync
        failed.
        """
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        seed.init_weights_send_group_for_remote_instance.remote.return_value = AwaitableValue(
            {"success": False, "message": "NCCL error"}
        )
        group = make_engine_group(engines=[seed])
        server = make_rollout_server(engine_groups=[group])
        manager = create_test_manager(servers={"default": server})

        ok = await manager._sync_weights_from_seed_engine(
            [make_mock_engine()],
            timeout=60,
            model_name="default",
        )

        assert ok is False
        manager._weight_sync_lock.acquire.remote.assert_called()
        # P0 invariant: the shared training lock is released even when sync fails.
        manager._weight_sync_lock.release.remote.assert_called()


# ============= sync_weights_for_scaled_out_engines =========================


class TestSyncWeightsForScaledOutEngines:
    @pytest.mark.asyncio
    async def test_no_scaled_out_engines(self, patch_async_helpers):
        """Returns success with synced_count=0 when no scaled-out engines."""
        g = make_engine_group(engines=[make_mock_engine()], is_scaled_out=False)
        srv = make_rollout_server(engine_groups=[g])
        manager = create_test_manager(servers={"default": srv})

        result = await manager.sync_weights_for_scaled_out_engines()
        assert result["success"] is True
        assert result["synced_count"] == 0

    @pytest.mark.asyncio
    async def test_model_not_found(self, patch_async_helpers):
        manager = create_test_manager(servers={})
        result = await manager.sync_weights_for_scaled_out_engines("missing")
        assert result["success"] is False

    @pytest.mark.asyncio
    async def test_syncs_scaled_out_engines(self, patch_async_helpers):
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g_init = make_engine_group(engines=[seed])
        e_scaled = make_mock_engine()
        g_scaled = make_engine_group(engines=[e_scaled], is_scaled_out=True)
        srv = make_rollout_server(engine_groups=[g_init, g_scaled])
        manager = create_test_manager(servers={"default": srv})

        result = await manager.sync_weights_for_scaled_out_engines()
        assert result["success"] is True
        assert result["synced_count"] == 1
        # Item 3c: Re-syncing already-admitted scaled-out engines must not enable TENT
        seed.tent_seed_sync_control.remote.assert_not_called()
        e_scaled.tent_seed_sync_control.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_continue_generation_and_flush_cache_failures_abort_admission(self, patch_async_helpers):
        """Item 2a: If continue_generation raises or NCCL fallback flush_cache
        fails, finalizer must fail and never register DCS or Router."""
        from relax.distributed.ray.rollout import ScaleOutRequest, ScaleOutStatus

        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g_init = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g_init])
        manager = create_test_manager(servers={"default": srv})

        # Case 1: continue_generation raises -> finalizer fails before DCS/Router
        new_resume_fail = make_mock_engine(url="http://new1:1")
        new_resume_fail.continue_generation.remote.return_value = AwaitableValue(RuntimeError("resume RPC failed"))
        req1 = ScaleOutRequest(
            request_id="req-resume-fail",
            status=ScaleOutStatus.CREATING,
            model_name="default",
            timeout_secs=60,
        )
        res1 = await manager._finalize_engine_group_registration(req1, srv, engines=[new_resume_fail])
        assert res1.success is False
        new_resume_fail.register_dcs.remote.assert_not_called()
        new_resume_fail.register_to_router.remote.assert_not_called()

        # Case 2: NCCL fallback flush_cache fails -> finalizer fails before resume/DCS/Router
        new_flush_fail = make_mock_engine(url="http://new2:1")
        new_flush_fail.flush_cache.remote.return_value = AwaitableValue(RuntimeError("flush RPC failed"))
        req2 = ScaleOutRequest(
            request_id="req-flush-fail",
            status=ScaleOutStatus.CREATING,
            model_name="default",
            timeout_secs=60,
        )
        res2 = await manager._finalize_engine_group_registration(req2, srv, engines=[new_flush_fail])
        assert res2.success is False
        new_flush_fail.continue_generation.remote.assert_not_called()
        new_flush_fail.register_dcs.remote.assert_not_called()
        new_flush_fail.register_to_router.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_partial_prepare_target_failure_retires_target_before_nccl_fallback(self, patch_async_helpers):
        """Item 2b: If TP0 registers target MRs and TP1 fails prepare_target,
        RolloutManager must confirm retire_target before falling back to in-
        place NCCL; if retire_target fails, the dirty instance must not be
        reused."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g_init = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g_init])
        manager = create_test_manager(servers={"default": srv})

        ops_called: list[str] = []

        def target_ctrl_retired_ok(cmds, **kw):
            op = cmds[0]["op"]
            ops_called.append(op)
            if op == "prepare_target":
                return AwaitableValue(
                    {
                        "success": False,
                        "phase": "pre_write",
                        "all_terminated_confirmed": True,
                        "failed_ranks": [1],
                        "ranks": [
                            {"tp_rank": 0, "ok": True, "terminated_confirmed": True},
                            {"tp_rank": 1, "ok": False, "terminated_confirmed": True},
                        ],
                    }
                )
            return AwaitableValue({"success": True, "all_terminated_confirmed": True, "ranks": []})

        new_ok = make_mock_engine(url="http://new-ok:1")
        new_ok.tent_seed_sync_control.remote.side_effect = target_ctrl_retired_ok
        ok = await manager._sync_weights_from_seed_engine([new_ok], timeout=60)
        assert ok is True
        assert ops_called == ["prepare_target", "retire_target"]
        new_ok.init_weights_send_group_for_remote_instance.remote.assert_called_once()

        # If retire_target cannot confirm cleanup, abort without running NCCL fallback
        ops_called.clear()

        def target_ctrl_retire_fail(cmds, **kw):
            op = cmds[0]["op"]
            ops_called.append(op)
            return AwaitableValue({"success": False, "all_terminated_confirmed": False, "ranks": []})

        new_dirty = make_mock_engine(url="http://new-dirty:1")
        new_dirty.tent_seed_sync_control.remote.side_effect = target_ctrl_retire_fail
        ok_dirty = await manager._sync_weights_from_seed_engine([new_dirty], timeout=60)
        assert ok_dirty is False
        assert ops_called == ["prepare_target", "retire_target"]
        new_dirty.init_weights_send_group_for_remote_instance.remote.assert_not_called()

    @pytest.mark.asyncio
    async def test_partial_dcs_or_router_registration_cleans_up_before_lock_release(self, patch_async_helpers):
        """Item 2c: If one of two target engines fails register_dcs or
        register_to_router, already-registered targets must be unregistered
        inside _weight_sync_lock before releasing the lock."""
        from types import SimpleNamespace

        from relax.distributed.ray.rollout import ScaleOutRequest, ScaleOutStatus

        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g_init = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g_init])
        manager = create_test_manager(servers={"default": srv})

        events: list[str] = []
        manager._weight_sync_lock.release.remote.side_effect = lambda: (
            events.append("lock_released"),
            AwaitableValue(None),
        )[1]

        # Subcase A: e0 succeeds register_dcs, e1 fails register_dcs
        e0 = make_mock_engine(url="http://e0:1")
        e0._actor_id.hex.return_value = "actor-e0"
        e1 = make_mock_engine(url="http://e1:1")
        e1._actor_id.hex.return_value = "actor-e1"
        e0.register_dcs.remote.side_effect = lambda: (events.append("e0_reg_dcs"), AwaitableValue(None))[1]
        e1.register_dcs.remote.side_effect = lambda: AwaitableValue(RuntimeError("e1 dcs failed"))
        e0.unregister_dcs.remote.side_effect = lambda: (events.append("e0_unreg_dcs"), AwaitableValue(True))[1]
        e1.unregister_dcs.remote.side_effect = lambda: (events.append("e1_unreg_dcs"), AwaitableValue(True))[1]

        req_a = ScaleOutRequest(
            request_id="req-partial-dcs",
            status=ScaleOutStatus.CREATING,
            model_name="default",
            timeout_secs=60,
        )
        res_a = await manager._finalize_engine_group_registration(req_a, srv, engines=[e0, e1])
        assert res_a.success is False
        assert events.index("e0_unreg_dcs") < events.index("lock_released")
        # Both live engines (including e1 whose registration may have timed out client-side) are rolled back
        assert events.index("e1_unreg_dcs") < events.index("lock_released")

        # Subcase B: both succeed register_dcs, r0 succeeds register_to_router, r1 returns False
        events.clear()
        r0 = make_mock_engine(url="http://r0:1")
        r0._actor_id.hex.return_value = "actor-r0"
        r1 = make_mock_engine(url="http://r1:1")
        r1._actor_id.hex.return_value = "actor-r1"
        r0.register_to_router.remote.return_value = AwaitableValue(True)
        r1.register_to_router.remote.return_value = AwaitableValue(False)
        r0.unregister_from_router = SimpleNamespace(
            remote=lambda wait_for_removal=False: (
                events.append(f"r0_unreg_router:{wait_for_removal}"),
                AwaitableValue(True),
            )[1]
        )
        r1.unregister_from_router = SimpleNamespace(
            remote=lambda wait_for_removal=False: (
                events.append(f"r1_unreg_router:{wait_for_removal}"),
                AwaitableValue(True),
            )[1]
        )
        r0.unregister_dcs.remote.side_effect = lambda: (events.append("r0_unreg_dcs"), AwaitableValue(True))[1]
        r1.unregister_dcs.remote.side_effect = lambda: (events.append("r1_unreg_dcs"), AwaitableValue(True))[1]

        req_b = ScaleOutRequest(
            request_id="req-partial-router",
            status=ScaleOutStatus.CREATING,
            model_name="default",
            timeout_secs=60,
        )
        res_b = await manager._finalize_engine_group_registration(req_b, srv, engines=[r0, r1])
        assert res_b.success is False
        assert events.index("r0_unreg_router:True") < events.index("lock_released")
        assert events.index("r1_unreg_router:True") < events.index("lock_released")
        assert events.index("r0_unreg_dcs") < events.index("lock_released")
        assert events.index("r1_unreg_dcs") < events.index("lock_released")

    @pytest.mark.asyncio
    async def test_scale_out_releases_weight_sync_lock_while_actor_publication_in_flight(self, patch_async_helpers):
        """Round-5 Issue 1: When Actor calls set_weight_updating(True) before
        acquiring _weight_sync_lock and scale-out wins _weight_sync_lock first,
        scale-out must release _weight_sync_lock before awaiting
        _wait_for_active_weight_publication, then re-acquire _weight_sync_lock
        and re-confirm the newly published seed."""
        seed_old = make_mock_engine(url="http://seed-old:30000", weight_version="v8")
        seed_old._actor_id.hex.return_value = "actor-old"
        seed_new = make_mock_engine(url="http://seed-new:30000", weight_version="v8")
        seed_new._actor_id.hex.return_value = "actor-new"
        target = make_mock_engine(url="http://target:30000", weight_version="default")

        group = make_engine_group(engines=[seed_old, seed_new])
        srv = make_rollout_server(engine_groups=[group])
        manager = create_test_manager(servers={"default": srv})
        manager.register_recovered_engines(["actor-old"], weight_version="v8")

        events: list[str] = []
        acquire_count = 0

        def on_acquire():
            nonlocal acquire_count
            acquire_count += 1
            events.append(f"lock_acquire:{acquire_count}")
            if acquire_count == 1:
                # Actor called set_weight_updating(True) right before scale-out acquired _weight_sync_lock
                manager._training_weight_updating = True
            return AwaitableValue(True)

        def on_release():
            events.append(f"lock_release:{acquire_count}")
            return AwaitableValue(None)

        async def fake_wait_publication(wait_timeout):
            if acquire_count == 0:
                return True
            events.append("wait_actor_publication")
            # Lock MUST have been released before scale-out waits for Actor publication!
            assert events[-2] == "lock_release:1"
            # Actor finishes publishing v9 to seed_new while holding the released lock
            seed_new.get_weight_version.remote.return_value = AwaitableValue("v9")
            manager.register_recovered_engines(["actor-new"], weight_version="v9")
            manager._training_weight_updating = False
            return True

        manager._weight_sync_lock.acquire.remote.side_effect = on_acquire
        manager._weight_sync_lock.release.remote.side_effect = on_release
        manager._wait_for_active_weight_publication = fake_wait_publication

        ok = await manager._sync_weights_from_seed_engine([target], timeout=60)
        assert ok is True
        assert events == [
            "lock_acquire:1",
            "lock_release:1",
            "wait_actor_publication",
            "lock_acquire:2",
            "lock_release:2",
        ]
        # Stale seed_old (v8) was superseded; sync used newly published seed_new (v9)
        seed_old.init_weights_send_group_for_remote_instance.remote.assert_not_called()
        seed_new.init_weights_send_group_for_remote_instance.remote.assert_called_once()
        target.update_weight_version.remote.assert_called_once_with("v9")

    @pytest.mark.asyncio
    async def test_partial_admission_rollback_checks_boolean_dcs_and_router_confirmation(self, patch_async_helpers):
        """Round-5 Issue 3: _confirm_partial_admission_rollback must treat
        unregister_dcs returning False/None or unregister_from_router(wait_for_removal=True)
        returning False as unconfirmed unless engine_group.unregister_elastic_dcs
        confirms removal by actor_id."""
        seed = make_mock_engine(url="http://seed:1", weight_version="v1")
        g_init = make_engine_group(engines=[seed])
        srv = make_rollout_server(engine_groups=[g_init])
        manager = create_test_manager(servers={"default": srv})

        e0 = make_mock_engine(url="http://e0:1")
        e0._actor_id.hex.return_value = "actor-e0"
        # e0.unregister_dcs returns False (e.g. client._registered was still False when RPC timed out)
        e0.unregister_dcs.remote.return_value = AwaitableValue(False)
        e0.unregister_from_router = SimpleNamespace(remote=lambda wait_for_removal=False: AwaitableValue(False))

        # Without engine_group/coordinator fallback and with router returning False -> rollback returns False
        confirmed_fail = await manager._confirm_partial_admission_rollback(
            dcs_engines=[e0],
            router_engines=[e0],
        )
        assert confirmed_fail is False

        # When router confirms removal with wait_for_removal=True and engine_group.unregister_elastic_dcs succeeds by actor_id
        wait_flags: list[bool] = []
        e0.unregister_from_router = SimpleNamespace(
            remote=lambda wait_for_removal=False: (
                wait_flags.append(wait_for_removal),
                AwaitableValue(bool(wait_for_removal)),
            )[1]
        )
        elastic_group = make_engine_group(engines=[e0], is_scaled_out=True)
        elastic_group.engine_init_records = {
            0: SimpleNamespace(router_cleanup=SimpleNamespace(actor_id="actor-e0")),
        }
        elastic_dcs_calls: list[int] = []
        elastic_group.unregister_elastic_dcs = lambda slot, record: (
            elastic_dcs_calls.append(slot),
            True,
        )[1]
        confirmed_ok = await manager._confirm_partial_admission_rollback(
            dcs_engines=[e0],
            router_engines=[e0],
            engine_group=elastic_group,
            rank_offset=4,
        )
        assert confirmed_ok is True
        assert wait_flags == [True]
        assert elastic_dcs_calls == [0]

    def test_unconfirmed_recipient_report_at_v9_rejects_stale_v8_seed(self, patch_ray_get):
        """Item 3c: If Actor published v9 to B while reporting RPC to Manager
        failed (leaving Manager's recipient record at v8), Manager must not
        select A at v8 and must defer admission until v9 is confirmed."""
        engine_a = make_mock_engine(url="http://a:1", weight_version="v8")
        engine_a._actor_id.hex.return_value = "actor-a"
        engine_b = make_mock_engine(url="http://b:1", weight_version="v8")
        engine_b._actor_id.hex.return_value = "actor-b"
        grp = make_engine_group(engines=[engine_a, engine_b])
        srv = make_rollout_server(engine_groups=[grp])
        manager = create_test_manager(servers={"default": srv})

        # At v8, Actor reported [actor-a, actor-b] with weight_version="v8"
        manager.register_recovered_engines(["actor-a", "actor-b"], weight_version="v8")
        assert manager._last_synced_weight_version == "v8"
        assert manager._get_healthy_seed_engines() == [engine_a, engine_b]

        # At v9, Actor updates engine_b to v9 (engine_a stays at v8), and the RPC to Manager fails
        engine_b.get_weight_version.remote.return_value = AwaitableValue("v9")
        assert manager._get_healthy_seed_engines() == []

        # Also if only [actor-a] was in v8's recipient set when engine_b advances to v9, A (v8) must not be chosen
        manager._last_synced_actor_ids = {"actor-a"}
        assert manager._get_healthy_seed_engines() == []

        # Once v9's recipient report [actor-b] arrives, engine_b at v9 is selected
        manager.register_recovered_engines(["actor-b"], weight_version="v9")
        assert manager._get_healthy_seed_engines() == [engine_b]

        # If the very first publication receipt is lost (set_weight_updating(True) -> False without receipt),
        # self-reported version alone must not admit a seed
        manager_no_receipt = create_test_manager(servers={"default": srv})
        manager_no_receipt.set_weight_updating(True)
        manager_no_receipt.set_weight_updating(False)
        assert manager_no_receipt._get_healthy_seed_engines() == []

    @pytest.mark.asyncio
    async def test_post_finalize_version_read_timeout_does_not_retry_second_seed_on_retired_target(
        self, patch_async_helpers
    ):
        """Round-4 Item 3: When precheck is disabled and two seeds exist, if
        the first seed finishes TENT clone and finalize_target (deregistering
        target MRs) and the subsequent read-only get_weight_version times out,
        RolloutManager must only retry the version read and abort if still
        unconfirmed—never pushing from the second seed to retired target
        MRs."""
        seed1 = make_mock_engine(url="http://seed1:30000", weight_version="v5")
        seed2 = make_mock_engine(url="http://seed2:30000", weight_version="v5")
        target = make_mock_engine(url="http://target:30000", weight_version="default")

        rank_meta = {
            "tp_rank": 0,
            "ok": True,
            "session_id": "target:15000",
            "layout_digest": "digest_same",
            "segments": [(1000, 4096)],
            "ptrs": [1000],
            "lengths": [1024],
        }

        def ctrl_ok(cmds, **kw):
            return AwaitableValue(
                {
                    "success": True,
                    "all_terminated_confirmed": True,
                    "ranks": [dict(rank_meta, tp_rank=r) for r in range(len(cmds))],
                }
            )

        seed1.tent_seed_sync_control.remote.side_effect = ctrl_ok
        seed2.tent_seed_sync_control.remote.side_effect = ctrl_ok
        target.tent_seed_sync_control.remote.side_effect = ctrl_ok
        target.get_weight_version.remote.side_effect = [
            asyncio.TimeoutError("version read 1 timed out"),
            asyncio.TimeoutError("version read 2 timed out"),
        ]

        group = make_engine_group(engines=[seed1, seed2])
        manager = create_test_manager(servers={"default": make_rollout_server(engine_groups=[group])})
        ok = await manager._sync_weights_from_seed_engine([target], timeout=60, run_precheck=False)

        assert ok is False
        assert target.get_weight_version.remote.call_count == 2
        seed2.tent_seed_sync_control.remote.assert_not_called()
        seed2.init_weights_send_group_for_remote_instance.remote.assert_not_called()
