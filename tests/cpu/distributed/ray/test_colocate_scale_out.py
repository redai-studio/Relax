# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from conftest import (
    AwaitableValue,
    create_test_manager,
    make_engine_group,
    make_mock_args,
    make_mock_engine,
    make_rollout_server,
)
from ray.exceptions import ActorDiedError, RaySystemError

from relax.distributed.ray import colocate_scale_out, placement_group, rollout
from relax.distributed.ray.rollout_scale_types import ScaleInRequest, ScaleInStatus, ScaleOutRequest, ScaleOutStatus


@pytest.fixture
def pool(monkeypatch, patch_ray_get):
    monkeypatch.setattr(rollout.sglang_router, "__version__", "0.3.0")
    monkeypatch.setattr(rollout.ray, "wait", lambda refs, **kwargs: (refs, []))
    args = make_mock_args(colocate=True, fully_async=False, scale_in_drain_timeout=0, scale_weight_sync_precheck=False)
    baseline = make_engine_group(args=args)
    server = make_rollout_server(engine_groups=[baseline])
    manager = create_test_manager(args=args, servers={"default": server})
    manager._recovery_router_processes = [Mock()]
    manager.rollout_engine_lock = object()
    manager._health_monitors = []
    manager._eval_judge = None
    return manager, server, baseline


@pytest.fixture
def remove_pg(monkeypatch):
    remove = Mock()
    monkeypatch.setattr(rollout.ray.util, "remove_placement_group", remove)
    return remove


def expire_scale_out(monkeypatch, timeout=ScaleOutRequest.timeout_secs):
    clock = SimpleNamespace(monotonic=lambda: time.monotonic() + timeout, time=time.time, sleep=time.sleep)
    monkeypatch.setattr(colocate_scale_out, "time", clock)


async def start_candidate(manager, request=None, rank=4, pg=None):
    if request is None:
        request = ScaleOutRequest("scale", ScaleOutStatus.CREATING, num_replicas=1)
    engine = make_mock_engine(weight_version="4")
    engine._actor_id.hex.return_value = f"candidate-{rank}"
    group = make_engine_group(args=manager.args, engines=[engine], is_scaled_out=True, rank_offset=rank)
    group.pg = (pg or SimpleNamespace(id=f"pg-{rank}"), [0, 1], [rank, rank + 1])
    task = asyncio.create_task(manager._colocate.wait_for_full(request, group, manager._rollback_engines))
    await asyncio.sleep(0)
    return group, engine, task


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm_removal", [True, False])
async def test_dispose_waits_for_initializing_replica_pg_cleanup(pool, remove_pg, monkeypatch, confirm_removal):
    manager, _, _ = pool
    loop = asyncio.get_running_loop()
    initializing, finish_init, closing, queried = (asyncio.Event() for _ in range(4))
    removed = asyncio.Event()
    ready = loop.create_future()
    ready.set_result(None)
    pg = SimpleNamespace(id="initializing-pg", ready=lambda: ready)
    request_id = manager.create_scale_out_request(num_replicas=2)["request_id"]

    async def bring_up(**kwargs):
        initializing.set()
        await finish_init.wait()
        return rollout.ScaleResult(False)

    def pg_table(group):
        assert group is pg
        queried.set()
        return {"state": "REMOVED" if removed.is_set() else "CREATED"}

    dispose = manager._colocate.dispose

    def dispose_with_test_budget(_deadline, *args):
        dispose(time.monotonic() + 0.8, *args)

    monkeypatch.setattr(rollout.ray.util, "placement_group", Mock(return_value=pg))
    monkeypatch.setattr(rollout.ray.util, "placement_group_table", pg_table)
    monkeypatch.setattr(rollout, "stop_launched_routers", Mock())
    monkeypatch.setattr(manager, "_bring_up_single_replica", bring_up)

    def shutdown_engines(**kwargs):
        loop.call_soon_threadsafe(closing.set)
        return set()

    monkeypatch.setattr(manager, "_shutdown_all_engines", shutdown_engines)
    monkeypatch.setattr(manager._colocate, "dispose", dispose_with_test_budget)

    scale_out = asyncio.create_task(manager.execute_scale_out(request_id))
    await asyncio.wait_for(initializing.wait(), timeout=2)
    shutdown = asyncio.create_task(asyncio.to_thread(manager.dispose))
    try:
        await asyncio.wait_for(closing.wait(), timeout=2)
        remove_pg.assert_not_called()
        finish_init.set()
        await asyncio.wait_for(queried.wait(), timeout=2)
        assert not shutdown.done()
        if confirm_removal:
            removed.set()
            await asyncio.wait_for(shutdown, timeout=2)
        else:
            with pytest.raises(RuntimeError, match="Could not confirm cleanup of initializing colocate PGs"):
                await asyncio.wait_for(shutdown, timeout=2)
            removed.set()
        await asyncio.wait_for(scale_out, timeout=2)
        if not confirm_removal:
            await asyncio.to_thread(manager.dispose)
        remove_pg.assert_called_once_with(pg)
    finally:
        finish_init.set()
        removed.set()
        await asyncio.gather(scale_out, shutdown, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("second_arrives_during_full", [True, False], ids=["during-full", "after-release"])
async def test_colocate_publishes_only_snapshot_members(pool, second_arrives_during_full):
    manager, server, baseline = pool
    request = ScaleOutRequest("scale", ScaleOutStatus.CREATING, num_replicas=2)
    manager._scale_out_requests[request.request_id] = request
    source = object()
    group1, engine1, first = await start_candidate(manager, request, 4)
    assert request.status is ScaleOutStatus.WAITING_FOR_WEIGHT_SYNC
    assert manager.create_scale_out_request(num_replicas=3)["status"] == "CONFLICT"
    assert server.engine_groups == [baseline]
    engine1.register_to_router.remote.assert_not_called()

    snapshot, obsolete = manager.acquire_colocate_full(source)
    assert obsolete is None
    assert [entry[0] for entry in snapshot["receivers"]] == [baseline.engines[0], engine1]
    assert snapshot["shared_count"] == 1
    assert request.status is ScaleOutStatus.WEIGHT_SYNCING
    if second_arrives_during_full:
        group2, engine2, second = await start_candidate(manager, request, 5)
        assert request.status is ScaleOutStatus.WEIGHT_SYNCING

    assert await manager.publish_colocate_full(4, ["candidate-4"]) is None
    manager.release_colocate_full()
    if not second_arrives_during_full:
        group2, engine2, second = await start_candidate(manager, request, 5)
    assert request.status is ScaleOutStatus.WAITING_FOR_WEIGHT_SYNC
    assert (await first).success
    assert server.engine_groups == [baseline, group1]
    assert not second.done()
    engine1.register_to_router.remote.assert_called_once_with(confirm=True)
    engine1.register_dcs.remote.assert_not_called()
    engine2.register_to_router.remote.assert_not_called()

    assert manager.acquire_colocate_full(source) == (None, snapshot["group_name"])
    manager.acknowledge_colocate_group_removed(snapshot["group_name"])
    next_snapshot, obsolete = manager.acquire_colocate_full(source)
    assert obsolete is None
    assert next_snapshot["group_name"] != snapshot["group_name"]
    assert request.status is ScaleOutStatus.WEIGHT_SYNCING
    assert await manager.publish_colocate_full(4, ["candidate-4", "candidate-5"]) is None
    manager.release_colocate_full()
    assert (await second).success
    assert server.engine_groups == [baseline, group1, group2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["expired", "evicted", "router_rejected", "secondary_died", "primary_died", "registration_queued"]
)
async def test_claimed_candidate_cannot_rollback_before_old_group_is_removed(pool, remove_pg, failure, monkeypatch):
    from ray.core.generated.gcs_pb2 import ActorTableData

    manager, server, baseline = pool
    group, engine, waiting = await start_candidate(manager)
    if failure == "secondary_died":
        worker = make_mock_engine()
        group.all_engines.append(worker)
        group.num_gpus_per_engine = 2 * manager.args.num_gpus_per_node
        group.pg = (SimpleNamespace(id="tp-pg"), [0, 1], [0, 0])
    snapshot, _ = manager.acquire_colocate_full(object())
    if failure == "expired":
        expire_scale_out(monkeypatch)
    elif failure == "evicted":
        group.pg = (object(), [0, 1], [4, 5])
        manager._handle_evictions([("default", group, 0)])
    elif failure == "secondary_died":
        worker._get_local_state.return_value = ActorTableData.ActorState.DEAD
        worker.is_evicted.remote.side_effect = ActorDiedError()
    elif failure in ("primary_died", "registration_queued"):
        from relax.backends.sglang import sglang_engine

        url = "http://worker:15000"
        group.engine_init_records[0] = rollout._EngineInitRecord(
            {"url": url}, pending_router_registration=True, router_cleanup=rollout.RouterWorkerCleanup("candidate-4")
        )
        worker = {"id": "registered", "url": url, "metadata": {"relax_actor_id": "candidate-4"}}
        response = Mock()
        response.json.side_effect = (
            [{"workers": []}] if failure == "registration_queued" else [{"workers": [worker]}, {}, {"workers": []}]
        )
        monkeypatch.setattr(sglang_engine.requests, "get", Mock(return_value=response))
        delete = Mock(return_value=Mock(status_code=202))
        monkeypatch.setattr(sglang_engine.requests, "delete", delete)
        monkeypatch.setattr(group, "unregister_elastic_dcs", Mock())

        def registered(**kwargs):
            engine._get_local_state.return_value = ActorTableData.ActorState.DEAD
            engine.is_evicted.remote.side_effect = ActorDiedError()
            engine.unregister_from_router.remote.side_effect = ActorDiedError()
            if failure == "registration_queued":
                raise ActorDiedError
            return AwaitableValue(True)

        engine.register_to_router.remote.side_effect = registered
    else:
        engine.register_to_router.remote.return_value = AwaitableValue(False)

    if failure == "registration_queued":
        try:
            with pytest.raises(RuntimeError, match="Could not confirm removal"):
                await manager.publish_colocate_full(4, ["candidate-4"])
            assert not group.engine_init_records[0].router_removed
            assert server.engine_groups == [baseline] and not waiting.done()
            assert manager._colocate.remote_group[0] == snapshot["group_name"]
            delete.assert_not_called()
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
        return

    name = await manager.publish_colocate_full(4, ["candidate-4"])
    assert name == snapshot["group_name"]
    died = failure in ("primary_died", "secondary_died")
    assert manager.fence_failed_colocate_receivers(name) == ({"candidate-4"} if died else set())
    assert server.engine_groups == [baseline]
    assert not waiting.done()
    if failure == "router_rejected":
        engine.unregister_from_router.remote.assert_called_once()
    elif failure == "primary_died":
        assert delete.call_args.args[0].endswith("/workers/registered")
        group.unregister_elastic_dcs.assert_not_called()
    else:
        engine.register_to_router.remote.assert_not_called()
    with pytest.raises(RuntimeError, match="before disconnecting"):
        manager.release_colocate_full()
    manager.acknowledge_colocate_group_removed(name)
    manager.release_colocate_full()
    assert not (await waiting).success
    if died:
        if failure == "secondary_died":
            engine.shutdown.options.return_value.remote.return_value = AwaitableValue(None)
            worker.shutdown.options.return_value.remote.side_effect = ActorDiedError()
        else:
            engine.shutdown.options.return_value.remote.side_effect = ActorDiedError()
        monkeypatch.setattr(rollout.ray.util, "placement_group_table", lambda pg: {"state": "REMOVED"})
        await manager._rollback_engines(group)
        await manager._colocate.confirm_unused_pgs(server, [group.pg[0]], set())
        if failure == "secondary_died":
            engine.shutdown.options.return_value.remote.assert_called_once()
        remove_pg.assert_called_once_with(group.pg[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize(
    "probe, category", [(TimeoutError(), "HEALTH_CHECK_FAILED"), (AwaitableValue(True), "ENGINE_INIT_FAILED")]
)
async def test_colocate_eviction_probe_failure(pool, registered, probe, category):
    manager, server, _ = pool
    request = ScaleOutRequest("scale", ScaleOutStatus.CREATING, num_replicas=1)
    _, engine, waiting = await start_candidate(manager, request)
    manager.acquire_colocate_full(object())
    engine.is_evicted.remote.side_effect = [AwaitableValue(False), probe] if registered else [probe]

    name = await manager.publish_colocate_full(4, ["candidate-4"])
    manager.acknowledge_colocate_group_removed(name)
    manager.release_colocate_full()
    result = await waiting
    manager._update_scale_out_final_status(request, server, [], ["replica_4"], [result.reason])
    assert request.failure_categories == [category]
    assert engine.register_to_router.remote.call_count == int(registered)
    assert engine.unregister_from_router.remote.call_count == int(registered)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "actor_died", "died_after_probe"])
async def test_unclaimed_candidate_failure_does_not_block_baseline_full(pool, monkeypatch, failure):
    manager, server, baseline = pool
    group, engine, waiting = await start_candidate(manager)
    if failure == "timeout":
        expire_scale_out(monkeypatch)
    elif failure == "died_after_probe":
        from ray.core.generated.gcs_pb2 import ActorTableData

        def successful_probe(ref):
            engine._get_local_state.return_value = ActorTableData.ActorState.DEAD
            return None

        monkeypatch.setattr(rollout.ray, "get", successful_probe)
    else:
        group.pg = (object(), [0, 1], [4, 5])
        monkeypatch.setattr(rollout.ray, "get", Mock(side_effect=ActorDiedError()))
    snapshot, _ = manager.acquire_colocate_full(object())
    assert snapshot is not None
    assert snapshot["group_name"] is None
    assert [entry[0] for entry in snapshot["receivers"]] == baseline.engines
    assert not (await waiting).success
    assert not manager.training_weight_updating
    assert server.engine_groups == [baseline]
    engine.register_to_router.remote.assert_not_called()


@pytest.mark.asyncio
async def test_colocate_full_waits_for_eviction_probe_only_after_publication(pool, monkeypatch):
    manager, server, baseline = pool
    source = object()
    request = ScaleOutRequest("scale", ScaleOutStatus.CREATING, num_replicas=1)
    _, engine, waiter = await start_candidate(manager, request, 4)
    with monkeypatch.context() as patch:
        patch.setattr(rollout.ray, "wait", lambda refs, **kwargs: ([], refs))
        snapshot, _ = manager.acquire_colocate_full(source)
        assert snapshot is not None
        assert [entry[0] for entry in snapshot["receivers"]] == baseline.engines
        assert request.status is ScaleOutStatus.WAITING_FOR_WEIGHT_SYNC

    snapshot, _ = manager.acquire_colocate_full(source)
    assert [entry[0] for entry in snapshot["receivers"]] == [baseline.engines[0], engine]
    assert await manager.publish_colocate_full(4, ["candidate-4"]) is None
    manager.release_colocate_full()
    assert (await waiter).success

    # A published replica still takes traffic. A transient miss may delay FULL, but never skip that replica.
    now = 0.0
    monkeypatch.setattr(colocate_scale_out, "time", SimpleNamespace(monotonic=lambda: now))
    with monkeypatch.context() as patch:
        patch.setattr(rollout.ray, "wait", lambda refs, **kwargs: ([], refs))
        assert manager.acquire_colocate_full(source) == (None, None)
    now += manager.args.rollout_health_check_timeout
    resumed, _ = manager.acquire_colocate_full(source)
    assert resumed["group_name"] == snapshot["group_name"]
    manager.release_colocate_full()

    # Alternating misses still prevent a complete round of probes.
    second = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=6)
    second.pg = (SimpleNamespace(id="pg-6"), [0, 1], [6, 7])
    server.engine_groups.append(second)
    monkeypatch.setattr(rollout.ray, "wait", lambda refs, **kwargs: (refs[:1], refs[1:]))
    assert manager.acquire_colocate_full(source) == (None, None)
    now += manager.args.rollout_health_check_timeout
    monkeypatch.setattr(rollout.ray, "wait", lambda refs, **kwargs: (refs[1:], refs[:1]))
    with pytest.raises(TimeoutError, match="replica 4"):
        manager.acquire_colocate_full(source)
    assert not manager.training_weight_updating


@pytest.mark.asyncio
async def test_failed_nccl_precheck_keeps_the_current_full_group(pool):
    manager, server, baseline = pool
    source = object()
    manager.args.scale_weight_sync_precheck = True
    first = ScaleOutRequest("first", ScaleOutStatus.CREATING, num_replicas=1)
    active, active_engine, active_waiter = await start_candidate(manager, first, 4)
    assert manager.acquire_colocate_full(source)[0]["precheck"][0] == 4
    current, _ = manager.acquire_colocate_full(source, (4, True, True, ()))
    assert first.status is ScaleOutStatus.WEIGHT_SYNCING
    assert await manager.publish_colocate_full(4, ["candidate-4"]) is None
    manager.release_colocate_full()
    assert (await active_waiter).success

    second = ScaleOutRequest("second", ScaleOutStatus.CREATING, num_replicas=1)
    _, rejected_engine, rejected_waiter = await start_candidate(manager, second, 5)
    snapshot, obsolete = manager.acquire_colocate_full(source)
    assert obsolete is None
    assert snapshot["precheck"][:3] == (5, [rejected_engine], 2)
    assert second.status is ScaleOutStatus.WAITING_FOR_WEIGHT_SYNC
    assert not manager.training_weight_updating

    snapshot, obsolete = manager.acquire_colocate_full(source, (5, False, True, ()))
    assert obsolete is None
    assert snapshot["group_name"] == current["group_name"]
    assert [engine for engine, _, _ in snapshot["receivers"]] == [baseline.engines[0], active_engine]
    assert await manager.publish_colocate_full(4, ["candidate-4"]) is None
    manager.release_colocate_full()
    result = await rejected_waiter
    assert not result.success and result.reason.category.name == "NCCL_PRECHECK_FAIL"
    rejected_engine.register_to_router.remote.assert_not_called()
    assert server.engine_groups == [baseline, active]


@pytest.mark.parametrize("acknowledged", [True, False])
@pytest.mark.asyncio
async def test_late_receiver_probe_ack_does_not_interrupt_baseline_full(pool, remove_pg, acknowledged):
    manager, _, baseline = pool
    manager.args.scale_weight_sync_precheck = True
    candidate, engine, waiter = await start_candidate(manager)
    source = object()
    assert manager.acquire_colocate_full(source)[0]["precheck"][0] == 4
    probe = asyncio.get_running_loop().create_future()
    snapshot, obsolete = manager.acquire_colocate_full(source, (4, False, True, (probe,)))
    assert obsolete is None and snapshot["group_name"] is None
    assert [engine for engine, _, _ in snapshot["receivers"]] == baseline.engines
    assert not waiter.done()
    engine.register_to_router.remote.assert_not_called()

    engine.eviction_age.options.return_value.remote.reset_mock()
    snapshot, _ = manager.acquire_colocate_full(source)
    assert snapshot["group_name"] is None
    engine.eviction_age.options.return_value.remote.assert_not_called()

    if acknowledged:
        probe.set_result({"success": True, "stopped": True})
        result = await asyncio.wait_for(waiter, timeout=2)
        assert not result.success and result.reason.category.name == "NCCL_PRECHECK_FAIL"
    else:
        try:
            with pytest.raises(RuntimeError, match="PGs were retained"):
                manager.dispose()
            remove_pg.assert_not_called()
            baseline.engines[0].shutdown.remote.assert_called_once()
        finally:
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter


@pytest.mark.parametrize("router_ack", [True, False])
@pytest.mark.asyncio
async def test_dispose_bounds_rejected_colocate_registration_rollback(pool, router_ack, monkeypatch):
    manager, _, _ = pool
    manager.args.scale_in_drain_timeout = 30
    _, engine, waiter = await start_candidate(manager)
    snapshot, _ = manager.acquire_colocate_full(object())
    engine.register_to_router.remote.return_value = AwaitableValue(False)
    blocked = asyncio.Event()
    shutdown_started = asyncio.Event()
    real_sleep = asyncio.sleep

    async def unregister(**_kwargs):
        if not router_ack:
            blocked.set()
            await asyncio.get_running_loop().create_future()
        return True

    async def sleep(delay):
        if router_ack and asyncio.current_task() is publication:
            blocked.set()
            await shutdown_started.wait()
        else:
            await real_sleep(delay)

    engine.unregister_from_router.remote.side_effect = unregister
    monkeypatch.setattr(asyncio, "sleep", sleep)
    publication = asyncio.create_task(manager.publish_colocate_full(4, ["candidate-4"]))
    try:
        await asyncio.wait_for(blocked.wait(), timeout=2)
        assert not publication.done()
        assert engine.unregister_from_router.remote.call_args.kwargs["wait_for_removal"]
        manager._colocate.dispose_deadline = time.monotonic() + (30 if router_ack else 7)
        shutdown_started.set()
        if router_ack:
            assert await asyncio.wait_for(publication, timeout=2) == snapshot["group_name"]
            manager.acknowledge_colocate_group_removed(snapshot["group_name"])
            manager.release_colocate_full()
        else:
            with pytest.raises(TimeoutError, match="Router removal unconfirmed"):
                await asyncio.wait_for(publication, timeout=2)
            with pytest.raises(RuntimeError, match="Cannot release a failed"):
                manager.release_colocate_full()
    finally:
        publication.cancel()
        await asyncio.gather(publication, return_exceptions=True)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter


@pytest.mark.parametrize("registration_confirmed", [True, False])
@pytest.mark.asyncio
async def test_dispose_bounds_inflight_colocate_registration(pool, remove_pg, registration_confirmed):
    manager, server, baseline = pool
    group, engine, waiter = await start_candidate(manager)
    source = Mock()
    snapshot, _ = manager.acquire_colocate_full(source)
    started = asyncio.Event()
    registration = asyncio.get_running_loop().create_future()

    def register(**_kwargs):
        started.set()
        # Canceling the local wait does not stop a synchronous Ray actor call.
        return asyncio.shield(registration)

    engine.register_to_router.remote.side_effect = register
    publication = asyncio.create_task(manager.publish_colocate_full(4, ["candidate-4"]))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        manager._colocate.dispose_deadline = time.monotonic() + (30 if registration_confirmed else 7)
        if registration_confirmed:
            registration.set_result(True)
            assert await asyncio.wait_for(publication, timeout=2) == snapshot["group_name"]
            assert engine.unregister_from_router.remote.call_args.kwargs["wait_for_removal"]
            assert engine.is_evicted.remote.call_count == 1
        else:
            with pytest.raises(TimeoutError, match="Router registration unconfirmed"):
                await asyncio.wait_for(publication, timeout=2)
            engine.unregister_from_router.remote.assert_not_called()
            remove_pg.assert_not_called()

            def stop_with_late_ack(**_kwargs):
                registration.set_result(True)

            engine.shutdown.options.return_value.remote.side_effect = stop_with_late_ack
            manager.dispose()
            assert registration.result() is True
            engine.shutdown.options.assert_called_once_with(concurrency_group="colocate_shutdown")
            source.abort_colocate_weight_group.options.return_value.remote.assert_called_once_with(
                snapshot["group_name"]
            )
            remove_pg.assert_called_once_with(group.pg[0])
        assert server.engine_groups == [baseline]
    finally:
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter


@pytest.mark.parametrize("outcome", ["rpc_error", "late_ack", "dispose"])
@pytest.mark.asyncio
async def test_unconfirmed_probe_finishes_request_without_releasing_pg(pool, remove_pg, monkeypatch, outcome):
    manager, _, _ = pool
    manager.args.scale_weight_sync_precheck = True
    request_id = manager.create_scale_out_request(num_replicas=2)["request_id"]
    ready = asyncio.get_running_loop().create_future()
    ready.set_result(None)
    pg = SimpleNamespace(id="probe-pg", ready=lambda: ready)
    monkeypatch.setattr(rollout.ray.util, "placement_group", Mock(return_value=pg))
    rollback = AsyncMock()
    monkeypatch.setattr(manager, "_rollback_engines", rollback)
    probe = asyncio.get_running_loop().create_future()
    registered = asyncio.Event()

    async def bring_up(**kwargs):
        group = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=4)
        group.pg = (pg, [0, 1], [4, 5])
        group.all_engines = [make_mock_engine(weight_version="4")]
        registered.set()
        result = await manager._colocate.wait_for_full(kwargs["request"], group, manager._rollback_engines)
        return rollout.ScaleResult(result.success, result.reason)

    monkeypatch.setattr(manager, "_bring_up_single_replica", bring_up)
    request_task = asyncio.create_task(manager.execute_scale_out(request_id))
    await asyncio.wait_for(registered.wait(), timeout=3)
    candidate = manager._colocate.candidates[4]
    source = object()
    assert manager.acquire_colocate_full(source)[0]["precheck"][0] == 4
    manager.acquire_colocate_full(source, (4, False, True, (probe,)))
    if outcome != "rpc_error":
        expire_scale_out(monkeypatch, manager.args.scale_out_timeout)
    else:
        probe.set_exception(OSError("probe RPC failed"))

    await asyncio.wait_for(request_task, timeout=3)
    assert manager.get_scale_out_status(request_id)["status"] == "FAILED"
    assert manager._find_active_scale_request() is None
    remove_pg.assert_not_called()
    rollback.assert_not_awaited()

    if outcome != "rpc_error":
        stopping, resume = asyncio.Event(), asyncio.Event()

        async def delayed_rollback(_group):
            stopping.set()
            await resume.wait()

        if outcome == "dispose":
            rollback.side_effect = delayed_rollback
        probe.set_result({"success": False, "stopped": True})
        if outcome == "dispose":
            await asyncio.wait_for(stopping.wait(), timeout=3)
            manager.dispose()
            resume.set()
        await asyncio.wait_for(candidate.probe_cleanup, timeout=3)
        remove_pg.assert_called_once_with(pg)
        rollback.assert_awaited_once_with(candidate.group)
        assert 4 not in manager._colocate.candidates
    else:
        assert manager._colocate.candidates[4] is candidate


def test_pure_baseline_full_does_not_fence_shutdown(pool):
    manager, _, baseline = pool

    snapshot, obsolete = manager.acquire_colocate_full(object())
    assert obsolete is None
    assert snapshot["group_name"] is None
    assert not manager.training_weight_updating

    # Simulate the actor unwinding after a failed IPC update, with no publication.
    manager.dispose()
    baseline.engines[0].shutdown.remote.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [True, False])
async def test_dispose_shuts_down_published_and_pending_replicas(pool, remove_pg, confirmed):
    from ray.core.generated.gcs_pb2 import ActorTableData

    manager, server, baseline = pool
    request = ScaleOutRequest("scale", ScaleOutStatus.CREATING, num_replicas=1)
    published = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=2)
    pending, pending_engine, waiting = await start_candidate(manager, request, 4)
    published.pg = (SimpleNamespace(id="published"), [0, 1], [2, 3])
    server.engine_groups.append(published)

    if not confirmed:
        manager._colocate.active_requests.add(request.request_id)
        pending_engine.shutdown.options.return_value.remote.side_effect = RuntimeError("not stopped")
        with pytest.raises(RuntimeError, match="Could not confirm"):
            manager.dispose()
        assert not (await waiting).success
        await manager._colocate.confirm_unused_pgs(server, [pending.pg[0]], set())
        remove_pg.assert_called_once_with(published.pg[0])
        return

    worker = make_mock_engine()
    worker._get_local_state.return_value = ActorTableData.ActorState.DEAD
    worker.shutdown.options.return_value.remote.side_effect = ActorDiedError()
    published.all_engines.append(worker)
    published.num_gpus_per_engine = 2 * manager.args.num_gpus_per_node
    manager.dispose()
    baseline.engines[0].shutdown.remote.assert_called_once_with()
    for engine in (published.engines[0], pending_engine):
        engine.shutdown.options.return_value.remote.assert_called_once_with(wait_for_exit=5.0, unregister=False)
    remove_pg.assert_has_calls([call(published.pg[0]), call(pending.pg[0])], any_order=True)
    assert remove_pg.call_count == 2
    assert not (await waiting).success


@pytest.mark.parametrize("unconfirmed", [None, "receiver", "sender", "stalled"])
@pytest.mark.asyncio
async def test_failed_full_blocks_publication_and_disposes_only_after_exit(pool, remove_pg, monkeypatch, unconfirmed):
    manager, _, baseline = pool
    pending, candidate, waiter = await start_candidate(manager)
    waiting_pg = SimpleNamespace(id="unready-pg")
    monkeypatch.setattr(rollout.ray.util, "placement_group", Mock(return_value=waiting_pg))
    manager._colocate.create_pending_pg([{"GPU": 1}])
    source = Mock()
    snapshot, _ = manager.acquire_colocate_full(source)
    if unconfirmed != "stalled":
        manager.fail_colocate_full(snapshot["group_name"])
        with pytest.raises(RuntimeError, match="ownership is unavailable"):
            manager.acquire_colocate_full(source)
        with pytest.raises(RuntimeError, match="No colocate FULL"):
            await manager.publish_colocate_full(4, ["candidate-4"])

    candidate_ref, sender_ref = object(), object()
    candidate.shutdown.options.return_value.remote.return_value = candidate_ref
    source.abort_colocate_weight_group.options.return_value.remote.return_value = sender_ref
    monkeypatch.setattr(rollout.ray, "kill", Mock())

    def get(ref, **kwargs):
        if ref is candidate_ref and unconfirmed == "receiver":
            raise RuntimeError("candidate not stopped")
        if ref is sender_ref and unconfirmed == "sender":
            raise RuntimeError("sender abort not confirmed")

    monkeypatch.setattr(rollout.ray, "get", get)
    try:
        if unconfirmed == "stalled":
            manager._colocate.dispose(time.monotonic() + 4, manager.servers, manager._shutdown_all_engines)
        elif unconfirmed is None:
            manager.dispose()
        else:
            with pytest.raises(RuntimeError, match="Could not confirm"):
                manager.dispose()
        source.abort_colocate_weight_group.options.return_value.remote.assert_called_once_with(snapshot["group_name"])
        if unconfirmed != "receiver":
            assert remove_pg.call_args_list == [call(waiting_pg), call(pending.pg[0])]
            assert (await waiter).reason.category.name == "WEIGHT_SYNC_FAILED"
        else:
            remove_pg.assert_called_once_with(waiting_pg)
        baseline.engines[0].shutdown.remote.assert_called_once()
        candidate.shutdown.options.assert_called_once_with(concurrency_group="colocate_shutdown")
        candidate.register_to_router.remote.assert_not_called()
    finally:
        if not waiter.done():
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter


@pytest.mark.asyncio
async def test_dispose_stops_colocate_receivers_when_group_retirement_fails(pool, remove_pg, monkeypatch):
    manager, _, baseline = pool
    group, candidate, waiter = await start_candidate(manager)
    source = Mock()
    snapshot, _ = manager.acquire_colocate_full(source)
    await manager.publish_colocate_full(4, ["candidate-4"])
    manager.release_colocate_full()
    assert (await waiter).success
    manager.fail_colocate_full("stale")
    retire = source.disconnect_colocate_weight_group.options.return_value.remote.return_value

    def get(ref, **kwargs):
        if ref is retire:
            raise RuntimeError("receiver ACK failed")

    monkeypatch.setattr(rollout.ray, "get", get)
    manager.dispose()

    source.abort_colocate_weight_group.options.return_value.remote.assert_called_once_with(snapshot["group_name"])
    baseline.engines[0].shutdown.remote.assert_called_once()
    candidate.shutdown.options.assert_called_once_with(concurrency_group="colocate_shutdown")
    remove_pg.assert_called_once_with(group.pg[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled", [True, False])
async def test_dispose_reports_unconfirmed_sender_probe(pool, remove_pg, stalled):
    manager, _, baseline = pool
    manager.args.scale_weight_sync_precheck = True
    candidate, _, waiter = await start_candidate(manager)
    assert manager.acquire_colocate_full(object())[0]["precheck"][0] == 4
    if stalled:
        with pytest.raises(RuntimeError, match="sender probe"):
            manager._colocate.dispose(time.monotonic() + 4, manager.servers, manager._shutdown_all_engines)
        baseline.engines[0].shutdown.remote.assert_called_once()
        remove_pg.assert_not_called()
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        return
    with pytest.raises(RuntimeError, match="sender probe"):
        manager.acquire_colocate_full(object(), (4, False, False, ()))
    with pytest.raises(RuntimeError, match="sender probe"):
        manager.dispose()

    baseline.engines[0].shutdown.remote.assert_called_once()
    remove_pg.assert_called_once_with(candidate.pg[0])
    assert not (await waiter).success


@pytest.mark.asyncio
async def test_failed_full_still_releases_unready_pg_in_same_request(pool, remove_pg, monkeypatch):
    manager, _, _ = pool
    request_id = manager.create_scale_out_request(num_replicas=3)["request_id"]
    ready = asyncio.get_running_loop().create_future()
    ready.set_result(None)
    pending = asyncio.get_running_loop().create_future()
    claimed_pg = SimpleNamespace(id="claimed", ready=lambda: ready)
    waiting_pg = SimpleNamespace(id="waiting", ready=lambda: pending)
    monkeypatch.setattr(rollout.ray.util, "placement_group", Mock(side_effect=[claimed_pg, waiting_pg]))
    monkeypatch.setattr(rollout.ray.util, "placement_group_table", Mock(return_value={"state": "REMOVED"}))

    async def finish_failed_candidate(*, request, pg, **kwargs):
        assert pg is claimed_pg
        _, _, waiting = await start_candidate(manager, request, pg=pg)
        snapshot, _ = manager.acquire_colocate_full(Mock())
        manager.fail_colocate_full(snapshot["group_name"])
        manager.dispose()
        assert not (await waiting).success
        return rollout.ScaleResult(False)

    monkeypatch.setattr(manager, "_bring_up_single_replica", finish_failed_candidate)
    try:
        await asyncio.wait_for(manager.execute_scale_out(request_id), timeout=2)
        remove_pg.assert_has_calls([call(waiting_pg), call(claimed_pg)], any_order=True)
        assert remove_pg.call_count == 2
        assert manager.get_scale_out_status(request_id)["status"] == "FAILED"
    finally:
        pending.cancel()


@pytest.mark.parametrize(
    "engine_options,training_options,managed_router,message",
    [
        ({"pp_size": 2}, {}, True, "SGLang PP=DP=1"),
        ({"attn_dp_size": 2}, {}, True, "attention DP=1"),
        ({}, {"rollout_elastic_config": {"engine_config": {"attn_dp_size": 2}}}, True, "attention DP=1"),
        ({"ep_size": 8}, {"rollout_elastic_config": {"num_gpus_per_engine": 4}}, True, "EP"),
        ({"attn_cp_size": 8}, {"rollout_elastic_config": {"num_gpus_per_engine": 4}}, True, "CP"),
        ({"enable_prefill_cp": True}, {}, True, "CP"),
        ({"enable_prefill_cp": True, "cp_strategy": "interleave", "attn_cp_size": 3}, {}, True, "CP"),
        (
            {"ep_size": 4, "attn_cp_size": 2, "moe_dp_size": 2},
            {"rollout_elastic_config": {"num_gpus_per_engine": 4}},
            True,
            "EP",
        ),
        ({"base_gpu_id": 0}, {}, True, "PG-derived placement"),
        ({"host": "127.0.0.1"}, {}, True, "automatically assigned endpoints"),
        ({}, {"use_fault_tolerance": True}, True, "--use-fault-tolerance"),
        ({}, {"use_direct_gpu_weight_sync": True}, True, "--use-direct-gpu-weight-sync"),
        ({}, {"debug_rollout_only": True}, True, "requires a training Actor"),
        ({}, {"inference_recovery": True}, True, "Component recovery"),
        ({}, {"_genrm_rollout_state_name": "job"}, True, "--genrm-backend rollout"),
        ({}, {}, False, "Relax-managed Router"),
    ],
)
def test_incompatible_colocate_scale_out_is_rejected_before_creating_request(
    pool, engine_options, training_options, managed_router, message
):
    manager, _, baseline = pool
    baseline.sglang_overrides.update(engine_options)
    vars(manager.args).update(training_options)
    if not managed_router:
        manager._recovery_router_processes = []

    assert not manager.supports_colocate_scale_out()
    result = manager.create_scale_out_request(num_replicas=2)

    assert result["status"] == "CONFLICT"
    assert message in result["message"]
    assert manager.list_all_scale_out_requests() == []


def test_hot_tune_keeps_the_fixed_colocate_pool(pool):
    manager, _, _ = pool
    manager.rollout_updates = Mock()
    assert not manager.supports_colocate_scale_out()
    with pytest.raises(ValueError, match="fixed GPU pool"):
        manager.create_scale_out_request(num_replicas=2)


def test_colocate_scale_out_rejects_queued_only_router(pool, monkeypatch):
    manager, _, _ = pool
    monkeypatch.setattr(rollout.sglang_router, "__version__", "0.2.3")
    result = manager.create_scale_out_request(num_replicas=2)
    assert result["status"] == "CONFLICT"
    assert "0.3.0" in result["message"]
    assert manager.list_all_scale_out_requests() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_failures", [0, 2])
async def test_cancelled_colocate_scale_out_keeps_conflict_until_pg_removal_is_confirmed(
    pool, monkeypatch, delete_failures
):
    manager, _, _ = pool
    request_id = manager.create_scale_out_request(num_replicas=2)["request_id"]

    async def cancel_during_pg_wait():
        assert manager.cancel_scale_out(request_id)["status"] == "CANCELLED"

    pg = SimpleNamespace(id="colocate-pg", ready=cancel_during_pg_wait)

    def query_pg(group):
        assert group is pg
        assert manager.create_scale_out_request(num_replicas=2)["status"] == "CONFLICT"
        if query_pg_mock.call_count <= 2:
            raise RaySystemError("GCS query failed")
        return {"state": "REMOVED"}

    def remove_pg(group):
        assert group is pg
        if delete_pg.call_count <= delete_failures:
            raise RaySystemError("GCS delete failed")

    query_pg_mock = Mock(side_effect=query_pg)
    delete_pg = Mock(side_effect=remove_pg)
    bring_up = AsyncMock()
    monkeypatch.setattr(manager, "_bring_up_single_replica", bring_up)
    monkeypatch.setattr(rollout.ray.util, "placement_group", Mock(return_value=pg))
    monkeypatch.setattr(rollout.ray.util, "remove_placement_group", delete_pg)
    monkeypatch.setattr(rollout.ray.util, "placement_group_table", query_pg_mock)
    monkeypatch.setattr(rollout.asyncio, "sleep", AsyncMock())

    await manager.execute_scale_out(request_id)

    bring_up.assert_not_awaited()
    assert delete_pg.call_count == delete_failures + 1
    assert query_pg_mock.call_count == 3
    assert manager.get_scale_out_status(request_id)["status"] == "CANCELLED"
    assert manager.create_scale_out_request(num_replicas=2)["status"] == "PENDING"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "width", "fraction"),
    [
        (None, 8, 0.6),
        (
            {
                "num_gpus_per_engine": 4,
                "engine_config": {
                    "mem_fraction_static": 0.8,
                    "enable_prefill_cp": True,
                    "cp_strategy": "zigzag",
                    "attn_cp_size": 2,
                    "moe_dp_size": 2,
                },
            },
            4,
            0.8,
        ),
        (
            {
                "num_gpus_per_engine": 4,
                "engine_config": {"enable_prefill_cp": True, "cp_strategy": "interleave", "moe_dp_size": 4},
            },
            4,
            0.6,
        ),
    ],
    ids=["inherit-baseline", "tp4-worker", "model-inferred-cp"],
)
async def test_colocate_scale_out_launches_configured_replica(pool, monkeypatch, config, width, fraction):
    from relax.backends.sglang.sglang_engine import _compute_server_args

    manager, server, baseline = pool
    args = manager.args
    args.rollout_num_gpus_per_engine = baseline.num_gpus_per_engine = 8
    args.rollout_elastic_config = config
    baseline.sglang_overrides = {
        "model_path": "/models/policy",
        "mem_fraction_static": 0.6,
        "max_running_requests": 32,
    }
    vars(args).update(
        seed=1,
        sglang_ep_size=1,
        use_shard_p2p_weight_sync=False,
        qwen_ple_skip_frozen_sync=False,
        enable_mtp_training=False,
        fp16=False,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
    )

    second_ready = asyncio.get_running_loop().create_future()
    allocate = Mock(
        side_effect=[
            SimpleNamespace(id="first", ready=lambda: AwaitableValue(None)),
            SimpleNamespace(id="second", ready=lambda: second_ready),
        ]
    )
    monkeypatch.setattr(rollout.ray.util, "placement_group", allocate)
    probe = Mock()
    probe.get_gpu_placement.remote.side_effect = [AwaitableValue(("10.0.0.1", i, "node")) for i in range(width)] * 2
    info_actor = Mock()
    info_actor.options.return_value.remote.return_value = probe
    monkeypatch.setattr(placement_group, "InfoActor", info_actor)
    monkeypatch.setattr(rollout.ray, "kill", Mock())

    engines = [make_mock_engine(weight_version="4") for _ in range(2)]
    for index, engine in enumerate(engines):
        engine._actor_id.hex.return_value = f"candidate-{index}"
        engine.init.remote.return_value = AwaitableValue(None)
    actor = Mock()
    actor.options.return_value.remote.side_effect = engines
    monkeypatch.setattr(rollout.ray, "remote", lambda **kwargs: lambda cls: actor)
    waiting = asyncio.Event()
    wait_for_full = manager._colocate.wait_for_full

    async def notify_waiting(request, group, rollback):
        # The second PG becomes ready while the first replica awaits the next Actor FULL.
        if group.pg[0].id == "first":
            second_ready.set_result(None)
        else:
            waiting.set()
        return await wait_for_full(request, group, rollback)

    monkeypatch.setattr(manager._colocate, "wait_for_full", notify_waiting)
    request = manager.create_scale_out_request(num_replicas=3)
    assert request["status"] == "PENDING"
    request_id = request["request_id"]
    scale_out = asyncio.create_task(manager.execute_scale_out(request_id))
    try:
        await asyncio.wait_for(waiting.wait(), 3)
        snapshot, _ = manager.acquire_colocate_full(object())
        assert [(e, n) for e, n, _ in snapshot["receivers"]] == [
            (baseline.engines[0], 8),
            (engines[0], width),
            (engines[1], width),
        ]
        assert snapshot["shared_count"] == 1
        assert await manager.publish_colocate_full(4, ["candidate-0", "candidate-1"]) is None
        manager.release_colocate_full()
        await asyncio.wait_for(scale_out, 3)
    finally:
        scale_out.cancel()
        await asyncio.gather(scale_out, return_exceptions=True)

    bundles = allocate.call_args.args[0]
    assert len(bundles) == width and all(bundle["GPU"] == 1 for bundle in bundles)
    ctor = actor.options.return_value.remote.call_args
    server_args, _ = _compute_server_args(
        ctor.args[0],
        ctor.kwargs["rank"],
        "127.0.0.1:9000",
        9001,
        "127.0.0.1",
        9002,
        base_gpu_id=ctor.kwargs["base_gpu_id"],
        num_gpus_per_engine=ctor.kwargs["num_gpus_per_engine"],
        sglang_overrides=ctor.kwargs["sglang_overrides"],
    )
    assert (server_args["tp_size"], server_args["nnodes"], server_args["mem_fraction_static"]) == (width, 1, fraction)
    assert server_args["model_path"] == "/models/policy" and server_args["max_running_requests"] == 32
    assert baseline.sglang_overrides["mem_fraction_static"] == 0.6
    assert server.engines == [baseline.engines[0], *engines]
    assert manager.get_scale_out_status(request_id)["status"] == "ACTIVE"
    assert manager.create_scale_out_request(num_replicas=4)["status"] == "PENDING"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage",
    ["topology", "timeout", "ports", "init", "health", "late_exit", "retry_exit", "evict_init", "evict_health"],
)
async def test_cancel_colocate_replica_during_startup(pool, remove_pg, monkeypatch, stage):
    manager, server, baseline = pool
    evicted = stage.startswith("evict_")
    if evicted:
        manager.args.num_gpus_per_node = 1
    pg = SimpleNamespace(id="starting", ready=lambda: AwaitableValue(None))
    monkeypatch.setattr(rollout.ray.util, "placement_group", Mock(return_value=pg))
    removed = asyncio.Event()

    def confirm_release(_pg):
        if stage == "retry_exit":
            assert manager.create_scale_out_request(num_replicas=2)["status"] == "CONFLICT"
        if stage == "late_exit" and table.call_count == 1:
            raise RaySystemError("GCS query failed")
        removed.set()
        return {"state": "REMOVED"}

    table = Mock(side_effect=confirm_release)
    monkeypatch.setattr(rollout.ray.util, "placement_group_table", table)
    monkeypatch.setattr(rollout.ray, "kill", Mock())
    started = asyncio.Event()
    stopping, stopped = asyncio.Event(), asyncio.Event()

    async def stall(**kwargs):
        started.set()
        await asyncio.Future()

    probe = Mock()
    probe.get_gpu_placement.remote.side_effect = [
        stall() if stage in ("topology", "timeout") else AwaitableValue(("worker", 0, "node")),
        AwaitableValue(("peer", 0, "node2") if evicted else ("worker", 1, "node")),
    ]
    info_actor = Mock()
    info_actor.options.return_value.remote.return_value = probe
    monkeypatch.setattr(placement_group, "InfoActor", info_actor)
    engine = make_mock_engine()

    async def shutdown(**kwargs):
        failures = {"init": 1, "retry_exit": 2}.get(stage, 0)
        if engine.shutdown.options.return_value.remote.call_count <= failures:
            raise RuntimeError("process exit timed out")
        stopping.set()
        await stopped.wait()

    engine.shutdown.options.return_value.remote.side_effect = shutdown
    actor = Mock()
    actor.options.return_value.remote.return_value = engine
    if evicted:
        peer = make_mock_engine()
        peer.init.remote.return_value = AwaitableValue(None)
        peer.shutdown.options.return_value.remote.return_value = AwaitableValue(None)
        actor.options.return_value.remote.side_effect = [engine, peer]
        engine.eviction_age.options.return_value.remote.side_effect = asyncio.get_running_loop().create_future
        for worker, host in ((engine, "worker"), (peer, "peer")):
            worker._get_current_node_ip_and_free_port.remote.side_effect = (
                lambda start_port=20000, consecutive=1, host=host: AwaitableValue((host, start_port))
            )
    monkeypatch.setattr(rollout.ray, "remote", lambda **kwargs: lambda cls: actor)
    engine.init.remote.return_value = AwaitableValue(None)
    loop = asyncio.get_running_loop()
    release_port = threading.Event()

    def blocked_port():
        loop.call_soon_threadsafe(started.set)
        assert release_port.wait(3)
        return AwaitableValue(("worker", 15000))

    if stage == "ports":
        engine._get_current_node_ip_and_free_port.remote.side_effect = blocked_port
    if stage in ("health", "evict_health"):
        engine.health_generate.remote.side_effect = stall
    if stage in ("init", "late_exit", "retry_exit", "evict_init"):
        engine.init.remote.side_effect = stall
    if stage == "late_exit":
        monkeypatch.setattr(colocate_scale_out, "_COLOCATE_SHUTDOWN_RESERVE", 0.01)

    request_id = manager.create_scale_out_request(num_replicas=2)["request_id"]
    task = asyncio.create_task(manager.execute_scale_out(request_id))
    try:
        await asyncio.wait_for(started.wait(), 2)
        if stage == "timeout":
            manager._scale_out_requests[request_id].created_at -= manager.args.scale_out_timeout + 1
        elif evicted:
            signal = Mock(return_value=AwaitableValue(0.0))
            peer.eviction_age.options.return_value.remote.side_effect = signal
        else:
            assert manager.cancel_scale_out(request_id)["status"] == "CANCELLED"
        if stage in ("init", "health", "late_exit", "retry_exit") or evicted:
            if stage in ("late_exit", "retry_exit"):
                await asyncio.wait_for(task, 2)
                assert manager.get_scale_out_status(request_id)["status"] == "CANCELLED"
                assert manager.create_scale_out_request(num_replicas=2)["status"] == "CONFLICT"
            await asyncio.wait_for(stopping.wait(), 3)
            remove_pg.assert_not_called()
            stopped.set()
        await asyncio.wait_for(task, 2)
        await asyncio.wait_for(removed.wait(), 2)
        if stage == "timeout" or evicted:
            assert manager.get_scale_out_status(request_id)["status"] == "FAILED"
        if evicted:
            signal.assert_called()
            peer.register_to_router.remote.assert_not_called()
            engine.register_to_router.remote.assert_not_called()
            assert engine.eviction_age.options.return_value.remote.call_count in (1, 2)
        if stage == "ports":
            rollout.ray.kill.assert_any_call(engine)
            engine.init.remote.assert_not_called()
        remove_pg.assert_called_once_with(pg)
        assert server.engine_groups == [baseline]
        assert manager.create_scale_out_request(num_replicas=2)["status"] == "PENDING"
    finally:
        release_port.set()
        stopped.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_dispose_retries_failed_rollbacks_independently(pool, monkeypatch):
    manager, server, _ = pool
    published = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=1)
    published.pg = (SimpleNamespace(id="published"), [0, 1], [2, 3])
    published.engines[0].shutdown.options.return_value.remote.side_effect = RuntimeError("still running")
    server.engine_groups.append(published)
    remove = Mock(side_effect=[RaySystemError("GCS unavailable"), None, None])
    monkeypatch.setattr(rollout.ray.util, "remove_placement_group", remove)

    for rank in (2, 3):
        group = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=rank)
        group.pg = (SimpleNamespace(id=rank), [0, 1], [2 * rank, 2 * rank + 1])
        group.engines[0].shutdown.options.return_value.remote.side_effect = [
            rollout.ray.exceptions.RayActorError(),
            AwaitableValue(None),
        ]
        asyncio.run(manager._rollback_engines(group))
    remove.assert_not_called()
    next_request = manager.create_scale_out_request(num_replicas=3)
    assert next_request["status"] == "PENDING"
    manager.cancel_scale_out(next_request["request_id"])
    with pytest.raises(RuntimeError, match="Could not confirm exit"):
        manager.dispose()
    assert [c.args[0].id for c in remove.call_args_list] == [2, 3, 2]
    assert manager.create_scale_out_request(num_replicas=3)["status"] == "CONFLICT"


def test_scale_in_retries_unconfirmed_colocate_shutdown_before_freeing_pg(pool, remove_pg, monkeypatch):
    manager, server, _ = pool

    def active_ranks():
        groups = manager.get_engines_info()["models"]["default"]["engine_groups"]
        return [e["rank"] for g in groups for e in g["engines"] if e["status"] == "active"]

    group = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=1)
    pg = SimpleNamespace(id="scaled")
    group.pg = (pg, [0, 1], [4, 5])
    server.engine_groups.append(group)
    engine = group.engines[0]
    engine.shutdown.options.return_value.remote.side_effect = [TimeoutError(), AwaitableValue(None)]
    monkeypatch.setattr(rollout.ray, "kill", Mock())
    request = ScaleInRequest("scale-in", ScaleInStatus.PENDING, num_replicas=1)
    asyncio.run(manager._scale_in(request))

    assert request.status is ScaleInStatus.FAILED
    assert request.failed_engines == ["group_1_engine_0"]
    assert active_ranks() == [0, 1]
    rollout.ray.kill.assert_not_called()
    remove_pg.assert_not_called()
    assert manager.create_scale_out_request(num_replicas=3)["status"] == "CONFLICT"
    manager._check_and_handle_evictions()
    engine.shutdown.options.assert_called_with(concurrency_group="colocate_shutdown")
    engine.shutdown.options.return_value.remote.assert_called_with(wait_for_exit=5.0, unregister=False)
    remove_pg.assert_called_once_with(pg)
    assert active_ranks() == [0]


@pytest.mark.asyncio
async def test_noncontiguous_pg_cannot_start_an_engine(pool, monkeypatch):
    manager, server, _ = pool
    request = ScaleOutRequest("scale", ScaleOutStatus.CREATING, num_replicas=1)
    probe = Mock()
    probe.get_gpu_placement.remote.side_effect = [AwaitableValue(("10.0.0.1", i, "node")) for i in (4, 6)]
    probe_class = Mock()
    probe_class.options.return_value.remote.return_value = probe
    monkeypatch.setattr(placement_group, "InfoActor", probe_class)
    create_group = Mock()
    monkeypatch.setattr(rollout, "EngineGroup", create_group)
    monkeypatch.setattr(rollout.ray, "kill", Mock())

    result = await manager._bring_up_single_replica(request, server, object(), 0, 2, 4)

    assert not result.success
    create_group.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("train_duration", [250, 650])
async def test_scale_in_waits_for_actor_admission_within_request_budget(pool, monkeypatch, remove_pg, train_duration):
    manager, server, baseline = pool
    manager.args.rollout_num_gpus_per_engine = baseline.num_gpus_per_engine = 8
    dynamic = make_engine_group(args=manager.args, num_gpus_per_engine=4, is_scaled_out=True, rank_offset=2)
    dynamic.pg = (object(), [0, 1, 2, 3], [0, 1, 2, 3])
    server.engine_groups.append(dynamic)
    dynamic.engines[0].shutdown.options.return_value.remote.return_value = AwaitableValue(None)
    source = Mock()
    snapshot, _ = manager.acquire_colocate_full(source)
    old_group = snapshot["group_name"]
    request = ScaleInRequest("scale-in", ScaleInStatus.PENDING, num_replicas=1, timeout_secs=600)
    now = 0.0

    async def advance(seconds):
        nonlocal now
        now += seconds
        if now >= 120 and manager._is_weight_updating:
            manager.release_colocate_full()
        if now >= train_duration:
            manager.acknowledge_colocate_group_removed(old_group)

    monkeypatch.setattr(rollout, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(colocate_scale_out, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(colocate_scale_out.asyncio, "sleep", advance)
    monkeypatch.setattr(colocate_scale_out.ray, "wait", lambda *a, **kw: ([], []))

    await manager._scale_in(request)

    assert request.status is (ScaleInStatus.COMPLETED if train_duration < 600 else ScaleInStatus.FAILED)
    assert server.engine_groups == ([baseline] if train_duration < 600 else [baseline, dynamic])
    if train_duration < 600:
        snapshot, _ = manager.acquire_colocate_full(object())
        assert snapshot["receivers"] == [(baseline.engines[0], 8, 0)]
        assert snapshot["group_name"] is None
    assert now < 601
    if train_duration > 600:
        assert manager.acquire_colocate_full(source) == (None, old_group)
        assert "Timed out disconnecting" in request.error_message


@pytest.mark.parametrize("old_group_connected", [True, False])
def test_colocate_sigterm_between_polls_fences_next_full_and_uses_remaining_drain_time(
    pool, remove_pg, monkeypatch, old_group_connected
):
    manager, server, baseline = pool
    manager.args.scale_in_drain_timeout = 30
    group = make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=1)
    group.pg = (object(), [0, 1], [4, 5])
    server.engine_groups.append(group)
    engine = group.engines[0]
    engine.shutdown.options.return_value.remote.return_value = AwaitableValue(None)
    source = object()
    previous, _ = manager.acquire_colocate_full(source)
    manager.release_colocate_full()
    if not old_group_connected:
        manager.acknowledge_colocate_group_removed(previous["group_name"])

    # No background poll has run since SIGTERM. The sender can retire the
    # old group during admission but must not start another broadcast.
    engine.eviction_age.options.return_value.remote.return_value = AwaitableValue(17.0)
    with monkeypatch.context() as patch:
        patch.setattr(rollout.ray, "wait", lambda refs, **kwargs: ([], refs))
        assert manager.acquire_colocate_full(source) == (None, None)
    assert manager.acquire_colocate_full(source) == (None, previous["group_name"] if old_group_connected else None)
    remove_pg.assert_not_called()
    if old_group_connected:
        manager.acknowledge_colocate_group_removed(previous["group_name"])
    manager._check_and_handle_evictions()

    assert 0 < engine.flush_cache.remote.call_args.kwargs["timeout_s"] < 13
    engine.unregister_from_router.remote.assert_called_once()
    engine.shutdown.options.return_value.remote.assert_called_once()
    remove_pg.assert_called_once_with(group.pg[0])
    assert server.engine_groups == [baseline]


@pytest.mark.parametrize(
    ("ages", "split_polls"),
    [((24.0,), False), ((1.0, 24.0), False), ((24.0, 1.0), False), ((1.0, 24.0), True), ((24.0, 1.0), True)],
)
def test_colocate_late_signal_waits_for_disconnect_ack_before_removal(pool, remove_pg, monkeypatch, ages, split_polls):
    manager, server, baseline = pool
    manager.args.scale_in_drain_timeout = 30
    group = make_engine_group(
        args=manager.args,
        engines=[make_mock_engine() for _ in ages],
        num_gpus_per_engine=len(ages) * manager.args.num_gpus_per_node,
        is_scaled_out=True,
        rank_offset=1,
    )
    group.pg = (object(), [0, 1], [4, 5])
    server.engine_groups.append(group)
    source = Mock()
    snapshot, _ = manager.acquire_colocate_full(source)
    manager.release_colocate_full()

    def disconnect(name):
        asyncio.get_running_loop().call_soon(manager.acknowledge_colocate_group_removed, name)
        return AwaitableValue(None)

    source.disconnect_colocate_weight_group.options.return_value.remote.side_effect = disconnect
    primary = group.engines[0]
    for engine, age in zip(group.all_engines, ages, strict=True):
        engine.shutdown.options.return_value.remote.return_value = AwaitableValue(None)
        engine.eviction_age.options.return_value.remote.return_value = AwaitableValue(age)
    if split_polls:
        monkeypatch.setattr(rollout.ray, "wait", lambda refs, **kw: (refs[:1], refs[1:]))
        manager._check_and_handle_evictions(fence_only=True)
        monkeypatch.setattr(rollout.ray, "wait", lambda refs, **kw: (refs[1:], refs[:1]))
    manager._check_and_handle_evictions()

    # The oldest signal leaves six seconds, less than the shutdown reserve.
    primary.flush_cache.remote.assert_not_called()
    primary.unregister_from_router.remote.assert_called_once()
    source.disconnect_colocate_weight_group.options.return_value.remote.assert_called_once_with(snapshot["group_name"])
    remove_pg.assert_called_once_with(group.pg[0])
    assert server.engine_groups == [baseline]


@pytest.mark.asyncio
@pytest.mark.parametrize("late_signal", [False, True])
async def test_colocate_scale_in_keeps_normal_drain_when_another_pg_is_evicted(pool, monkeypatch, late_signal):
    manager, server, baseline = pool
    manager.args.scale_in_drain_timeout = 30
    normal, evicted = [make_engine_group(args=manager.args, is_scaled_out=True, rank_offset=i) for i in (1, 2)]
    for group in (evicted, normal):
        group.pg = (object(), [0, 1], [2 * group.rank_offset, 2 * group.rank_offset + 1])
        group.engines[0].shutdown.options.return_value.remote.return_value = AwaitableValue(None)
        server.engine_groups.append(group)

    clock = time.monotonic()
    monkeypatch.setattr(colocate_scale_out, "time", SimpleNamespace(monotonic=lambda: clock))
    source = Mock()
    previous, _ = manager.acquire_colocate_full(source)
    manager.release_colocate_full()

    def disconnect(name):
        asyncio.get_running_loop().call_soon(manager.acknowledge_colocate_group_removed, name)
        return AwaitableValue(None)

    source.disconnect_colocate_weight_group.options.return_value.remote.side_effect = disconnect
    request_id = manager.create_scale_in_request(num_replicas=2 if late_signal else 1)["request_id"]
    draining = asyncio.Event()
    normal_engine = normal.engines[0]
    evicted_engine = evicted.engines[0]

    async def unregister(**kwargs):
        draining.set()
        return True

    normal_engine.unregister_from_router.remote.side_effect = unregister
    if not late_signal:
        evicted_engine.eviction_age.options.return_value.remote.return_value = AwaitableValue(24.0)
        manager._check_and_handle_evictions(fence_only=True)
    released = asyncio.Event()
    loop = asyncio.get_running_loop()

    def remove(pg):
        if pg is evicted.pg[0]:
            loop.call_soon_threadsafe(released.set)

    monkeypatch.setattr(rollout.ray.util, "remove_placement_group", remove)
    task = asyncio.create_task(manager.execute_scale_in(request_id))
    try:
        if late_signal:
            await asyncio.wait_for(draining.wait(), timeout=2)
            evicted_engine.eviction_age.options.return_value.remote.return_value = AwaitableValue(31.0)
            await asyncio.to_thread(manager._check_and_handle_evictions)
        await asyncio.wait_for(released.wait(), timeout=2)
        assert server.engine_groups == [baseline, normal]
        normal.engines[0].shutdown.options.assert_not_called()
    finally:
        clock += 30
        await asyncio.wait_for(task, timeout=2)
    assert manager.get_scale_in_status(request_id)["status"] == "COMPLETED"
    source.disconnect_colocate_weight_group.options.return_value.remote.assert_called_once_with(previous["group_name"])
    evicted_engine.unregister_from_router.remote.assert_called_once()
    normal_engine.unregister_from_router.remote.assert_called_once()
    assert server.engine_groups == [baseline]


def test_colocate_full_retires_dead_receiver_before_next_update(pool, remove_pg, monkeypatch):
    from ray.core.generated.gcs_pb2 import ActorTableData

    manager, server, baseline = pool
    monkeypatch.setattr(rollout.sglang_router, "__version__", "0.3.2")
    source = object()
    dead, survivor = make_mock_engine(), make_mock_engine()
    dead._actor_id.hex.return_value = "dead"
    survivor._actor_id.hex.return_value = "survivor"
    group = make_engine_group(args=manager.args, engines=[dead], is_scaled_out=True, rank_offset=1)
    group.pg = (object(), [0], [0])
    group.skip_dcs_registration = True
    group.engine_init_records[0] = rollout._EngineInitRecord(
        {"url": "http://worker:15000"}, router_cleanup=rollout.RouterWorkerCleanup("dead")
    )
    live = make_engine_group(args=manager.args, engines=[survivor], is_scaled_out=True, rank_offset=2)
    live.pg = (object(), [0], [1])
    server.engine_groups.extend([group, live])
    states = ActorTableData.ActorState
    dead._get_local_state.return_value = states.ALIVE
    survivor._get_local_state.return_value = states.ALIVE
    previous, _ = manager.acquire_colocate_full(source)
    manager.release_colocate_full()

    dead._get_local_state.return_value = states.DEAD
    assert manager.acquire_colocate_full(source) == (None, previous["group_name"])
    manager.acknowledge_colocate_group_removed(previous["group_name"])

    cleanup = Mock(side_effect=[False, True])
    monkeypatch.setattr(rollout, "remove_dead_router_worker", cleanup)
    manager._check_and_handle_evictions()
    assert manager.acquire_colocate_full(source) == (None, None)
    remove_pg.assert_not_called()
    manager._check_and_handle_evictions()
    remove_pg.assert_called_once_with(group.pg[0])
    assert cleanup.call_args.args[2].actor_id == "dead"
    assert server.engine_groups == [baseline, live]
    snapshot, _ = manager.acquire_colocate_full(source)
    assert [receiver[0] for receiver in snapshot["receivers"]] == [baseline.engines[0], survivor]
    assert snapshot["group_name"] != previous["group_name"]


def test_colocate_full_retires_replica_when_non_primary_node_dies(pool, remove_pg, monkeypatch):
    from ray.core.generated.gcs_pb2 import ActorTableData

    manager, server, baseline = pool
    primary, worker = make_mock_engine(), make_mock_engine()
    primary._actor_id.hex.return_value = "primary"
    group = make_engine_group(
        args=manager.args,
        engines=[primary, worker],
        num_gpus_per_engine=2 * manager.args.num_gpus_per_node,
        is_scaled_out=True,
        rank_offset=1,
    )
    group.pg = (object(), [0, 1], [0, 0])
    server.engine_groups.append(group)
    primary.shutdown.options.return_value.remote.return_value = AwaitableValue(None)
    monkeypatch.setattr(rollout.ray, "kill", Mock())
    source = object()
    previous, _ = manager.acquire_colocate_full(source)
    manager.release_colocate_full()

    worker._get_local_state.return_value = ActorTableData.ActorState.DEAD
    assert manager.acquire_colocate_full(source) == (None, previous["group_name"])
    assert manager.fence_failed_colocate_receivers(previous["group_name"]) == {"primary"}
    manager.acknowledge_colocate_group_removed(previous["group_name"])
    assert manager.acquire_colocate_full(source) == (None, None)
    manager._check_and_handle_evictions()

    primary.unregister_from_router.remote.assert_called_once()
    primary.shutdown.options.return_value.remote.assert_called_once()
    worker.shutdown.options.assert_not_called()
    remove_pg.assert_called_once_with(group.pg[0])
    assert server.engine_groups == [baseline]
