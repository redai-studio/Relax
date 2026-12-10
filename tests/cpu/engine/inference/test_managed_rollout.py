# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest

from relax.distributed.ray.rollout import RolloutManager
from relax.engine.inference.types import LifecycleState


@pytest.mark.asyncio
async def test_health_retirement_blocks_new_permits_even_if_shutdown_times_out():
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event, RLock
    from unittest.mock import Mock

    from relax.distributed.ray.rollout import EngineGroupLifecycle, _EngineInitRecord
    from relax.engine.inference.routing import RoutingError
    from relax.utils.health_monitor import RolloutHealthMonitor

    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    group = SimpleNamespace(
        all_engines=[
            SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: "head"), _get_local_state=lambda: "ALIVE")
            for _ in range(2)
        ],
        nodes_per_engine=2,
        pending_shutdown_indices=set(),
        engine_init_records={i: _EngineInitRecord({"url": "http://engine"}) for i in range(2)},
        worker_type="regular",
        rank_offset=0,
        is_scaled_out=False,
        lifecycle_status=EngineGroupLifecycle.ACTIVE,
    )
    owner.servers = {"default": SimpleNamespace(engine_groups=[group], router_ip="router", router_port=80)}
    owner._engine_lifecycle_lock = RLock()
    owner._engine_actor_states = SimpleNamespace(Name=str)
    owner._training_weight_updating = False
    owner._scale_out_weight_updating = False
    owner.synced_actor_ids = {"head"}
    owner.state = LifecycleState.READY
    observed = []

    def shutdown():
        observed.append((route("default"), len(owner.ledger.permits)))
        retiring.set()
        raise TimeoutError

    for engine in group.all_engines:
        engine.shutdown = SimpleNamespace(remote=shutdown)
    assert owner.route_target("default") == "http://router:80"
    # Signal once retirement either waits behind admission or has already marked the slots.
    retiring = Event()

    @contextmanager
    def retirement_boundary():
        if not owner._retirement_lock.acquire(blocking=False):
            retiring.set()
            owner._retirement_lock.acquire()
        try:
            yield
        finally:
            owner._retirement_lock.release()

    route = owner.route_target
    monitor = RolloutHealthMonitor(
        group, Mock(), require_confirmed_shutdown=True, retirement_lock=retirement_boundary()
    )
    with ThreadPoolExecutor(max_workers=1) as executor:

        def route_while_retiring(*args):
            nonlocal retirement
            target = route(*args)
            retirement = executor.submit(monitor._kill_engine, 0)
            assert retiring.wait(timeout=3)
            return target

        retirement = None
        owner.route_target = route_while_retiring
        _, _, _, permit = await owner.admit_request()
        retirement.result(timeout=3)
        owner.route_target = route
    assert permit in owner.ledger.permits
    assert observed == [(None, 1), (None, 1)]
    assert not (await owner.snapshot()).models[0].admission
    with pytest.raises(RoutingError, match="not accepting requests"):
        await owner.admit_request()


@pytest.mark.asyncio
async def test_internal_generation_waits_for_weight_update_then_resumes():
    import httpx

    from relax.engine.inference.executor import InferenceRequestExecutor

    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    owner.servers = {"default": object()}
    owner.route_target = lambda _: "http://router"
    owner.state = LifecycleState.READY
    token = await owner.begin_weight_update()
    remote = SimpleNamespace(
        **{
            name: SimpleNamespace(remote=getattr(owner, name))
            for name in ("admit_request", "complete_request", "wait_ready")
        }
    )
    waiting = asyncio.Event()

    async def wait_ready(*args):
        waiting.set()
        await owner.wait_ready(*args)

    remote.wait_ready.remote = wait_ready
    sent = []

    def upstream(request):
        assert str(request.url) == "http://router/generate"
        assert request.headers["x-test"] == "worker"
        sent.append(request)
        return httpx.Response(200, json={"text": "continued"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        executor = InferenceRequestExecutor(remote, client)
        generation = asyncio.create_task(executor.generate_json({"text": "hello"}, {"x-test": "worker"}))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        assert not generation.done()
        assert not sent
        await owner.end_weight_update(token)
        assert await asyncio.wait_for(generation, 2) == {"text": "continued"}
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_error_stream_drain_waits_for_backend_idle():
    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    owner.servers = {"default": SimpleNamespace()}
    flushed = asyncio.Event()
    entered = asyncio.Event()

    async def flush():
        entered.set()
        await flushed.wait()

    owner.servers["default"].engines = [SimpleNamespace(flush_cache=SimpleNamespace(remote=flush))]
    token = owner.ledger.admit()
    await owner.retain_unfinished_request(token, "default", ("rid",))
    drain = asyncio.create_task(owner.begin_weight_update())
    await owner.end_error_stream(token, "default")
    await asyncio.wait_for(entered.wait(), 1)
    assert token in owner.ledger.permits
    flushed.set()
    await asyncio.wait_for(drain, 1)
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_failed_scale_out_rollback_wakes_fenced_generation():
    from unittest.mock import AsyncMock

    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    owner._start_managed_engines = lambda: setattr(owner, "servers", {"default": object()})
    owner.get_router_address = lambda _: {}
    await owner.start_managed()
    owner._unconfirmed_rollback_engines = []
    owner.ledger.fences.add("dcs")
    waiting = asyncio.create_task(owner.wait_ready())
    engine = SimpleNamespace(
        unregister_dcs=SimpleNamespace(remote=AsyncMock()),
        shutdown=SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("exit unconfirmed"))),
    )
    with pytest.raises(RuntimeError, match="Rollback resource release"):
        await asyncio.to_thread(lambda: asyncio.run(owner._rollback_engines([engine])))
    with pytest.raises(RuntimeError, match="rollback"):
        await asyncio.wait_for(waiting, timeout=1)


@pytest.mark.asyncio
async def test_rollout_admission_waits_for_kv_after_weights_load():
    from unittest.mock import Mock

    from relax.engine.inference.routing import RoutingError

    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    owner.servers = {"default": Mock()}
    owner.route_target = lambda _: "http://router"

    await owner.pool_call("onload_weights")
    with pytest.raises(RoutingError, match="not accepting requests"):
        await owner.admit_request()
    await owner.pool_call("onload_kv")
    await owner.admit_request()
