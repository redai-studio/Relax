# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest
import ray

from relax.distributed.ray.inference_handle import ManagedRolloutHandle
from relax.distributed.ray.rollout import RolloutManager
from relax.engine.inference.types import LifecycleState, Role


def test_handle_survives_serialization_and_routes_by_owner():
    class Remote:
        def remote(self, *args, **kwargs):
            return args, kwargs

    manager_handle = SimpleNamespace(pool_call=Remote(), dispose=Remote())
    worker = SimpleNamespace(generate=Remote())
    handle = ray.cloudpickle.loads(ray.cloudpickle.dumps(ManagedRolloutHandle(manager_handle, worker)))
    assert handle.generate.remote(3) == ((3,), {})
    assert handle.offload.remote() == (("offload",), {})
    assert handle.set_train_parallel_config.remote({"tp": 2}) == (("set_train_parallel_config", {"tp": 2}), {})


@pytest.mark.asyncio
async def test_health_retirement_blocks_new_permits_even_if_shutdown_times_out():
    from threading import RLock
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
    owner.memory_ready = True
    owner.state = LifecycleState.READY
    observed = []

    def shutdown():
        observed.append(owner.route_target("default"))
        raise TimeoutError

    for engine in group.all_engines:
        engine.shutdown = SimpleNamespace(remote=shutdown)
    assert owner.route_target("default") == "http://router:80"
    RolloutHealthMonitor(group, Mock(), require_confirmed_shutdown=True)._kill_engine(0)
    assert observed == [None, None]
    assert not (await owner.snapshot()).models[0].admission
    with pytest.raises(RoutingError, match="not accepting requests"):
        await owner.admit_request("rollout")


@pytest.mark.asyncio
async def test_internal_generation_waits_for_weight_update_then_resumes():
    import httpx

    from relax.engine.inference.executor import InferenceRequestExecutor

    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    owner.servers = {"default": object()}
    owner.route_target = lambda _: "http://router"
    owner.memory_ready = True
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
        executor = InferenceRequestExecutor(Role.ROLLOUT, remote, client)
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
    waiting = asyncio.create_task(owner.wait_ready("rollout"))
    engine = SimpleNamespace(
        unregister_dcs=SimpleNamespace(remote=AsyncMock()),
        shutdown=SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("exit unconfirmed"))),
    )
    with pytest.raises(RuntimeError, match="Rollback resource release"):
        await asyncio.to_thread(lambda: asyncio.run(owner._rollback_engines([engine])))
    with pytest.raises(RuntimeError, match="rollback"):
        await asyncio.wait_for(waiting, timeout=1)
