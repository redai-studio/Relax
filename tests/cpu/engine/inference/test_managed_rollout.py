# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest

from relax.distributed.ray.rollout import RolloutManager
from relax.engine.inference.types import LifecycleState


def actor(identity):
    return SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: identity), _get_local_state=lambda: "ALIVE")


@pytest.fixture
def rollout_owner():
    from threading import RLock

    from relax.distributed.ray.rollout import EngineGroupLifecycle, _EngineInitRecord

    group = SimpleNamespace(
        all_engines=[actor("head"), actor("peer")],
        nodes_per_engine=2,
        pending_shutdown_indices=set(),
        engine_init_records={i: _EngineInitRecord({"url": "http://engine"}) for i in range(2)},
        worker_type="regular",
        rank_offset=0,
        is_scaled_out=False,
        lifecycle_status=EngineGroupLifecycle.ACTIVE,
    )
    owner = RolloutManager.__ray_metadata__.modified_class(None, None, inference_only=True)
    owner.requires_weight_confirmation = True
    owner.synced_actor_ids = set()
    owner.servers = {"default": SimpleNamespace(engine_groups=[group], router_ip="router", router_port=80)}
    owner._engine_lifecycle_lock = RLock()
    owner._engine_actor_states = SimpleNamespace(Name=str)
    owner._training_weight_updating = False
    owner._scale_out_weight_updating = False
    owner.get_rollout_engines_and_lock = lambda: ([group.all_engines[0]], None, 0, [], [])
    owner.register_recovered_engines = lambda ids: None
    owner.state = LifecycleState.READY
    return owner


@pytest.mark.asyncio
async def test_health_retirement_blocks_new_permits_even_if_shutdown_times_out(rollout_owner):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event
    from unittest.mock import Mock

    from relax.engine.inference.routing import RoutingError
    from relax.utils.health_monitor import RolloutHealthMonitor

    owner = rollout_owner
    owner.requires_weight_confirmation = False
    owner.synced_actor_ids.update(("head", "peer"))
    group = owner.servers["default"].engine_groups[0]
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
async def test_replacement_during_dcs_sync_needs_its_own_base_weights(rollout_owner):
    owner = rollout_owner
    group = owner.servers["default"].engine_groups[0]

    async def publish(version, *, replace=False, base=True):
        token = await owner.begin_weight_update("dcs")
        await owner.capture_dcs_recipients(token)
        if replace:
            group.all_engines[1] = actor("replacement")
        await owner.pool_call(
            "register_recovered_engines",
            ["head"],
            weight_token=token,
            weight_version=version,
            base_weights_confirmed=base,
        )
        await owner.end_weight_update(token, version)
        snapshot = (await owner.snapshot()).models[0]
        assert snapshot.required_weight_version == version
        assert snapshot.admission == bool(owner.route_target("default"))
        return snapshot

    assert (await publish("1")).admission
    assert not (await publish("2", replace=True)).admission
    assert not (await publish("3", base=False)).admission
    recovered = await publish("4")
    assert recovered.admission and recovered.replicas[0].weight_version == "4"


def test_scaled_replica_receipt_belongs_to_all_members_and_current_version(rollout_owner):
    pool = rollout_owner
    group = pool.servers["default"].engine_groups[0]
    group.is_scaled_out = True
    pool.required_weight_version = "2"
    pool._seed_sync_receipts = {"head": (("head", "peer"), "1")}
    assert pool.route_target("default") is None
    pool._seed_sync_receipts["head"] = (("head", "peer"), "2")
    assert pool.route_target("default") == "http://router:80"
    group.all_engines[1] = actor("replacement")
    assert pool.route_target("default") is None
    assert not pool.observe(ready=True, state=LifecycleState.READY)[0].admission


@pytest.mark.asyncio
async def test_pd_router_needs_current_versions_on_prefill_and_decode(rollout_owner):
    from copy import copy

    owner = rollout_owner
    groups = owner.servers["default"].engine_groups
    prefill = groups[0]
    prefill.worker_type = "prefill"
    decode = copy(prefill)
    decode.worker_type = "decode"
    decode.rank_offset = 2
    decode.all_engines = [actor("decode-head"), actor("decode-peer")]
    groups.append(decode)
    for version, heads, expected in (("1", ["head"], False), ("2", ["head", "decode-head"], True)):
        token = await owner.begin_weight_update("dcs")
        await owner.capture_dcs_recipients(token)
        await owner.pool_call("register_recovered_engines", heads, weight_token=token, weight_version=version)
        await owner.end_weight_update(token, version)
        assert bool(owner.route_target("default")) == expected
        assert (await owner.snapshot()).models[0].admission == expected


@pytest.mark.asyncio
async def test_internal_generation_waits_for_weight_update_then_resumes(rollout_owner):
    import httpx

    from relax.engine.inference.executor import InferenceRequestExecutor

    owner = rollout_owner
    token = await owner.begin_weight_update()
    await owner.pool_call("get_rollout_engines_and_lock", weight_token=token)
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
        await owner.end_weight_update(token, "1")
        assert await asyncio.wait_for(generation, 2) == {"text": "continued"}
    assert not owner.ledger.permits


@pytest.mark.asyncio
async def test_error_stream_drain_waits_for_backend_idle(rollout_owner):
    owner = rollout_owner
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
