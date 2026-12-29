# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from conftest import make_mock_args

from relax.distributed.ray.genrm_elastic import GenRMElasticPool, remaining
from relax.utils.genrm_client import genrm_request_lease


BASELINE = ("judge-a", 16000)
EXTRA = ("judge-b", 16500)


def start(replica, deadline):
    replica.pool = Mock(**{"eviction_requested.return_value": False, "recover_elastic.return_value": False})
    replica.endpoint = EXTRA if replica.rank == 1 else ("judge-c", 16510)


def scale(pool, target, load=start, *, direction="out", timeout=10, **kwargs):
    _, op = pool.reserve(direction, target, timeout, **kwargs)
    pool.execute(op, load)
    return pool.status(direction, op)


@pytest.fixture
def pool():
    return GenRMElasticPool(1, {0: BASELINE})


@pytest.fixture
def expanded(pool):
    assert scale(pool, 2)["status"] == "ACTIVE"
    return pool._extra[1].pool


def admit_extra(pool, rid):
    assert pool.admit("fixed-" + rid) == BASELINE
    assert pool.admit(rid) == EXTRA


@pytest.mark.parametrize("count", [1, 2])
def test_degraded_baseline_reserves_original_ranks(count):
    from relax.distributed.ray.genrm import GenRMManager

    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace()
    manager._log_prefix = "judge"
    manager._onloaded = True
    manager.nodes_per_engine = 1
    manager.all_engines = [Mock() for _ in range(count)]
    manager._engine_addr_and_ports = {i: {"host": "judge", "port": i + 1} for i in range(count)}
    pool = manager._elastic = GenRMElasticPool(count, manager._baseline_endpoints())
    manager._publish_baseline(offloaded=False)
    original = manager.describe_genrm()["engines"][0]
    manager._fanout = Mock(side_effect=[[0], []])

    def retire(dead):
        assert not pool.describe()["engines"]
        manager.all_engines[dead[0]] = None

    manager._retire_engines = retire
    manager._init_engines = Mock()  # First recovery leaves rank 0 dead.
    manager.offload()
    assert pool.describe()["offloaded_replicas"] == count - 1 and not pool.describe()["engines"]
    if count > 1:
        manager.onload()  # Degraded reload.
    assert pool.describe()["min_replicas"] == count - 1
    assert scale(pool, count)["status"] == "ACTIVE"
    manager.all_engines[0] = Mock()
    manager.onload()
    rebuilt = manager.describe_genrm()["engines"][0]
    assert original["url"] == rebuilt["url"] and original["instance_id"] != rebuilt["instance_id"]
    assert manager.describe_genrm()["engines"][0]["instance_id"] == rebuilt["instance_id"]
    assert {row["rank"] for row in pool.describe()["engines"]} == set(range(count + 1))


def test_new_replica_absorbs_backlog(pool):
    assert [pool.admit(str(i)) for i in range(3)] == [BASELINE] * 3
    scale(pool, 2)
    assert [pool.admit(str(i)) for i in range(3, 6)] == [EXTRA] * 3
    pool.finish("0")
    pool.finish("0")
    assert pool.admit("next", with_rank=True) == (*BASELINE, 0)
    assert pool.admit("balanced") == EXTRA


@pytest.mark.parametrize("before_reserve", [True, False])
def test_force_shrink_includes_quarantined_replicas(pool, expanded, before_reserve):
    admit_extra(pool, "lost")
    admit_extra(pool, "busy")
    if before_reserve:
        pool.finish("lost", uncertain=True)
    _, op = pool.reserve("in", 1, 10, force=True)
    if not before_reserve:
        pool.finish("lost", uncertain=True)
    pool.execute(op, start)
    assert pool.status("in", op)["removed_engines"] == ["engine_1"]
    assert pool.finish("busy") and expanded.retire_elastic.call_args.kwargs["force"]
    assert pool.describe()["draining_replicas"] == 0


@pytest.mark.parametrize("outcome", ["finish", "shutdown", "degraded", "evicted"])
def test_drain_wakes_on_finish_or_shutdown(pool, expanded, outcome, monkeypatch):
    admit_extra(pool, "busy")
    waiting, wait = Event(), pool._condition.wait_for

    def drain(predicate, timeout):
        waiting.set()
        return wait(predicate, timeout=timeout)

    monkeypatch.setattr(pool._condition, "wait_for", drain)
    _, op = pool.reserve("in", 1, 5)
    with ThreadPoolExecutor(1) as worker:
        done = worker.submit(pool.execute, op, start)
        assert waiting.wait(2) and pool.status("in", op)["status"] == "DRAINING"
        assert [pool.admit(rid) for rid in ("new", "new2")] == [BASELINE, BASELINE]
        expanded.retire_elastic.assert_not_called()
        if outcome in {"degraded", "evicted"}:
            pool.publish_baseline({}, offloaded=True)
            expanded.eviction_requested.return_value = outcome == "evicted"
        if outcome == "shutdown":
            pool.stop_admission()
        else:
            pool.finish("busy")
        done.result(timeout=2)
    result = pool.status("in", op)
    assert result["status"] == ("FAILED" if outcome in {"shutdown", "evicted"} else "COMPLETED")
    assert expanded.retire_elastic.call_count == int(outcome in {"finish", "evicted"})
    if outcome == "degraded":
        assert not result["selected_engines"] and pool.admit("next") == EXTRA
        assert scale(pool, 0, direction="in", engine_urls=("judge-b:16500",), force=True)["status"] == "COMPLETED"


@pytest.mark.parametrize("evicted", [False, True])
def test_shrink_timeout_only_restores_healthy_routes(pool, expanded, evicted):
    admit_extra(pool, "busy")
    expanded.eviction_requested.return_value = evicted
    assert scale(pool, 1, direction="in", timeout=0)["status"] == "FAILED"
    assert pool.describe()["current_replicas"] == (1 if evicted else 2)
    expanded.recover_elastic.return_value = True
    pool.finish("busy", uncertain=True)
    pool.retry_cleanup()
    assert expanded.retire_elastic.called == evicted
    assert pool.describe()["current_replicas"] == (1 if evicted else 2)


@pytest.mark.parametrize("shutdown", [False, True])
def test_drain_yields_to_shutdown_without_losing_ownership(pool, expanded, monkeypatch, shutdown):
    from relax.distributed.ray import genrm

    actor = Mock()
    backend = object.__new__(genrm._GenRMEnginePool)
    backend.all_engines, backend.nodes_per_engine = [actor], 1
    backend._elastic_drained, backend._elastic_replica = False, False
    backend._shutdown_refs = {}
    backend.eviction_requested = expanded.eviction_requested
    pool._extra[1].pool = backend
    monkeypatch.setattr(genrm.ray, "kill", Mock())
    monkeypatch.setattr(genrm.ray, "get", lambda ref, timeout: ref)

    def drain(**kwargs):
        assert kwargs["drain_id"] and 3 < kwargs["timeout"] <= 300
        if shutdown:
            pool.stop_admission()
        return actor.drain_elastic.remote.call_count == 2

    actor.drain_elastic.remote.side_effect = drain
    status = scale(pool, 1, direction="in", timeout=300)
    if shutdown:
        assert status["status"] == "FAILED" and pool._retiring[1].pool is backend
        actor.shutdown_elastic.remote.assert_not_called()
        pool.close(force=True)
        actor.pause_generation.remote.assert_called_once()
    else:
        assert status["status"] == "COMPLETED" and actor.drain_elastic.remote.call_count == 2
        assert len({call.kwargs["drain_id"] for call in actor.drain_elastic.remote.call_args_list}) == 1
    actor.shutdown_elastic.remote.assert_called_once()
    assert not pool._retiring


@pytest.mark.parametrize("expired", [False, True])
def test_forced_retirement_hands_pending_shutdown_to_close(pool, expanded, monkeypatch, expired):
    from relax.distributed.ray import genrm

    scale(pool, 3)
    actor = Mock()
    backend = object.__new__(genrm._GenRMEnginePool)
    backend.all_engines, backend.nodes_per_engine = [actor], 1
    backend._elastic_drained, backend._elastic_replica = False, False
    backend._shutdown_refs = {}
    pool._extra[2].pool = backend
    kill = Mock()
    monkeypatch.setattr(genrm.ray, "kill", kill)

    pending = object()
    actor.shutdown_elastic.remote.side_effect = [pending, object()]
    waits = []
    finished = False

    def get(ref, *, timeout):
        if ref is pending:
            waits.append(timeout)
            if not finished:
                pool.stop_admission()
                raise genrm.ray.exceptions.GetTimeoutError("exit still in flight")
            if expired:
                raise TimeoutError("backend exhausted the scale-in deadline")

    monkeypatch.setattr(genrm.ray, "get", get)
    assert scale(pool, 1, direction="in", force=True)["status"] == "FAILED"
    assert len(waits) == 1 and waits[0] <= 1
    expanded.retire_elastic.assert_not_called()
    with pytest.raises(genrm.ray.exceptions.GetTimeoutError):
        pool.close(force=True)
    kill.assert_not_called()
    assert pool._retiring[2].pool is backend
    expanded.retire_elastic.assert_called_once()

    actor.shutdown_elastic.remote.assert_called_once()
    finished = True
    pool.close(force=True)
    assert actor.shutdown_elastic.remote.call_count == (2 if expired else 1)
    kill.assert_called_once_with(actor)
    expanded.retire_elastic.assert_called_once()
    assert not pool._retiring


def test_failed_scale_in_retains_ownership_until_forced_release(pool, expanded):
    scale(pool, 3)
    expanded.retire_elastic.side_effect = [TimeoutError(), None]
    result = scale(pool, 1, direction="in")
    assert result["removed_engines"] == ["engine_2"] and result["failed_engines"] == ["engine_1"]
    assert pool.needs_cleanup()
    result = scale(pool, 0, direction="in", engine_urls=("judge-b:16500",), force=True)
    assert result["removed_engines"] == ["engine_1"] and not pool.needs_cleanup()


@pytest.mark.parametrize("phase,target", [("before", 2), ("during", 2), ("during", 3), ("last", 3), ("after", 2)])
def test_recovery_during_expansion_stops_redundant_allocation(pool, expanded, phase, target):
    expanded.recover_elastic.return_value = True
    admit_extra(pool, "lost")
    admit_extra(pool, "busy")
    pool.finish("lost", uncertain=True)
    attempted, started = [], []

    def load(replica, deadline):
        attempted.append(replica.rank)
        if phase == "during" or (phase == "last" and replica.rank == 3):
            pool.finish("busy")
            pool.poll_scale_out(deadline)
        start(replica, deadline)
        started.append(replica.rank)

    if phase == "before":
        pool.finish("busy")
    result = scale(pool, target, load)
    if phase == "after":
        pool.finish("busy")
    pool.retry_cleanup()
    assert started == ([2] if target == 3 or phase == "after" else [])
    assert attempted == {"before": [], "last": [2, 3]}.get(phase, [2])
    assert result["status"] == "ACTIVE" and not result["failed_engines"]
    assert pool.describe()["current_replicas"] == target and not pool.needs_cleanup()


def test_failed_final_check_interrupts_sibling_after_uncertain_finish():
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)

    def recheck(**kwargs):
        admit_extra(pool, "first")
        admit_extra(pool, "second")
        pool.finish("first", uncertain=True)
        return True

    def load(replica, deadline):
        start(replica, deadline)
        replica.pool.eviction_requested.side_effect = lambda **kw: bool(pool._extra) and recheck()

    assert scale(pool, 2, load)["status"] == "FAILED"
    assert "second" in pool._leases and pool.finish("second")


@pytest.mark.parametrize("cancel", [False, True])
def test_partial_start_keeps_leases_until_cleanup(cancel):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    _, op = pool.reserve("out", 3, 10)

    def load(replica, deadline):
        start(replica, deadline)
        if replica.rank == 2:
            with pool._condition:
                assert pool._condition.wait_for(lambda: 1 in pool._extra, timeout=3)
            admit_extra(pool, "held")
            admit_extra(pool, "lost")
            pool.finish("lost", uncertain=True)
            if cancel:
                pool.cancel_scale_out(op)
            raise RuntimeError("sibling failed")
        replica.pool.recover_elastic.return_value = True

    pool.execute(op, load)
    early = pool._retiring[1].pool
    early.retire_elastic.assert_not_called()
    if cancel:
        assert pool.status("out", op)["status"] == "REMOVING"
    pool.finish("held")
    pool.retry_cleanup()
    if cancel:
        assert pool.status("out", op)["status"] == "CANCELLED"
        assert early.retire_elastic.call_args.kwargs["fence"]
    else:
        assert pool.admit("back") == EXTRA


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("evicted", [True, False])
def test_parallel_rollback_with_eviction_or_late_placement(monkeypatch, keep, evicted):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep)
    clock = Mock(monotonic=Mock(return_value=10))
    monkeypatch.setattr("relax.distributed.ray.genrm_elastic.time", clock)
    placed, slots, routes = Barrier(2), {}, []

    def load(replica, deadline):
        start(replica, deadline)
        if replica.rank <= 2:
            slots[replica.startup_slot] = replica.pool
            placed.wait(timeout=3)
            if not evicted:
                clock.monotonic.return_value = deadline + 1
        else:
            # Starting the third candidate implies at least one sibling is ready.
            routes.extend(pool.admit(key) for key in ("a", "b"))
            replica.pool.eviction_requested.return_value = True

    result = scale(pool, 4, load)
    assert set(slots) == {0, 1}
    assert result["status"] == ("PARTIAL" if keep else "FAILED")
    assert result["failed_engines"] == ["engine_3"]
    assert result["current_replicas"] == (3 if keep else 1)
    assert all(b.retire_elastic.call_count == int(not keep) for b in slots.values())
    if evicted:
        assert routes[0] == BASELINE and (routes[1] != BASELINE) == keep
    else:
        assert result["failure_categories"] == ["PROVISION_TIMEOUT"]


@pytest.mark.parametrize("cleanup", ["normal", "retry", "slow"])
def test_failed_placement_releases_while_sibling_starts(monkeypatch, cleanup):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    cleaning, released, published = Event(), Event(), Event()

    def remove(pg):
        if cleanup == "retry" and not cleaning.is_set():
            cleaning.set()
            raise TimeoutError
        cleaning.set()
        if cleanup == "slow":
            with pool._condition:
                if pool._condition.wait_for(lambda: 2 in pool._extra, timeout=3):
                    published.set()
        released.set()

    delete = Mock(side_effect=remove)
    monkeypatch.setattr("ray.util.remove_placement_group", delete)
    monkeypatch.setattr("ray.util.placement_group_table", lambda pg: {"state": "REMOVED"})

    def load(replica, deadline):
        if replica.rank == 1:
            replica.pg = object()
            raise RuntimeError("load failed")
        ready = cleaning if cleanup == "slow" else released
        while not ready.wait(0.01):
            assert time.monotonic() < deadline
            pool.poll_scale_out(deadline)
        start(replica, deadline)

    result = scale(pool, 3, load, timeout=5)
    assert result["status"] == "PARTIAL" and result["engine_ids"] == ["engine_2"]
    assert delete.call_count == (2 if cleanup == "retry" else 1)
    assert not pool.needs_cleanup()
    if cleanup == "slow":
        assert published.is_set()


@pytest.mark.parametrize(
    ("placement_s", "startup_s", "expected"),
    [(921, 400, "ACTIVE"), (1201, 0, "FAILED"), (921, 1201, "FAILED")],
)
def test_scale_out_bounds_placement_and_startup_separately(monkeypatch, pool, placement_s, startup_s, expected):
    from relax.backends.sglang.sglang_engine import _compute_genrm_server_args
    from relax.distributed.ray import genrm as genrm_module

    manager = object.__new__(genrm_module.GenRMManager.__ray_metadata__.modified_class)
    manager.args = make_mock_args(
        genrm_elastic_config={"num_gpus_per_engine": 2, "engine_config": {"inherit_rollout_config": False}},
        genrm_num_gpus_per_engine=4,
        genrm_model_path="/judge",
        rollout_engine_init_timeout=60,
        seed=42,
    )
    manager.port_window_index = 0
    manager._baseline_ports = 500
    manager._elastic = pool
    _, op = pool.reserve("out", 2, 1200)
    clock = Mock(return_value=pool._active.started_at)
    monkeypatch.setattr(genrm_module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr("relax.distributed.ray.genrm_elastic.time", SimpleNamespace(monotonic=clock))

    def allocate(replica, width, *args):
        clock.return_value += placement_s
        assert width == 2
        return object(), [0, 1], [4, 5]

    def start(deadline):
        clock.return_value += startup_s
        remaining(deadline)

    engine = genrm_module._GenRMEnginePool
    launch, retire = Mock(side_effect=start), Mock()
    monkeypatch.setattr(genrm_module, "allocate_replica", allocate)
    monkeypatch.setattr(engine, "start_elastic", launch)
    monkeypatch.setattr(engine, "retire_elastic", retire)
    monkeypatch.setattr(engine, "eviction_requested", Mock(return_value=False))
    monkeypatch.setattr(engine, "get_engine_hosts_ports", Mock(return_value=[EXTRA]))
    pool.execute(op, manager._bring_up_elastic)
    result = pool.status("out", op)
    assert result["status"] == expected
    assert launch.called == (placement_s <= 1200)
    assert retire.called == (placement_s <= 1200 and startup_s > 1200)
    if expected == "ACTIVE":
        backend = pool._extra[1].pool
        pg, _, idx = backend._resolve_placement(0)
        server, _ = _compute_genrm_server_args(backend.args, 0, None, 16501, *EXTRA, base_gpu_id=pg[2][idx])
        assert server["tp_size"] == 2 and server["base_gpu_id"] == 4
        assert manager.args.genrm_num_gpus_per_engine == 4


@pytest.mark.parametrize("stage", ["init", "session", "loading"])
def test_retire_during_blocked_startup(monkeypatch, stage):
    from relax.distributed.ray import genrm

    backend = object.__new__(genrm._GenRMEnginePool)
    actor = Mock()
    backend.all_engines, backend._placement_hosts, backend._elastic_replica = [actor], None, True
    backend._shutdown_refs = {}
    backend._init_engines = Mock(side_effect=TimeoutError if stage == "init" else None)
    backend._wait_for_startup = Mock(side_effect=[TimeoutError] if stage == "session" else [[{}], TimeoutError])
    kill, get = Mock(), Mock()
    monkeypatch.setattr(genrm.ray, "kill", kill)
    monkeypatch.setattr(genrm.ray, "get", get)
    with pytest.raises(TimeoutError):
        backend.start_elastic(time.monotonic() + 60)
    if stage == "loading":
        get.side_effect = [TimeoutError, None]
        with pytest.raises(TimeoutError):
            backend.retire_elastic(time.monotonic() + 60, drain=False, fence=False)
        kill.assert_not_called()
        assert backend.all_engines == [actor]
    backend.retire_elastic(time.monotonic() + 60, drain=False, fence=False)
    assert actor.start_elastic_server.remote.called == (stage == "loading")
    assert actor.shutdown_elastic.remote.call_count == (2 if stage == "loading" else 0)
    kill.assert_called_once_with(actor)
    assert backend.all_engines == [None]


@pytest.mark.parametrize("devices,width", [(8, 4), (16, 1)])
def test_parallel_genrm_replicas_probe_disjoint_ports_on_one_node(devices, width):
    from relax.distributed.ray.genrm import _allocate_genrm_engine_addr_and_ports as allocate
    from relax.distributed.ray.genrm import _baseline_port_budget

    args = SimpleNamespace(
        num_gpus_per_node=devices,
        genrm_num_gpus=devices,
        genrm_num_gpus_per_engine=width,
        genrm_engine_config={},
        genrm_elastic_config={"engine_config": {}},
    )
    engine = Mock()
    probe = engine._get_current_node_ip_and_free_port.remote
    probe.side_effect = lambda start_port=None, **kw: ("host", start_port)

    def wait(ref, timeout):
        return ref

    budget = _baseline_port_budget(args)
    bound = 15999
    for slot in (None, 0, 1):
        args.genrm_num_gpus = devices if slot is None else width
        engines = [(rank, engine) for rank in range(args.genrm_num_gpus // width)]
        probe.reset_mock()
        allocate(args=args, new_engines=engines, baseline_ports=budget, startup_slot=slot, wait_for_startup=wait)
        ports = [call.kwargs for call in probe.call_args_list if call.kwargs]
        assert len(ports) == 3 * len(engines)
        assert min(p["start_port"] for p in ports) > bound
        assert all(p["start_port"] + p["consecutive"] - 1 <= p["max_port"] < 17000 for p in ports)
        bound = max(p["max_port"] for p in ports)


@pytest.mark.parametrize(
    "engine,rollout,error",
    [
        ({"ep_size": 4}, {}, "ep_size"),
        ({"attn_dp_size": 2}, {"sglang_attn_cp_size": 2}, "attn_cp_size"),
        ({"ep_size": 2, "attn_cp_size": 2}, {"sglang_moe_dp_size": 2}, "moe_dp_size"),
        ({"moe_dp_size": 4}, {}, "moe_dp_size"),
    ],
)
def test_invalid_elastic_topology_fails_before_manager_creation(engine, rollout, error, monkeypatch):
    from relax.distributed.ray.placement_group import create_genrm_managers

    config = {"num_gpus_per_engine": 2, "engine_config": engine}
    args = SimpleNamespace(_genrm_instances_resolved={"__default__": {"elastic_config": config}}, **rollout)
    monkeypatch.setattr("relax.distributed.ray.placement_group.create_genrm_manager", Mock())
    with pytest.raises(ValueError, match=error):
        create_genrm_managers(args, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,reply",
    [
        ("abort", httpx.Response(200, json={"meta_info": {"finish_reason": {"type": "abort"}}})),
        ("499", httpx.Response(499, json={"error": {"message": "Request abc was aborted"}})),
        ("image-abort", httpx.Response(499, json={"message": "Request abc was aborted"})),
        ("image-gateway", httpx.Response(499, json={"message": "client closed request"})),
        ("image-invalid", httpx.Response(400, json={"message": "Request abc was aborted"})),
        ("forced", httpx.ReadError("forced removal")),
        ("malformed", httpx.Response(200, content=b"{")),
        ("fixed-malformed", httpx.Response(200, content=b"{")),
        ("image", httpx.Response(200, json={"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]})),
    ],
)
async def test_genrm_generate_response_and_lease(monkeypatch, case, reply):
    from fastapi import HTTPException

    from relax.backends.sglang.genrm_router import GenRMRoute
    from relax.components.genrm import GenerateRequest, GenRM, _RouteCache

    monkeypatch.setenv("GENRM_ENGINE_RETRY_ATTEMPTS", "2")
    # Use the component directly. Ray Serve owns the async ingress lifecycle.
    judge = object.__new__(GenRM.func_or_class.__mro__[1])
    judge._elastic = case != "fixed-malformed"
    judge._logger_instance = Mock()
    judge._routes = {"judge": _RouteCache()}
    judge.instance_specs = {"judge": {"sampling_config": {}}}
    judge.tokenizers = {"judge": Mock(apply_chat_template=Mock(return_value=[1]))}
    manager = Mock()
    manager.admit_genrm_request.remote = AsyncMock(return_value=EXTRA)
    manager.finish_genrm_request.remote = AsyncMock(return_value=case == "forced")
    manager.get_genrm_route.remote = AsyncMock(
        return_value=GenRMRoute("http://router", "judge", ("http://head",), "test")
    )
    judge.genrm_managers = {"judge": manager}
    content = [{"type": "image_url", "image_url": {}}] if case.startswith("image") else "score"
    request = GenerateRequest(messages=[{"role": "user", "content": content}], route_key="judge")
    engine = Mock(side_effect=[reply])
    async with httpx.AsyncClient(transport=httpx.MockTransport(engine)) as judge._http_client:
        if case == "image":
            assert (await judge.generate(request)).response == "yes"
            assert engine.call_args.args[0].url.path == "/v1/chat/completions"
        elif case.endswith("malformed"):
            with pytest.raises(json.JSONDecodeError):
                await judge.generate(request)
        else:
            with pytest.raises(HTTPException) as error:
                await judge.generate(request)
            if case in {"image-gateway", "image-invalid"}:
                assert error.value.status_code == reply.status_code and not error.value.headers
            else:
                assert error.value.status_code == 503 and error.value.headers["Retry-After"] == "1"
    assert engine.call_count == 1
    if not judge._elastic:
        assert engine.call_args.args[0].url.host == "router"
        manager.admit_genrm_request.remote.assert_not_awaited()
    else:
        manager.get_genrm_route.remote.assert_not_awaited()
        sent = engine.call_args.args[0]
        rid = sent.headers["x-relax-genrm-rid"]
        assert json.loads(sent.content)["rid"] == rid
        manager.admit_genrm_request.remote.assert_awaited_once_with(rid)
        manager.finish_genrm_request.remote.assert_awaited_once_with(
            rid, case in {"malformed", "forced", "image-gateway"}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [asyncio.CancelledError, httpx.PoolTimeout, httpx.ConnectTimeout, httpx.ConnectError, httpx.ReadError]
)
async def test_lease_returns_late_admission_and_fences_only_uncertain_delivery(error):
    manager = Mock()
    pending = asyncio.get_running_loop().create_future()
    manager.admit_genrm_request.remote.return_value = pending
    manager.finish_genrm_request.remote = AsyncMock(return_value=False)

    async def send():
        async with genrm_request_lease(manager) as lease:
            assert error is not asyncio.CancelledError
            lease.dispatched = True
            raise error("injected")

    task = asyncio.create_task(send())
    await asyncio.sleep(0)
    rid = manager.admit_genrm_request.remote.call_args.args[0]
    if error is asyncio.CancelledError:
        task.cancel()
        await asyncio.sleep(0)  # Deliver cancellation to the lease holder.
        await asyncio.sleep(0)  # Let its shielded release start before admission completes.
        manager.finish_genrm_request.remote.assert_not_awaited()
    pending.set_result(EXTRA)
    with pytest.raises(error):
        await asyncio.wait_for(task, 2)
    manager.finish_genrm_request.remote.assert_awaited_once_with(rid, error is httpx.ReadError)


@pytest.mark.asyncio
async def test_genrm_fence_rejects_a_delayed_post_even_after_reopening():
    from fastapi import FastAPI

    from relax.backends.sglang.genrm_fence import GenRMFence

    app = FastAPI()
    fence = GenRMFence(app)
    rids = ["active", "delayed"]

    @app.post("/generate")
    async def handler():
        return await fence.fence(rids)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        result = await client.post("/generate", headers={"x-relax-genrm-rid": "active"})
        assert result.json() == {"sealed": True, "idle": False}
        assert (await client.post("/relax_genrm_fence", json={"rids": rids})).json()["idle"]
        for rid, status in [("active", 409), ("delayed", 409), ("fresh", 200)]:
            assert (await client.post("/generate", headers={"x-relax-genrm-rid": rid})).status_code == status


@pytest.mark.parametrize("loading", [False, True])
def test_close_retires_healthy_sibling_after_failure(pool, loading):
    started = Barrier(2, action=pool.stop_admission, timeout=3)
    retiring = Barrier(2, timeout=2)
    backends = []

    def load(replica, deadline):
        def retire(*args, **kwargs):
            retiring.wait()  # Neither shutdown can finish until both have started.
            if replica.rank == 1:
                raise RuntimeError("retirement failed")

        start(replica, deadline)
        replica.pool.retire_elastic.side_effect = retire
        backends.append(replica.pool)
        if loading:
            replica.endpoint = None
            started.wait()
            pool.poll_scale_out(deadline)

    assert scale(pool, 3, load)["status"] == ("FAILED" if loading else "ACTIVE")
    pool.retry_cleanup()  # A queued maintenance call must also yield to close.
    assert not any(backend.retire_elastic.called for backend in backends)
    with pytest.raises(RuntimeError, match="retirement failed"):
        pool.close(force=True)
    assert all(backend.retire_elastic.call_count == 1 for backend in backends)
    assert pool.describe()["draining_replicas"] == 1 and pool.needs_cleanup()


@pytest.mark.asyncio
async def test_dispose_waits_for_other_managers_and_closes_client():
    from relax.components.genrm import GenRM

    judge = object.__new__(GenRM.func_or_class.__mro__[1])
    failed, healthy = AsyncMock(), AsyncMock()
    cleaned = asyncio.Event()

    async def stalled():
        await asyncio.wait_for(cleaned.wait(), 2)
        raise RuntimeError("lost manager")

    failed.stop_genrm_admission.remote.side_effect = stalled
    failed.shutdown.remote.side_effect = RuntimeError("shutdown failed")
    healthy.shutdown.remote.side_effect = lambda **kwargs: cleaned.set()
    judge.genrm_managers = {"broken": failed, "healthy": healthy}
    judge._http_client = AsyncMock()
    with pytest.raises(RuntimeError, match="lost manager"):
        await judge.dispose_genrm(force=True)
    healthy.stop_genrm_admission.remote.assert_awaited_once_with()
    healthy.shutdown.remote.assert_awaited_once_with(force=True)
    failed.shutdown.remote.assert_awaited_once_with(force=True)
    judge._http_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["active", "blocked", "late", "admission", "shared"])
async def test_scale_wait_with_short_deadline(outcome, monkeypatch):
    from fastapi import HTTPException

    from relax.components.genrm import GenRM, GenRMScaleRequest

    judge = object.__new__(GenRM.func_or_class.__mro__[1])
    manager = AsyncMock()
    judge.genrm_managers = {"judge": manager}
    manager.request_scale.remote.return_value = {"status": "PENDING", "request_id": "op"}

    if outcome in {"late", "shared"}:
        # A loop timer can fire before the monotonic deadline check (e.g. uvloop rounds to ms).
        clock = Mock(return_value=0.0)
        monkeypatch.setitem(judge._scale.__globals__, "time", SimpleNamespace(monotonic=clock))

    if outcome == "shared":

        async def admit(*args):
            clock.return_value = 0.12
            return manager.request_scale.remote.return_value

        manager.request_scale.remote.side_effect = admit

    async def query(*args):
        if outcome == "shared":
            clock.return_value = 0.24
        elif outcome != "active":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if outcome != "late":
                    raise
        return {"status": "ACTIVE"}

    if outcome == "admission":
        manager.request_scale.remote.side_effect = query
    manager.get_scale_status.remote.side_effect = query
    call = judge.scale_out(GenRMScaleRequest(num_replicas=2, timeout_secs=0.2))
    if outcome == "active":
        assert (await call)["status"] == "ACTIVE"
    else:
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(call, 2)
        request_id = None if outcome == "admission" else "op"
        assert error.value.status_code == 504 and error.value.detail == {
            "request_id": request_id,
            "model_name": "judge",
        }
    if outcome == "admission":
        manager.get_scale_status.remote.assert_not_called()
    else:
        manager.get_scale_status.remote.assert_awaited_once_with("out", "op")
