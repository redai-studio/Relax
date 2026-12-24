# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import time
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from relax.distributed.ray.genrm_elastic import GenRMElasticPool
from relax.utils.genrm_client import genrm_request_lease


BASELINE = ("judge-a", 16000)
EXTRA = ("judge-b", 16500)


def start(replica, deadline):
    replica.pool = Mock()
    replica.pool.eviction_requested.return_value = False
    replica.pool.recover_elastic.return_value = False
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
    if phase == "before":
        pool.finish("busy")

    def allocate(replica, deadline):
        attempted.append(replica.rank)
        if phase == "during" or (phase == "last" and replica.rank == 3):
            pool.finish("busy")
            pool.poll_scale_out(deadline)
        if replica.rank > 2:
            raise TimeoutError("no more GPUs")
        start(replica, deadline)
        started.append(replica.rank)

    result = scale(pool, target, allocate)
    if phase == "after":
        pool.finish("busy")
    pool.retry_cleanup()
    assert result["status"] == "ACTIVE" and not result["failed_engines"]
    assert attempted == {"before": [], "last": [2, 3]}.get(phase, [2])
    assert started == ([2] if target == 3 or phase == "after" else [])
    assert pool.describe()["current_replicas"] == target
    assert pool.describe()["draining_replicas"] == 0


@pytest.mark.parametrize("cancel", [False, True])
def test_partial_start_keeps_leases_until_cleanup(cancel):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    _, op = pool.reserve("out", 3, 10)
    early = None

    def load(replica, deadline):
        nonlocal early
        if replica.rank == 1:
            start(replica, deadline)
            early = replica.pool
            early.recover_elastic.return_value = True
            return
        with pool._condition:
            assert pool._condition.wait_for(lambda: 1 in pool._extra, timeout=3)
        admit_extra(pool, "held")
        admit_extra(pool, "lost")
        pool.finish("lost", uncertain=True)
        if cancel:
            pool.cancel_scale_out(op)
        raise RuntimeError("sibling failed")

    pool.execute(op, load)
    assert pool.describe()["draining_replicas"] == 1
    early.retire_elastic.assert_not_called()
    if cancel:
        assert pool.status("out", op)["status"] == "REMOVING"
        assert pool.reserve("out", 2, 10)[0]["status"] == "CONFLICT"
    else:
        assert pool.status("out", op)["failed_engines"] == ["engine_2"]
    pool.finish("held")
    pool.retry_cleanup()
    if cancel:
        assert pool.status("out", op)["status"] == "CANCELLED"
        assert early.retire_elastic.call_args.kwargs["fence"]
    else:
        assert pool.admit("back") == EXTRA


@pytest.mark.parametrize("keep_partial", [False, True])
def test_unplaced_ranks_timeout_after_both_startup_slots_run_late(monkeypatch, keep_partial):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep_partial)
    clock = Mock(monotonic=Mock(return_value=10))
    monkeypatch.setattr("relax.distributed.ray.genrm_elastic.time", clock)
    placed, slots = Barrier(2), {}

    def load(replica, deadline):
        start(replica, deadline)
        slots[replica.startup_slot] = replica.pool
        placed.wait(timeout=3)
        clock.monotonic.return_value = deadline + 1

    result = scale(pool, 4, load)
    assert set(slots) == {0, 1}
    assert result["status"] == ("PARTIAL" if keep_partial else "FAILED")
    assert result["failed_engines"] == ["engine_3"]
    assert result["failure_categories"] == ["PROVISION_TIMEOUT"]
    assert result["current_replicas"] == (3 if keep_partial else 1)
    assert all(b.retire_elastic.call_count == int(not keep_partial) for b in slots.values())


@pytest.mark.parametrize("fail_once", [False, True])
def test_failed_start_releases_placement_while_sibling_waits(monkeypatch, fail_once):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    released = Event()
    remove = Mock(side_effect=[TimeoutError(), None] if fail_once else [None])
    monkeypatch.setattr("ray.util.remove_placement_group", remove)

    def removed(pg):
        released.set()
        return {"state": "REMOVED"}

    monkeypatch.setattr("ray.util.placement_group_table", removed)

    def load(replica, deadline):
        if replica.rank == 1:
            replica.pg = object()
            raise RuntimeError("load failed")
        while not released.wait(0.01):
            assert time.monotonic() < deadline
            pool.poll_scale_out(deadline)
        start(replica, deadline)

    result = scale(pool, 3, load, timeout=3)
    assert result["status"] == "PARTIAL" and result["engine_ids"] == ["engine_2"]
    assert remove.call_count == 1 + int(fail_once)
    assert not pool.needs_cleanup()


def test_partial_publication_does_not_wait_for_failed_sibling_cleanup():
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    cleaning, published = Event(), Event()

    def retire(*args, **kwargs):
        with pool._condition:
            cleaning.set()
            if pool._condition.wait_for(lambda: 2 in pool._extra, timeout=3):
                published.set()

    def load(replica, deadline):
        start(replica, deadline)
        if replica.rank == 1:
            replica.pool.retire_elastic.side_effect = retire
            raise RuntimeError("load failed")
        assert cleaning.wait(3)

    assert scale(pool, 3, load)["status"] == "PARTIAL"
    assert published.is_set()


@pytest.mark.parametrize(
    ("placement_s", "startup_s", "expected"),
    [(921, 400, "ACTIVE"), (1201, 0, "FAILED"), (921, 1201, "FAILED")],
)
def test_scale_out_bounds_placement_and_startup_separately(monkeypatch, pool, placement_s, startup_s, expected):
    from relax.distributed.ray import genrm as genrm_module
    from relax.distributed.ray.genrm_elastic import remaining

    manager = object.__new__(genrm_module.GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(
        genrm_elastic_config={"num_gpus_per_engine": 4, "engine_config": {}}, num_gpus_per_node=8
    )
    manager.port_window_index = 0
    manager._elastic = pool
    _, op = pool.reserve("out", 2, 1200)
    clock = Mock(return_value=pool._active.started_at)
    monkeypatch.setattr(time, "monotonic", clock)

    def allocate(*args):
        clock.return_value += placement_s
        return object()

    def start(deadline):
        clock.return_value += startup_s
        remaining(deadline)

    engine = Mock()
    engine.start_elastic.side_effect = start
    engine.eviction_requested.return_value = False
    engine.get_engine_hosts_ports.return_value = [EXTRA]
    monkeypatch.setattr(genrm_module, "allocate_replica", allocate)
    monkeypatch.setattr(genrm_module, "_GenRMEnginePool", Mock(return_value=engine))
    pool.execute(op, manager._bring_up_elastic)
    result = pool.status("out", op)
    assert result["status"] == expected
    assert engine.start_elastic.called == (placement_s <= 1200)
    assert engine.retire_elastic.called == (placement_s <= 1200 and startup_s > 1200)


@pytest.mark.parametrize("devices,width", [(8, 4), (16, 1)])
def test_parallel_genrm_replicas_probe_disjoint_ports_on_one_node(devices, width):
    from relax.distributed.ray.genrm import _allocate_genrm_engine_addr_and_ports

    args = SimpleNamespace(num_gpus_per_node=devices, genrm_num_gpus=width, genrm_num_gpus_per_engine=width)
    windows = []

    def probe(start_port=None, consecutive=1, max_port=None):
        if start_port is not None:
            assert start_port + consecutive - 1 <= max_port
            windows.append((start_port, max_port))
        return "host", start_port

    engine = Mock()
    engine._get_current_node_ip_and_free_port.remote = probe

    def allocate(slot):
        windows.clear()
        _allocate_genrm_engine_addr_and_ports(
            args=args,
            new_engines=[(0, engine)],
            port_partition=1,
            startup_slot=slot,
            wait_for_startup=lambda ref, timeout: ref,
        )
        return min(start for start, _ in windows), max(end for _, end in windows)

    low, high = allocate(0), allocate(1)
    assert 16500 <= low[0] < low[1] < high[0] < high[1] < 17000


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
        ("forced", httpx.ReadError("forced removal")),
        ("malformed", httpx.Response(200, content=b"{")),
        ("fixed-malformed", httpx.Response(200, content=b"{")),
        ("image", httpx.Response(200, json={"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]})),
    ],
)
async def test_genrm_generate_response_and_lease(monkeypatch, case, reply):
    from fastapi import HTTPException

    from relax.components.genrm import GenerateRequest, GenRM

    monkeypatch.setenv("GENRM_ENGINE_RETRY_ATTEMPTS", "2")
    # Use the component directly. Ray Serve owns the async ingress lifecycle.
    judge = object.__new__(GenRM.func_or_class.__mro__[1])
    judge._elastic = case != "fixed-malformed"
    judge._logger_instance = Mock()
    judge._pick_engine = Mock(return_value=("judge", 0, *EXTRA))
    judge.instance_specs = {"judge": {"sampling_config": {}}}
    judge.tokenizers = {"judge": Mock(apply_chat_template=Mock(return_value=[1]))}
    manager = Mock()
    manager.admit_genrm_request.remote = AsyncMock(return_value=EXTRA)
    manager.finish_genrm_request.remote = AsyncMock(return_value=case == "forced")
    judge.genrm_managers = {"judge": manager}
    content = [{"type": "image_url", "image_url": {}}] if case == "image" else "score"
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
            assert error.value.status_code == 503 and error.value.headers["Retry-After"] == "1"
    assert engine.call_count == 1
    if judge._elastic:
        sent = engine.call_args.args[0]
        rid = sent.headers["x-relax-genrm-rid"]
        assert json.loads(sent.content)["rid"] == rid
        manager.admit_genrm_request.remote.assert_awaited_once_with(rid)
        manager.finish_genrm_request.remote.assert_awaited_once_with(rid, case in {"malformed", "forced"})


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [httpx.PoolTimeout, httpx.ConnectTimeout, httpx.ConnectError, httpx.ReadError])
async def test_transport_fences_only_uncertain_delivery(error):
    manager = Mock()
    manager.admit_genrm_request.remote = AsyncMock(return_value=EXTRA)
    manager.finish_genrm_request.remote = AsyncMock(return_value=False)
    with pytest.raises(error):
        async with genrm_request_lease(manager) as lease:
            lease.dispatched = True
            raise error("lost connection")
    manager.finish_genrm_request.remote.assert_awaited_once_with(lease.request_id, error is httpx.ReadError)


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


@pytest.mark.parametrize("idle,healthy", [(True, True), (True, False), (False, True)])
def test_recovery_requires_http_drain_and_healthy_generation(idle, healthy, monkeypatch):
    from relax.backends.sglang.sglang_engine import GenRMEngine

    engine = GenRMEngine.__new__(GenRMEngine)
    engine.requires_elastic_retirement = Mock(return_value=False)
    engine.elastic_server_alive = Mock(return_value=True)
    engine._make_request = Mock(side_effect=[{"sealed": True}, {"sealed": True, "idle": idle}])
    clock = Mock(return_value=0)
    monkeypatch.setattr(time, "monotonic", clock)
    engine.pause_generation = Mock(side_effect=lambda **kwargs: setattr(clock, "return_value", 3))
    engine.flush_cache = Mock()
    engine.continue_generation = Mock()
    engine.health_generate = Mock(return_value=healthy)
    assert engine.recover_elastic(["lost"], timeout=10) == (idle and healthy)
    engine.flush_cache.assert_called_once_with(timeout_s=7)
    assert engine.continue_generation.called == engine.health_generate.called == idle
