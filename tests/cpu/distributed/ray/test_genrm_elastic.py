# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from relax.distributed.ray.genrm_elastic import GenRMElasticPool
from relax.utils.genrm_client import genrm_request_lease


BASELINE = ("judge-a", 16000)
EXTRA = ("judge-b", 16500)


def start(replica, deadline):
    # Only GPU lifecycle RPCs are mocked. The real pool handles all transitions.
    replica.pool = Mock()
    replica.pool.eviction_requested.return_value = False
    replica.pool.recover_elastic.return_value = False
    replica.endpoint = EXTRA if replica.rank == 1 else ("judge-c", 16510)


@pytest.fixture
def pool():
    return GenRMElasticPool(1, {0: BASELINE})


@pytest.fixture
def expanded(pool):
    _, op = pool.reserve("out", 2, 10)
    pool.execute(op, start)
    assert pool.status("out", op)["status"] == "ACTIVE"
    return pool._extra[1].pool


def admit_extra(pool, rid):
    # Balance each outstanding request on the extra replica with one on the baseline.
    assert pool.admit("fixed-" + rid) == BASELINE
    assert pool.admit(rid) == EXTRA


@pytest.mark.parametrize("shutdown", [False, True])
def test_scale_in_with_inflight_lease(pool, expanded, monkeypatch, shutdown):
    admit_extra(pool, "busy")
    assert pool.reserve("out", 2, 10)[0]["status"] == "NOOP"
    _, op = pool.reserve("in", 1, 10)
    waiting = Event()
    wait_for = pool._condition.wait_for

    def wait(predicate, *, timeout):
        waiting.set()
        return wait_for(predicate, timeout=timeout)

    monkeypatch.setattr(pool._condition, "wait_for", wait)
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(pool.execute, op, start)
        try:
            assert waiting.wait(3)
            assert pool.admit("late") == BASELINE
            assert pool.status("in", op)["status"] == "DRAINING"
            if shutdown:
                pool.stop_admission()
            else:
                pool.finish("busy")
            task.result(timeout=3)
        finally:
            pool.finish("late")
    if shutdown:
        assert pool.status("in", op)["status"] == "FAILED"
        pool.close(force=True)
        assert pool.finish("busy")
        assert expanded.retire_elastic.call_args.kwargs["force"]
    else:
        assert pool.status("in", op)["status"] == "COMPLETED"
        assert pool.reserve("in", 1, 10)[0]["status"] == "NOOP"
    assert pool.describe()["draining_replicas"] == 0


@pytest.mark.parametrize("evicted", [False, True])
def test_shrink_timeout_only_restores_healthy_routes(pool, expanded, evicted):
    admit_extra(pool, "busy")
    _, op = pool.reserve("in", 1, 0)
    expanded.eviction_requested.return_value = evicted
    pool.execute(op, start)
    assert pool.status("in", op)["status"] == "FAILED"
    assert pool.describe()["current_replicas"] == (1 if evicted else 2)
    assert not pool.needs_cleanup()
    expanded.recover_elastic.return_value = True
    pool.finish("busy", uncertain=True)
    pool.retry_cleanup()
    assert expanded.retire_elastic.called == evicted
    assert pool.describe()["current_replicas"] == (1 if evicted else 2)


@pytest.mark.parametrize("keep_partial", [False, True])
@pytest.mark.parametrize("failed_rank", [1, 2], ids=["eviction", "startup-timeout"])
def test_scale_out_partial_success_policy(keep_partial, failed_rank):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep_partial)
    backends = {}
    first_ready = Event()

    def allocate(replica, deadline):
        start(replica, deadline)
        backends[replica.rank] = replica.pool
        if replica.rank == 1:
            first_ready.set()
        if replica.rank == 2:
            assert first_ready.wait(3)
            if failed_rank == 2:
                raise TimeoutError("startup")
            backends[1].eviction_requested.return_value = True

    _, op = pool.reserve("out", 3, 10)
    pool.execute(op, allocate)
    result = pool.status("out", op)
    assert result["status"] == ("PARTIAL" if keep_partial else "FAILED")
    assert result["failed_engines"] == [f"engine_{failed_rank}"]
    assert result["current_replicas"] == (2 if keep_partial else 1)
    assert backends[failed_rank].retire_elastic.called
    assert {i for i, b in backends.items() if not b.retire_elastic.called} == (
        {1, 2} - {failed_rank} if keep_partial else set()
    )


def test_cancel_during_startup_blocks_new_scale_until_cleanup(pool):
    _, op = pool.reserve("out", 2, 10)

    def allocate(replica, deadline):
        start(replica, deadline)
        assert pool.admit("early") == BASELINE
        assert pool.reserve("out", 2, 10)[0]["request_id"] == op
        assert pool.cancel_scale_out(op)["status"] == "REMOVING"
        replica.pool.retire_elastic.side_effect = [TimeoutError(), None]

    pool.execute(op, allocate)
    assert pool.status("out", op)["status"] == "REMOVING"
    assert pool.reserve("out", 3, 10)[0]["status"] == "CONFLICT"
    assert pool.admit("during-cancel") == BASELINE
    pool.retry_cleanup()
    assert pool.status("out", op)["status"] == "CANCELLED"
    assert pool.reserve("out", 2, 10)[1] is not None


@pytest.mark.parametrize("before_reserve", [True, False])
def test_force_shrink_includes_quarantined_replicas(pool, expanded, before_reserve):
    admit_extra(pool, "lost")
    admit_extra(pool, "busy")
    if before_reserve:
        pool.finish("lost", uncertain=True)
    _, op = pool.reserve("in", 1, 10, force=True)
    assert op
    if not before_reserve:
        pool.finish("lost", uncertain=True)
    pool.execute(op, start)
    assert pool.status("in", op)["removed_engines"] == ["engine_1"]
    assert pool.finish("busy") and expanded.retire_elastic.call_args.kwargs["force"]
    assert pool.describe()["draining_replicas"] == 0


def test_force_shrink_targets_only_the_selected_replica(pool, expanded):
    _, op = pool.reserve("out", 3, 10)
    pool.execute(op, start)
    urls = ("http://judge-b:16500", "judge-a:16000")
    preview, launch = pool.reserve("in", 0, 10, engine_urls=urls, force=True, dry_run=True)
    assert launch is None and preview["selected_engines"] == ["engine_1"]
    admitted = {pool.admit(rid): rid for rid in ("a", "b", "c")}
    _, op = pool.reserve("in", 0, 10, engine_urls=urls, force=True)
    pool.execute(op, start)
    assert pool.status("in", op)["removed_engines"] == ["engine_1"]
    assert expanded.retire_elastic.call_args.kwargs["force"]
    assert pool.finish(admitted[EXTRA], uncertain=True)
    assert not pool.finish(admitted[("judge-c", 16510)])
    pool.finish(admitted[BASELINE])
    assert {pool.admit("after-one"), pool.admit("after-two")} == {BASELINE, ("judge-c", 16510)}


def test_failed_scale_in_retains_ownership_until_forced_release(pool, expanded):
    _, op = pool.reserve("out", 3, 10)
    pool.execute(op, start)
    expanded.retire_elastic.side_effect = [TimeoutError(), None]
    _, op = pool.reserve("in", 1, 10)
    pool.execute(op, start)
    result = pool.status("in", op)
    assert result["status"] == "FAILED"
    assert result["removed_engines"] == ["engine_2"] and result["failed_engines"] == ["engine_1"]
    assert pool.needs_cleanup()
    _, retry = pool.reserve("in", 0, 10, engine_urls=("judge-b:16500",), force=True)
    pool.execute(retry, start)
    assert expanded.retire_elastic.call_args.kwargs["force"]
    assert pool.describe()["draining_replicas"] == 0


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
async def test_transport_fences_only_uncertain_delivery(pool, expanded, error):
    from relax.engine.rollout.partial_genrm import PartialGenRM

    assert pool.admit("fixed") == BASELINE
    pool.finish("fixed")
    manager = SimpleNamespace(
        admit_genrm_request=SimpleNamespace(remote=AsyncMock(side_effect=pool.admit)),
        finish_genrm_request=SimpleNamespace(
            remote=AsyncMock(side_effect=lambda rid, uncertain: pool.finish(rid, uncertain=uncertain))
        ),
    )

    def disconnect(request):
        assert (request.url.host, request.url.port) == EXTRA
        assert json.loads(request.content)["rid"] == request.headers["x-relax-genrm-rid"]
        raise error("lost connection", request=request)

    judge = PartialGenRM(SimpleNamespace(genrm_elastic=True), SimpleNamespace(abort_event=asyncio.Event()))
    judge.managers["judge"] = manager
    async with httpx.AsyncClient(transport=httpx.MockTransport(disconnect)) as client:
        judge._client = client
        with pytest.raises(error):
            await judge._score("judge", {"input_ids": [1]})
    assert pool.describe()["active_requests"] == 0
    pool.retry_cleanup()
    if error is httpx.ReadError:
        assert expanded.retire_elastic.call_args.kwargs["fence"]
        assert pool.describe()["current_replicas"] == 1
    else:
        assert pool.describe()["current_replicas"] == 2
        expanded.recover_elastic.assert_not_called()


@pytest.mark.asyncio
async def test_cancellation_while_admission_pending_releases_the_late_lease():
    sent, admit, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    admitted = set()

    async def reserve(request_id: str):
        sent.set()
        await admit.wait()
        admitted.add(request_id)
        return EXTRA

    async def finish(request_id: str, uncertain: bool):
        assert not uncertain
        admitted.remove(request_id)
        finished.set()

    manager = SimpleNamespace(
        admit_genrm_request=SimpleNamespace(remote=AsyncMock(side_effect=reserve)),
        finish_genrm_request=SimpleNamespace(remote=AsyncMock(side_effect=finish)),
    )

    async def serve_request():
        async with genrm_request_lease(manager):
            pytest.fail("A cancelled request must not dispatch HTTP")

    task = asyncio.create_task(serve_request())
    await asyncio.wait_for(sent.wait(), timeout=2)
    task.cancel()
    admit.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    await asyncio.wait_for(finished.wait(), timeout=2)
    assert not admitted


def test_recovery_seals_all_failed_requests_after_last_lease(pool, expanded):
    expanded.recover_elastic.return_value = True
    for key in ("first", "second", "last"):
        admit_extra(pool, key)
    pool.finish("first", uncertain=True)
    pool.finish("second", uncertain=True)
    pool.retry_cleanup()
    expanded.recover_elastic.assert_not_called()
    assert pool.describe()["current_replicas"] == 1
    pool.finish("last")
    pool.retry_cleanup()
    assert set(expanded.recover_elastic.call_args.args[0]) == {"first", "second"}
    expanded.retire_elastic.assert_not_called()
    assert pool.admit("back") == EXTRA


def test_shutdown_during_probe_prevents_reopening(pool, expanded):
    admit_extra(pool, "lost")
    pool.finish("lost", uncertain=True)

    def probe(ids, deadline):
        pool.stop_admission()
        return True

    expanded.recover_elastic.side_effect = probe
    pool.retry_cleanup()
    assert pool.describe()["current_replicas"] == 1
    assert expanded.retire_elastic.call_args.kwargs["fence"]


@pytest.mark.parametrize("before_reserve", [True, False])
def test_recovery_respects_shrink_target(pool, expanded, before_reserve):
    expanded.recover_elastic.return_value = True
    admit_extra(pool, "lost")
    if not before_reserve:
        _, op = pool.reserve("in", 1, 30)
    pool.finish("lost", uncertain=True)
    if before_reserve:
        assert pool.reserve("in", 1, 30)[0]["status"] == "NOOP"
    else:
        pool.execute(op, start)
    pool.retry_cleanup()
    assert pool.describe()["current_replicas"] == 1 and expanded.retire_elastic.called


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

    _, op = pool.reserve("out", target, 30)
    pool.execute(op, allocate)
    if phase == "after":
        pool.finish("busy")
    pool.retry_cleanup()
    result = pool.status("out", op)
    assert result["status"] == "ACTIVE" and not result["failed_engines"]
    assert attempted == {"before": [], "last": [2, 3]}.get(phase, [2])
    assert started == ([2] if target == 3 or phase == "after" else [])
    assert pool.describe()["current_replicas"] == target
    assert pool.describe()["draining_replicas"] == 0


@pytest.mark.asyncio
async def test_genrm_fence_rejects_a_delayed_post_even_after_reopening():
    from fastapi import FastAPI

    from relax.backends.sglang.genrm_fence import GenRMFence

    app = FastAPI()
    GenRMFence(app)
    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    @app.post("/generate")
    async def handler():
        seen.append(True)
        entered.set()
        await release.wait()
        return {"text": "ok"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        requests = {"rids": ["before", "after"]}
        f = asyncio.create_task(c.post("/generate", headers={"x-relax-genrm-rid": "before"}))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            result = await c.post("/relax_genrm_fence", json=requests)
            assert result.json() == {"sealed": True, "idle": False}
        finally:
            release.set()
            await f
        assert (await c.post("/relax_genrm_fence", json=requests)).json()["idle"]
        assert (await c.post("/generate", headers={"x-relax-genrm-rid": "fresh"})).status_code == 200
        for rid in requests["rids"]:
            assert (await c.post("/generate", headers={"x-relax-genrm-rid": rid})).status_code == 409
        assert len(seen) == 2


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


@pytest.mark.parametrize(
    ("elastic_config", "expected_width", "expected_memory_fraction"),
    [
        (None, 4, 0.35),
        ({"num_gpus_per_engine": 2, "engine_config": {"mem_fraction_static": 0.8, "attn_dp_size": 2}}, 2, 0.8),
    ],
    ids=["inherit-fixed-spec", "elastic-spec"],
)
def test_genrm_scale_out_uses_same_width_for_placement_and_engine(
    monkeypatch, pool, elastic_config, expected_width, expected_memory_fraction
):
    from relax.backends.sglang.sglang_engine import _compute_genrm_server_args
    from relax.distributed.ray import genrm as genrm_module
    from relax.distributed.ray.genrm import GenRMManager
    from relax.distributed.ray.genrm_elastic import ElasticReplica
    from relax.distributed.ray.placement_group import create_genrm_managers
    from relax.utils.arguments import _resolve_genrm_instances

    args = SimpleNamespace(
        genrm_instances=None,
        genrm_model_path="/judge",
        hf_checkpoint="/policy",
        debug_train_only=False,
        rollout_engine_init_timeout=60,
        genrm_elastic=True,
        genrm_num_gpus=4,
        genrm_num_gpus_per_engine=4,
        genrm_engine_config={"base_gpu_id": 0, "mem_fraction_static": 0.35, "context_length": 16384},
        genrm_sampling_config=None,
        genrm_elastic_config=elastic_config,
        num_gpus_per_node=8,
        enable_affinity=False,
        offload_rollout=False,
        enable_mtp_training=False,
        use_rollout_routing_replay=False,
        fp16=False,
        seed=42,
    )
    args._genrm_instances_resolved = _resolve_genrm_instances(args)
    monkeypatch.setattr(genrm_module, "GenRMManager", Mock())
    create_genrm_managers(args, "fixed-pg")
    manager = object.__new__(GenRMManager.__ray_metadata__.modified_class)
    manager.args = genrm_module.GenRMManager.options.return_value.remote.call_args.args[0]
    manager.port_window_index = 0
    manager._elastic = pool

    # The new PG occupies different GPUs from the fixed engine.
    allocate = Mock(return_value=("extra-pg", list(range(expected_width)), list(range(4, 4 + expected_width))))
    endpoint = ("localhost", 16500)
    monkeypatch.setattr(genrm_module, "allocate_replica", allocate)
    monkeypatch.setattr(genrm_module._GenRMEnginePool, "start_elastic", Mock())
    monkeypatch.setattr(genrm_module._GenRMEnginePool, "get_engine_hosts_ports", Mock(return_value=[endpoint]))
    replica = ElasticReplica(rank=1)
    manager._bring_up_elastic(replica, deadline=10.0)

    engine_args = replica.pool.args
    pg, _, index = replica.pool._resolve_placement(0)
    server_args, _ = _compute_genrm_server_args(engine_args, 0, None, 16501, *endpoint, base_gpu_id=pg[2][index])
    assert server_args["base_gpu_id"] == 4
    assert server_args["attn_dp_size"] == (2 if elastic_config else 1)
    assert allocate.call_args.args[1] == engine_args.genrm_num_gpus == server_args["tp_size"] == expected_width
    assert server_args["mem_fraction_static"] == expected_memory_fraction
    assert server_args["context_length"] == 16384
    assert manager.args.genrm_num_gpus_per_engine == 4
    assert manager.args.genrm_engine_config == {"base_gpu_id": 0, "mem_fraction_static": 0.35, "context_length": 16384}


@pytest.mark.parametrize("idle,healthy", [(True, True), (True, False), (False, True)])
def test_recovery_requires_http_drain_and_healthy_generation(idle, healthy):
    from relax.backends.sglang.sglang_engine import GenRMEngine

    engine = GenRMEngine.__new__(GenRMEngine)
    engine.requires_elastic_retirement = Mock(return_value=False)
    engine.elastic_server_alive = Mock(return_value=True)
    engine._make_request = Mock(side_effect=[{"sealed": True}, {"sealed": True, "idle": idle}])
    engine.pause_generation = Mock()
    engine.flush_cache = Mock()
    engine.continue_generation = Mock()
    engine.health_generate = Mock(return_value=healthy)
    assert engine.recover_elastic(["lost"], timeout=10) == (idle and healthy)
    assert engine.pause_generation.called and engine.flush_cache.called
    assert engine.continue_generation.called == engine.health_generate.called == idle


def test_new_replica_absorbs_backlog_then_balances_outstanding_requests():
    pool = GenRMElasticPool(1, {0: BASELINE})
    for rid in ("b0", "b1", "b2"):
        assert pool.admit(rid) == BASELINE

    _, expand_id = pool.reserve("out", 2, 10)
    pool.execute(expand_id, start)
    for rid in ("e0", "e1", "e2"):
        assert pool.admit(rid) == EXTRA

    # Finishing a request twice must free exactly one slot.
    pool.finish("b0")
    pool.finish("b0")
    assert pool.admit("b3") == BASELINE
    assert pool.admit("e3") == EXTRA
    pool.finish("e0")
    pool.finish("e1")
    assert pool.admit("e4") == EXTRA
    assert pool.admit("b4", with_rank=True) == (*BASELINE, 0)


@pytest.mark.parametrize("fail_once", [False, True])
def test_failed_start_releases_placement_while_sibling_waits(monkeypatch, fail_once):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    _, op = pool.reserve("out", 3, 10)
    released = Event()
    attempts = 0

    def remove(pg):
        nonlocal attempts
        attempts += 1
        if fail_once and attempts == 1:
            raise TimeoutError("Placement removal timed out")
        released.set()

    monkeypatch.setattr("ray.util.remove_placement_group", remove)
    monkeypatch.setattr("ray.util.placement_group_table", lambda pg: {"state": "REMOVED"})

    def allocate(replica, deadline):
        if replica.rank == 1:
            replica.pg = object()
            raise RuntimeError("Model load failed after placement")
        until = time.monotonic() + 3
        while not released.wait(0.01):
            pool.poll_scale_out(deadline)
            if time.monotonic() >= until:
                raise TimeoutError("The first placement still owns the only GPU block")
        start(replica, deadline)

    pool.execute(op, allocate)
    result = pool.status("out", op)
    assert result["status"] == "PARTIAL"
    assert result["failed_engines"] == ["engine_1"]
    assert result["engine_ids"] == ["engine_2"]
    assert attempts == 1 + int(fail_once)
    assert pool.describe()["draining_replicas"] == 0


@pytest.mark.parametrize("keep_partial", [False, True])
def test_parallel_expansion_exposes_first_ready_replica_only_for_partial_success(keep_partial):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep_partial)
    _, op = pool.reserve("out", 3, 10)
    blocked, second, release = Event(), Event(), Event()
    slots = {}

    def allocate(replica, deadline):
        slots[replica.rank] = replica.startup_slot
        if replica.rank == 1:
            blocked.set()
            assert release.wait(5)
        else:
            assert blocked.wait(3)
            second.set()
        start(replica, deadline)
        replica.endpoint = ("judge-b", 16500 + replica.rank)

    with ThreadPoolExecutor(1) as executor:
        work = executor.submit(pool.execute, op, allocate)
        try:
            assert second.wait(2), "replica 2 should start before replica 1 finishes"
            assert set(slots.values()) == {0, 1}
            if keep_partial:
                with pool._condition:
                    assert pool._condition.wait_for(lambda: pool.describe()["current_replicas"] == 2, timeout=2)
            assert pool.admit("one") == BASELINE
            assert pool.admit("two") == (("judge-b", 16502) if keep_partial else BASELINE)
        finally:
            release.set()
        work.result(timeout=4)
    assert pool.status("out", op)["status"] == "ACTIVE"
    assert pool.describe()["current_replicas"] == 3


def test_cancel_with_early_publication_drains_only_after_last_lease():
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    _, op = pool.reserve("out", 3, 10)
    early = Mock()
    early.eviction_requested.return_value = False
    release = Event()

    def allocate(replica, deadline):
        if replica.rank == 2:
            assert release.wait(5)
        start(replica, deadline)
        if replica.rank == 1:
            replica.pool = early
        replica.endpoint = ("judge-b", 16500 + replica.rank)

    with ThreadPoolExecutor(1) as executor:
        work = executor.submit(pool.execute, op, allocate)
        try:
            with pool._condition:
                assert pool._condition.wait_for(lambda: pool.describe()["current_replicas"] == 2, timeout=2)
            assert pool.admit("baseline") == BASELINE
            assert pool.admit("busy", with_rank=True) == ("judge-b", 16501, 1)
            pool.cancel_scale_out(op)
            assert pool.describe()["current_replicas"] == 1
        finally:
            release.set()
        work.result(timeout=4)
    assert pool.status("out", op)["status"] == "REMOVING"
    early.retire_elastic.assert_not_called()
    pool.finish("busy", uncertain=True)
    pool.retry_cleanup()
    assert early.retire_elastic.call_args.kwargs["fence"]
    assert pool.status("out", op)["status"] == "CANCELLED"
    assert pool.describe()["current_replicas"] == 1


@pytest.mark.parametrize(
    ("placement_s", "startup_s", "expected"),
    [(921, 400, "ACTIVE"), (1201, 0, "FAILED"), (921, 1201, "FAILED")],
)
def test_scale_out_bounds_placement_and_startup_separately(monkeypatch, placement_s, startup_s, expected):
    from relax.distributed.ray import genrm as genrm_module
    from relax.distributed.ray.genrm_elastic import remaining

    manager = object.__new__(genrm_module.GenRMManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(
        genrm_elastic_config={"num_gpus_per_engine": 4, "engine_config": {}}, num_gpus_per_node=8
    )
    manager.port_window_index = 0
    pool = manager._elastic = GenRMElasticPool(1, {0: ("baseline", 16000)})
    _, request_id = pool.reserve("out", 2, 1200)
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now)

    def allocate(*args):
        nonlocal now
        now += placement_s
        return object()

    def start(deadline):
        nonlocal now
        now += startup_s
        remaining(deadline)

    engine = Mock()
    engine.start_elastic.side_effect = start
    engine.eviction_requested.return_value = False
    engine.get_engine_hosts_ports.return_value = [("extra", 16500)]
    monkeypatch.setattr(genrm_module, "allocate_replica", allocate)
    monkeypatch.setattr(genrm_module, "_GenRMEnginePool", Mock(return_value=engine))
    pool.execute(request_id, manager._bring_up_elastic)
    result = pool.status("out", request_id)
    assert result["status"] == expected
    assert result["current_replicas"] == (2 if expected == "ACTIVE" else 1)
    if placement_s > 1200:
        engine.start_elastic.assert_not_called()
    elif expected == "FAILED":
        engine.retire_elastic.assert_called_once()


@pytest.mark.parametrize(("devices", "width"), [(8, 4), (16, 1)])
def test_parallel_genrm_replicas_probe_disjoint_ports_on_one_node(devices, width):
    from relax.distributed.ray import genrm as genrm_module

    args = SimpleNamespace(
        num_gpus_per_node=devices,
        genrm_num_gpus=width,
        genrm_num_gpus_per_engine=width,
        genrm_engine_config={"dp_size": 1},
        sglang_dp_size=1,
    )
    windows = []

    def probe(start_port=None, consecutive=1, max_port=None):
        if start_port is not None:
            assert start_port + consecutive - 1 <= max_port
            windows.append((start_port, max_port))
        return "host", start_port

    engine = SimpleNamespace(_get_current_node_ip_and_free_port=SimpleNamespace(remote=probe))

    def allocate(slot):
        first_gpu = slot * width
        windows.clear()
        pool = object.__new__(genrm_module._GenRMEnginePool)
        pool.args, pool.port_window_index = args, 0
        pool._elastic_replica = pool._ports_split = True
        pool._startup_slot = slot
        pool.pg = (object(), list(range(width)), list(range(first_gpu, first_gpu + width)))
        pool._wait_for_startup = lambda ref, timeout: ref
        pool._allocate_engine_addr_and_ports(new_engines=[(0, engine)])
        return min(start for start, _ in windows), max(stop for _, stop in windows)

    low, high = allocate(0), allocate(1)
    assert 16500 <= low[0] < low[1] < high[0] < high[1] < 17000


@pytest.mark.parametrize("keep_partial", [False, True])
def test_unplaced_ranks_timeout_after_both_startup_slots_run_late(monkeypatch, keep_partial):
    from threading import Barrier

    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep_partial)
    _, op = pool.reserve("out", 4, 20)
    clock = pool._active.started_at
    monkeypatch.setattr("relax.distributed.ray.genrm_elastic.time", SimpleNamespace(monotonic=lambda: clock))
    placed = Barrier(2)
    backends = {}

    def load(replica, deadline):
        nonlocal clock
        start(replica, deadline)
        backends[replica.rank] = replica.pool
        placed.wait(timeout=3)
        clock = deadline + 1

    pool.execute(op, load)
    result = pool.status("out", op)
    assert set(backends) == {1, 2}
    assert result["status"] == ("PARTIAL" if keep_partial else "FAILED")
    assert result["failed_engines"] == ["engine_3"]
    assert result["failure_categories"] == ["PROVISION_TIMEOUT"]
    assert pool.describe()["current_replicas"] == (3 if keep_partial else 1)
    assert all(b.retire_elastic.call_count == int(not keep_partial) for b in backends.values())


def test_partial_failure_preserves_early_replica_until_last_lease_drains():
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    _, op = pool.reserve("out", 3, 10)

    def load(replica, deadline):
        if replica.rank == 1:
            start(replica, deadline)
            replica.pool.recover_elastic.return_value = True
            return
        with pool._condition:
            if not pool._condition.wait_for(lambda: 1 in pool._extra, timeout=3):
                raise TimeoutError
        admit_extra(pool, "held")
        admit_extra(pool, "lost")
        pool.finish("lost", uncertain=True)
        raise RuntimeError("sibling failed")

    pool.execute(op, load)
    assert pool.status("out", op)["failed_engines"] == ["engine_2"]
    assert pool.describe()["draining_replicas"] == 1
    pool.finish("held")
    pool.retry_cleanup()
    assert pool.describe()["current_replicas"] == 2
    assert pool._extra[1].endpoint == EXTRA


def test_partial_publication_does_not_wait_for_failed_sibling_cleanup():
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=True)
    _, op = pool.reserve("out", 3, 10)
    cleaning, release = Event(), Event()

    def retire(*args, **kwargs):
        cleaning.set()
        release.wait(6)

    def load(replica, deadline):
        start(replica, deadline)
        if replica.rank == 1:
            replica.pool.retire_elastic.side_effect = retire
            raise RuntimeError("load failed")
        assert cleaning.wait(3)

    with ThreadPoolExecutor(max_workers=1) as executor:
        work = executor.submit(pool.execute, op, load)
        try:
            with pool._condition:
                assert pool._condition.wait_for(lambda: 2 in pool._extra, timeout=3)
            assert cleaning.is_set() and not work.done()
        finally:
            release.set()
        work.result(timeout=3)
    assert pool.status("out", op)["status"] == "PARTIAL"
