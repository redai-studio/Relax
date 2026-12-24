# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from relax.engine.rollout import partial_genrm
from relax.engine.rollout.replica_metrics import ReplicaMetrics
from relax.utils import genrm_metrics as metrics
from relax.utils.types import Sample


def test_tail_uses_only_delivered_samples_but_pressure_includes_filtered_work(monkeypatch):
    clock = 100
    monkeypatch.setattr(metrics, "monotonic", lambda: clock)
    first, second, skipped, dropped = [Sample(index=i) for i in range(4)]
    with metrics.collect_step() as step:

        def score(sample, begin, end, queues):
            nonlocal clock
            clock = begin
            with metrics.observe_reward(sample, resumed=False):
                metrics.record_client_wait(1)
                for queue in queues:
                    request = metrics.begin_request("http://judge")
                    clock += 1
                    request.finish({"meta_info": {"queue_time": queue}})
                clock = end

        score(first, 101, 108, [1, 2])
        score(second, 103, 109, [5])
        score(skipped, 106, 106, [])  # format check
        score(dropped, 111, 115, [None])
        result = step.metrics([first, second, skipped])
    assert result["perf/rollout_finish_time"] == 6
    assert result["perf/genrm_finish_time"] == 9
    assert result["perf/genrm_tail_time"] == 3
    assert result["perf/genrm_pending_time"] == 12
    assert result["perf/genrm_pending_samples/max"] == 2
    assert result["perf/genrm_client_wait/p95"] == 1
    assert result["perf/genrm_queue_time/p95"] == pytest.approx(4.9)
    assert result["perf/genrm_queue_time/coverage"] == pytest.approx(2 / 3)
    assert result["perf/genrm_calls/sum"] == result["perf/genrm_attempts/sum"] == 4
    assert result["perf/genrm_time/sum"] == 4
    assert metrics.current_step.get() is None


def test_pending_includes_interrupted_waiter_but_excludes_cleanup(monkeypatch):
    clock = 0
    monkeypatch.setattr(metrics, "monotonic", lambda: clock)
    with metrics.collect_step() as step:
        with pytest.raises(asyncio.CancelledError), metrics.observe_reward(Sample(index=1), resumed=True):
            step.cutoff = 7
            clock = 11
            raise asyncio.CancelledError
        for queue in (None, -1, float("nan"), 0, 1):
            step.record_policy({"queue_time": queue})
        result = step.metrics([])
    assert result["perf/genrm_pending_samples/max"] == 1
    assert result["perf/genrm_pending_time"] == 7
    assert result["perf/genrm_calls/sum"] == result["perf/genrm_tail_time"] == 0
    assert result["perf/rollout_queue_time/p95"] == pytest.approx(0.95)
    assert result["perf/rollout_queue_time/coverage"] == 0.4


@pytest.mark.asyncio
async def test_failed_or_aborted_judge_is_counted_without_fake_queue_time(monkeypatch):
    helper = partial_genrm.PartialGenRM(
        Namespace(reward_max_concurrency=1), SimpleNamespace(abort_event=asyncio.Event())
    )
    sample = Sample(index=1)
    monkeypatch.setattr(partial_genrm, "_post", AsyncMock(side_effect=httpx.ReadError("closed")))
    with metrics.collect_step() as step:
        with pytest.raises(httpx.ReadError), metrics.observe_reward(sample, resumed=False):
            await helper._send("http://judge", "rid", {})
        result = step.metrics([])
    assert result["perf/genrm_calls/sum"] == 1
    assert result["perf/genrm_queue_time/coverage"] == 0
    assert "perf/genrm_queue_time/p95" not in result
    assert result["perf/genrm_tail_time"] == 0
    await helper.aclose()


@pytest.mark.asyncio
async def test_replica_discovery_is_separate_from_scrape_success():
    args = Namespace(sglang_router_ip="router", sglang_router_port=80)
    manager = SimpleNamespace(
        describe_genrm=SimpleNamespace(
            remote=AsyncMock(
                return_value={
                    "target_replicas": 3,
                    "current_replicas": 2,
                    "engines": [{"url": "http://a", "rank": 0}, {"url": "http://b", "rank": 72, "elastic": True}],
                }
            )
        )
    )
    sampler = ReplicaMetrics(args, manager)

    def handle(request):
        if request.url.path == "/workers":
            return httpx.Response(
                200,
                json={
                    "workers": [
                        {"url": "http://p:80@0"},
                        {"url": "http://p:80@1"},
                        {"url": "http://x", "is_healthy": False},
                    ]
                },
            )
        if request.url.host == "b":
            return httpx.Response(503)
        return httpx.Response(200, text="sglang:num_queue_reqs 4\nsglang:num_running_reqs 13\nsglang:token_usage 0.75")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        await sampler.poll(client)
        manager.describe_genrm.remote.return_value = {
            "current_replicas": 1,
            "engines": [{"url": "http://a", "rank": 0}],
        }
        await sampler.poll(client)
    result = sampler.metrics()
    assert result["perf/rollout_replicas/mean"] == 1
    assert result["perf/genrm_replicas/mean"] == 1.5
    assert result["perf/genrm_replicas/last"] == result["perf/genrm_replicas/target"] == 1
    assert result["perf/genrm_replicas/target_max"] == 3
    assert result["perf/genrm_replicas/coverage"] == pytest.approx(2 / 3)
    assert result["perf_detail/genrm/engine_0/num_queue_reqs/mean"] == 4
    assert result["perf_detail/genrm/engine_1/rank"] == 72
    assert "perf_detail/genrm/engine_1/num_queue_reqs/mean" not in result


@pytest.mark.asyncio
async def test_genrm_reused_address_keeps_request_and_gauge_identity(monkeypatch):
    args = Namespace(genrm_elastic=True, reward_max_concurrency=8, sglang_router_ip="router", sglang_router_port=80)
    judge = partial_genrm.PartialGenRM(args, SimpleNamespace(abort_event=asyncio.Event()))
    rank = 3

    async def admit(rid, *, with_rank=False):
        return ("judge", 16501, rank) if with_rank else ("judge", 16501)

    manager = SimpleNamespace(
        admit_genrm_request=SimpleNamespace(remote=admit),
        finish_genrm_request=SimpleNamespace(remote=AsyncMock(return_value=False)),
        describe_genrm=SimpleNamespace(remote=AsyncMock()),
    )
    judge.managers["__default__"] = manager
    monkeypatch.setattr(
        partial_genrm, "_post", AsyncMock(return_value={"meta_info": {"finish_reason": {"type": "stop"}}})
    )
    sampler = ReplicaMetrics(args, manager)

    def handle(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": []})
        return httpx.Response(200, text=f"sglang:num_queue_reqs {pending}")

    with metrics.collect_step() as step, metrics.observe_reward(Sample(index=0), resumed=False):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            for rank, count, pending in [(3, 2, 18), (4, 1, 0)]:
                manager.describe_genrm.remote.return_value = {
                    "current_replicas": 1,
                    "engines": [{"url": "http://judge:16501", "rank": rank, "elastic": True}],
                }
                await sampler.poll(client)
                for _ in range(count):
                    await judge._score("__default__", {})
            # The next replacement serves a request between scrapes.
            rank = 5
            await judge._score("__default__", {})
    await judge.aclose()
    result = sampler.metrics(step.request_counts())
    for slot, (expected, count, queue) in enumerate([(3, 2, 18), (4, 1, 0), (5, 1, None)]):
        name = f"perf_detail/genrm/engine_{slot}"
        assert result[f"{name}/rank"] == expected
        assert result[f"{name}/requests"] == count
        assert result.get(f"{name}/num_queue_reqs/mean") == queue


@pytest.mark.parametrize("keys", [("one",), ("one", "two")])
@pytest.mark.asyncio
async def test_named_manager_snapshots_include_each_instance_once(monkeypatch, keys):
    args = Namespace(_genrm_instances_resolved=dict.fromkeys(keys), genrm_elastic=True)
    managers = {}
    for name in keys:
        row = {"url": f"http://{name}", "rank": 0, "inflight": 3}
        snapshot = {"current_replicas": 1, "target_replicas": 2, "engines": [row]}
        managers[f"relax_genrm_manager_{name}"] = SimpleNamespace(
            describe_genrm=SimpleNamespace(remote=AsyncMock(return_value=snapshot))
        )
    monkeypatch.setattr("ray.get_actor", managers.__getitem__)
    sampler = ReplicaMetrics(args)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text="sglang:num_queue_reqs 7\n"))
    async with httpx.AsyncClient(transport=transport) as client:
        await sampler._sample(client, "genrm")
    data = sampler.metrics()
    assert data["perf/genrm_replicas/last"] == len(keys)
    assert data["perf/genrm_replicas/target"] == 2 * len(keys)
    assert data["perf/genrm_replicas/coverage"] == 1
    for i in range(len(keys)):
        assert data[f"perf_detail/genrm/engine_{i}/inflight/mean"] == 3
