# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise Judge carry through the real rollout and async reward executor."""

import asyncio
import sys
from argparse import Namespace
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiohttp import web

from relax.backends.sglang.genrm_router import GenRMRoute
from relax.engine.rewards import RewardExecutor
from relax.engine.rollout import partial_genrm, replica_metrics, sglang_rollout
from relax.engine.rollout.partial_genrm import PartialGenRM
from relax.engine.rollout.replica_metrics import ReplicaMetrics
from relax.utils import genrm_metrics, http_utils
from relax.utils.types import Sample


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disconnect", [None, "force", "eviction", "read-first", "protocol-first", "timeout-first", "timeout-eviction"]
)
async def test_partial_genrm_rollout_resumes_reward_without_regenerating_policy(monkeypatch, disconnect):
    reward_calls = []
    module = ModuleType("partial_genrm_test_reward")

    async def reward(args, sample, genrm_generate=None):
        reward_calls.append(genrm_generate is not None)
        if genrm_generate is None:
            return 2  # The business's normal eval/client path.
        try:
            response = await genrm_generate([{"role": "user", "content": sample.response}])
        except Exception:
            return -1  # Ordinary business fallback must not swallow partial aborts.
        return len(response)

    module.reward = reward
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(RewardExecutor, "_instance", RewardExecutor(max_concurrency=1))
    args = Namespace(
        partial_rollout=True,
        mask_offpolicy_in_partial_rollout=True,
        train_backend="megatron",
        group_rm=False,
        custom_rm_path=f"{module.__name__}.reward",
        genrm_model_path="judge",
        genrm_elastic=bool(disconnect),
        genrm_sampling_config={"max_response_len": 5},
        defer_reward_to_post_process=False,
        reward_max_concurrency=64,
        reward_num_workers=4,
        custom_generate_function_path=None,
    )
    state = SimpleNamespace(abort_event=asyncio.Event(), custom_rm_path=None)
    state.partial_genrm = PartialGenRM.from_args(args, state)
    state.partial_genrm.tokenizers["__default__"] = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: [10],
        eos_token_id=99,
        decode=lambda ids, **kwargs: "".join({1: "pre", 2: "fix"}[i] for i in ids),
        custom_rm_path=None,
    )
    monkeypatch.setattr(
        state.partial_genrm,
        "_get_route",
        AsyncMock(return_value=GenRMRoute("http://router", "judge", ("http://judge",), "test")),
    )
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout.opd, "is_teacher_routing_enabled", lambda *args, **kwargs: False)
    monkeypatch.setattr(sglang_rollout.opd, "is_opd_enabled", lambda *args, **kwargs: False)

    async def policy(state, args, sample, params, **kwargs):
        sample.response = "policy"
        sample.tokens = [7, 8]
        sample.response_length = 2
        sample.rollout_log_probs = [-0.1, -0.2]
        sample.status = Sample.Status.COMPLETED
        return sample

    if disconnect:
        manager = state.partial_genrm.managers["__default__"] = Mock()
        from relax.distributed.ray.genrm_elastic import GenRMElasticPool

        pool = GenRMElasticPool(1, {0: ("judge", 8000)})
        backend = Mock(**{"eviction_requested.return_value": False})

        def load(replica, deadline):
            replica.pool, replica.endpoint = backend, ("extra", 8001)

        pool.execute(pool.reserve("out", 2, 10)[1], load)

        def finish(rid, uncertain):
            if uncertain:
                if disconnect == "force":
                    pool.execute(pool.reserve("in", 1, 10, force=True)[1], load)
                else:
                    early = not disconnect.endswith("eviction")
                    if early:
                        assert not pool.finish(rid, uncertain=True)
                    backend.eviction_requested.return_value = True
                    pool.fence_evicted_replicas()
                    if early:
                        return False
            return pool.finish(rid, uncertain=uncertain)

        manager.admit_genrm_request.remote = AsyncMock(side_effect=pool.admit)
        manager.finish_genrm_request.remote = AsyncMock(side_effect=finish)
    dispatch = AsyncMock(side_effect=policy)
    monkeypatch.setattr(sglang_rollout, "_dispatch_generate", dispatch)
    error = httpx.RemoteProtocolError if disconnect == "protocol-first" else httpx.ReadError
    if disconnect and disconnect.startswith("timeout"):
        error = asyncio.TimeoutError
    post = AsyncMock(
        side_effect=[
            {"text": "pre", "output_ids": [1], "meta_info": {"finish_reason": {"type": "abort"}}},
            *([error("connection lost")] if disconnect else []),
            {"text": "fix", "output_ids": [2], "meta_info": {"finish_reason": {"type": "stop"}, "queue_time": 0.7}},
        ]
    )
    monkeypatch.setattr(partial_genrm, "_post", post)
    sample = Sample()
    attempts = 3 if disconnect else 2
    for _ in range(attempts - 1):
        with genrm_metrics.collect_step() as step:
            assert await sglang_rollout.generate_and_rm(args, sample, {}) is sample
            assert step.metrics([])["perf/genrm_aborted_samples"] == 1
        assert sample.status == Sample.Status.ABORTED
        assert state.partial_genrm.transport_failed([sample]) == (
            post.await_count == 2 and disconnect.endswith("-first")
        )
        assert sample.reward is None
    with genrm_metrics.collect_step() as step:
        assert await sglang_rollout.generate_and_rm(args, sample, {}) is sample
        result = step.metrics([sample])
        assert result["perf/rollout_finish_time"] == 0
        assert result["perf/genrm_finish_time"] == result["perf/genrm_tail_time"] > 0
        assert result["perf/genrm_queue_time/p95"] == 0.7
        assert result["perf/genrm_client_wait/p95"] >= 0
        assert result["perf/genrm_calls/sum"] == result["rollout/samples_judge_resumed"] == 1
    with genrm_metrics.collect_step() as step:
        assert await sglang_rollout.generate_and_rm(args, sample, {}) is sample
        result = step.metrics([sample])
        assert result["rollout/samples_reused"] == 1
        assert result["perf/genrm_calls/sum"] == result["perf/genrm_tail_time"] == 0
    assert sample.status == Sample.Status.COMPLETED
    assert sample.reward == 6
    assert sample.tokens == [7, 8] and sample.rollout_log_probs == [-0.1, -0.2]
    assert sample.loss_mask == [0, 0]
    assert not state.partial_genrm.restore(sample)
    assert dispatch.await_count == 1
    assert reward_calls == [True] * attempts
    if disconnect:
        finish = manager.finish_genrm_request.remote
        assert [call.args[1] for call in finish.await_args_list] == [False, True, False]
    assert [call.args[2]["input_ids"] for call in post.await_args_list] == [[10]] + [[10, 1]] * (attempts - 1)

    # Eval uses the business fallback even if the training abort flag is set.
    state.abort_event.set()
    evaluated = await sglang_rollout.generate_and_rm(args, Sample(), {}, evaluation=True)
    assert evaluated.reward == 2
    assert reward_calls == [True] * attempts + [False]
    assert post.await_count == attempts
    await state.partial_genrm.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,close_error",
    [(RuntimeError("scoring failed"), RuntimeError("close failed")), (asyncio.CancelledError(), None)],
)
async def test_partial_genrm_closes_transport_without_hiding_rollout_failure(monkeypatch, error, close_error):
    helper = PartialGenRM(Namespace(genrm_sampling_config=None), None)
    client = AsyncMock()
    client.aclose.side_effect = close_error
    helper._client = client
    state = SimpleNamespace(
        partial_genrm=helper, abort_event=asyncio.Event(), pendings=set(), protected_pendings=set()
    )
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "_generate_rollout_async", AsyncMock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        await sglang_rollout.generate_rollout_async(Namespace(), 0, None, None)
    assert caught.value is error
    client.aclose.assert_awaited_once()
    assert helper._client is None


@pytest.mark.asyncio
@pytest.mark.parametrize("distributed", [False, True])
async def test_partial_genrm_abort_does_not_wait_for_generation_transport(monkeypatch, distributed):
    entered = asyncio.Event()
    requests = {}
    submitted_ids, aborted_ids = set(), set()
    control_requests = []

    async def generate(request):
        rid = (await request.json())["rid"]
        released = asyncio.Event()
        requests[rid] = released
        submitted_ids.add(rid)
        if len(requests) == 2:
            entered.set()
        try:
            await released.wait()
            return web.json_response(
                {"text": "pre", "output_ids": [1], "meta_info": {"finish_reason": {"type": "abort"}}}
            )
        finally:
            del requests[rid]

    async def abort_request(request):
        control_requests.append(request.path)
        if request.path == "/abort_request":
            payload = await request.json()
            assert set(payload) == {"rid"}
            rid = payload["rid"]
            aborted_ids.add(rid)
            if rid in requests:
                requests[rid].set()
        return web.json_response({})

    async def workers(request):
        control_requests.append(request.path)
        return web.json_response({"workers": [{"url": f"{base}/policy"}], "urls": [f"{base}/policy"]})

    app = web.Application()
    app.router.add_post("/generate", generate)
    app.router.add_post("/abort_request", abort_request)
    app.router.add_post("/policy/abort_request", abort_request)
    app.router.add_get("/workers", workers)
    runner = web.AppRunner(app, shutdown_timeout=1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    args = Namespace(
        genrm_model_path="judge",
        genrm_sampling_config={},
        reward_max_concurrency=2,
        reward_num_workers=4,
        partial_rollout=True,
        train_backend="megatron",
        sglang_router_ip="127.0.0.1",
        sglang_router_port=port,
        defer_reward_to_post_process=False,
    )
    state = SimpleNamespace(
        abort_event=asyncio.Event(), aborted=False, evaluating=0, protected_pendings=set(), pendings=set()
    )
    helper = PartialGenRM(args, state)
    helper.routes["__default__"] = GenRMRoute(base, "judge", (base,), "test")
    helper.tokenizers["__default__"] = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: [10], eos_token_id=99
    )
    state.partial_genrm = helper
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    limits = httpx.Limits(max_connections=1)
    async with (
        httpx.AsyncClient(limits=limits, timeout=None) as policy_client,
        httpx.AsyncClient(limits=limits, timeout=None) as actor_client,
    ):
        # Model the external Ray boundary with one actor execution slot, while
        # exercising the real public dispatcher and real HTTP connection pools.
        actor_slot = asyncio.Semaphore(1)

        async def remote_post(*args):
            async with actor_slot:
                return await http_utils._post_with_error_envelope(actor_client, *args)

        actor = SimpleNamespace(do_post=SimpleNamespace(remote=lambda *args: asyncio.create_task(remote_post(*args))))
        monkeypatch.setattr(http_utils, "_http_client", policy_client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", distributed)
        monkeypatch.setattr(http_utils, "_post_actors", [actor] if distributed else [])
        monkeypatch.setattr(http_utils, "_post_actor_idx", 0)
        samples = [Sample(status=Sample.Status.COMPLETED) for _ in range(2)]

        async def score(sample):
            try:
                await helper.bind(sample)([{"role": "user", "content": "score"}])
            except partial_genrm.PartialGenRMAborted:
                sample.status = Sample.Status.ABORTED
            return [sample]

        tasks = [asyncio.create_task(score(sample)) for sample in samples]
        state.pendings.update(tasks)
        try:
            await asyncio.wait_for(entered.wait(), timeout=3)
            carried, protected = await asyncio.wait_for(sglang_rollout.abort(args, 1), timeout=3)
            assert len(carried) == 2 and not protected
            assert all(sample.status == Sample.Status.ABORTED and sample.abort_count == 1 for sample in samples)
            assert "/abort_request" in control_requests and "/policy/abort_request" in control_requests
            assert len(submitted_ids) == 2 and submitted_ids == aborted_ids
        finally:
            for released in requests.values():
                released.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if getattr(helper, "_client", None) is not None:
                await helper.aclose()
            await runner.cleanup()


def test_genrm_tail_only_counts_delivered_samples(monkeypatch):
    first, second, dropped = [Sample(index=i) for i in range(3)]
    clock = Mock(return_value=0)
    monkeypatch.setattr(genrm_metrics, "monotonic", clock)
    with genrm_metrics.collect_step() as step:
        for sample, start, end, queue in [(first, 1, 8, 1), (second, 3, 9, 5), (dropped, 11, 15, None)]:
            clock.return_value = start
            with genrm_metrics.observe_reward(sample, resumed=False):
                request = genrm_metrics.begin_request("http://judge")
                clock.return_value = end
                request.finish({"meta_info": {"queue_time": queue}})
        data = step.metrics([first, second])
    assert data["perf/rollout_finish_time"] == 3
    assert data["perf/genrm_finish_time"] == 9
    assert data["perf/genrm_tail_time"] == 6
    assert data["perf/genrm_pending_samples/max"] == 2
    assert data["perf/genrm_calls/sum"] == 3
    assert data["perf/genrm_queue_time/coverage"] == pytest.approx(2 / 3)
    assert data["perf/genrm_queue_time/p95"] == pytest.approx(4.8)


@pytest.mark.asyncio
async def test_partial_genrm_counts_routed_requests_separately_from_engine_gauges(monkeypatch):
    args = Namespace(genrm_elastic=False, reward_max_concurrency=4, sglang_router_ip="policy", sglang_router_port=80)
    heads = ("http://first:8000", "http://second:8000")
    manager = Mock()
    manager.describe_genrm.remote = AsyncMock(
        return_value={"current_replicas": 2, "engines": [{"url": url, "rank": i} for i, url in enumerate(heads)]}
    )
    manager.get_genrm_route.remote = AsyncMock(return_value=GenRMRoute("http://judge-router", "judge", heads, "test"))
    sampler = ReplicaMetrics(args, manager)
    judge = PartialGenRM(args, SimpleNamespace(abort_event=asyncio.Event()))
    judge.managers["judge"] = manager
    monkeypatch.setattr(partial_genrm, "_post", AsyncMock(return_value={"text": "ok"}))

    def scrape(request):
        if request.url.host == "policy":
            return httpx.Response(200, json={"workers": []})
        return httpx.Response(200, text=f"sglang:num_running_reqs {1 if request.url.host == 'first' else 3}")

    try:
        with genrm_metrics.collect_step() as step, genrm_metrics.observe_reward(Sample(index=1), resumed=False):
            async with httpx.AsyncClient(transport=httpx.MockTransport(scrape)) as client:
                await sampler.poll(client)
            await judge._score("judge", {})
            await judge._score("judge", {})
            data = sampler.metrics(step.request_counts())
    finally:
        await judge.aclose()
    assert data["perf_detail/genrm/engine_0/num_running_reqs/mean"] == 1
    assert data["perf_detail/genrm/engine_1/num_running_reqs/mean"] == 3
    assert not any(k.startswith("perf_detail/genrm/engine_") and k.endswith("/requests") for k in data)
    assert data["perf_detail/genrm/router/requests"] == 2


@pytest.mark.asyncio
async def test_named_genrm_managers_and_reused_address(monkeypatch):
    names = ["one", "two"]
    args = Namespace(genrm_elastic=True, reward_max_concurrency=4, sglang_router_ip="router", sglang_router_port=80)
    args._genrm_instances_resolved = dict.fromkeys(names)
    managers = {name: Mock() for name in names}
    actors = {f"relax_genrm_manager_{name}": manager for name, manager in managers.items()}
    monkeypatch.setattr("ray.get_actor", actors.__getitem__)
    sampler = ReplicaMetrics(args)

    def scrape(request):
        if request.url.host == "router":
            return httpx.Response(200, json={"workers": []})
        return httpx.Response(503 if request.url.host == "two" else 200, text="sglang:num_queue_reqs 7")

    judge = PartialGenRM(args, SimpleNamespace(abort_event=asyncio.Event()))
    primary = managers["one"]
    primary.finish_genrm_request.remote = AsyncMock(return_value=False)
    monkeypatch.setattr(partial_genrm, "_post", AsyncMock(return_value={"choices": [{"finish_reason": "stop"}]}))
    with genrm_metrics.collect_step() as step, genrm_metrics.observe_reward(Sample(index=1), resumed=False):
        async with httpx.AsyncClient(transport=httpx.MockTransport(scrape)) as client:
            for rank in (3, 4):
                for name, manager in managers.items():
                    row = {"url": f"http://{name}:8000", "rank": rank, "inflight": 3}
                    snapshot = {"current_replicas": 1, "target_replicas": 2, "engines": [row]}
                    manager.describe_genrm.remote = AsyncMock(return_value=snapshot)
                await sampler.poll(client)
                admit = primary.admit_genrm_request.remote = AsyncMock(return_value=("one", 8000, rank))
                await judge._score("one", {})
                assert admit.await_args.kwargs == {"with_rank": True}
        await judge.aclose()
        data = sampler.metrics(step.request_counts())
    assert data["perf/genrm_replicas/last"] == 2
    assert data["perf/genrm_replicas/target"] == 4
    assert data["perf/genrm_replicas/coverage"] == 0.5
    for i, rank in enumerate([3, 3, 4, 4]):
        prefix = f"perf_detail/genrm/engine_{i}"
        assert data[f"{prefix}/rank"] == rank
        assert data[f"{prefix}/requests"] == int(i % 2 == 0)
        assert data[f"{prefix}/inflight/mean"] == 3


@pytest.mark.asyncio
async def test_elastic_judge_does_not_reuse_a_stale_connection():
    connections = set()

    async def generate(request):
        if request.transport in connections:
            request.transport.abort()
        connections.add(request.transport)
        return web.json_response({"meta_info": {"finish_reason": {"type": "stop"}}})

    app = web.Application()
    app.router.add_post("/generate", generate)
    runner = web.AppRunner(app)
    await runner.setup()
    judge = PartialGenRM(
        Namespace(genrm_elastic=True, reward_max_concurrency=1), SimpleNamespace(abort_event=asyncio.Event())
    )
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        manager = judge.managers["judge"] = Mock()
        manager.admit_genrm_request.remote = AsyncMock(return_value=("127.0.0.1", port, 0))
        manager.finish_genrm_request.remote = AsyncMock(return_value=False)
        for _ in range(2):
            result = await judge._score("judge", {})
            assert result["meta_info"]["finish_reason"]["type"] == "stop"
        assert len(connections) == 2
        assert [c.args[1] for c in manager.finish_genrm_request.remote.await_args_list] == [False, False]
    finally:
        await judge.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["reset", "stall"])
async def test_genrm_scrape_retries_once_and_includes_the_last_poll(monkeypatch, failure):
    # Import the Prometheus parser before applying the short network deadline.
    await asyncio.to_thread(replica_metrics._parse_gauges, "")
    monkeypatch.setattr(replica_metrics, "_SCRAPE_TIMEOUT", 0.5)
    started, release = asyncio.Event(), asyncio.Event()
    manager = Mock()
    manager.describe_genrm.remote = AsyncMock(
        return_value={"current_replicas": 1, "engines": [{"url": "http://judge", "rank": 0, "inflight": 4}]}
    )
    sampler = ReplicaMetrics(Namespace(sglang_router_ip="router", sglang_router_port=80), manager)

    async def respond(request):
        if request.url.host == "router":
            return httpx.Response(200, json={"workers": []})
        if not started.is_set():
            started.set()
            if failure == "stall":
                await asyncio.Event().wait()
            raise httpx.ReadError("stale metrics connection")
        await release.wait()
        return httpx.Response(200, text="sglang:num_running_reqs 17")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        poll = asyncio.create_task(sampler.poll(client))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            asyncio.get_running_loop().call_soon(release.set)
            await sampler.finish()
            data = sampler.metrics()
            assert data["perf/genrm_replicas/coverage"] == 1
            assert data["perf_detail/genrm/engine_0/num_running_reqs/mean"] == 17
            assert sampler.gauges["perf_detail/genrm/engine_0/inflight"] == [4]
        finally:
            release.set()
            await poll
