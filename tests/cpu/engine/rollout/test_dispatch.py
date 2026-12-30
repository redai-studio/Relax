# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest

from relax.engine.rollout.dispatch import RolloutDispatchGate, abort_rollout_workers, rollout_dispatch_gate


@pytest.mark.asyncio
async def test_dispatch_drains_active_requests_before_reopening() -> None:
    gate = RolloutDispatchGate(2)
    aborted = asyncio.Event()
    queued = asyncio.Event()
    assert await gate.acquire(aborted)

    async def enter() -> bool:
        queued.set()
        return await gate.acquire(aborted)

    # Give the pause task a turn to close admission while the first request
    # still holds a permit. The next request might otherwise use the spare slot.
    paused = asyncio.create_task(gate.pause(2))
    next_request = asyncio.create_task(enter())
    try:
        await asyncio.wait_for(queued.wait(), 1)
        assert not next_request.done()
        assert not paused.done()
        gate.release()
        await asyncio.wait_for(paused, 1)
        assert not next_request.done()
        await gate.resume()
        assert await asyncio.wait_for(next_request, 1)
        gate.release()
    finally:
        paused.cancel()
        next_request.cancel()
        await asyncio.gather(paused, next_request, return_exceptions=True)


@pytest.mark.asyncio
async def test_dispatch_shrink_waits_for_inflight_count_to_drop_below_limit() -> None:
    gate = RolloutDispatchGate(3)
    aborted = asyncio.Event()
    assert await gate.acquire(aborted)
    assert await gate.acquire(aborted)
    await gate.resize(1)
    waiting = asyncio.create_task(gate.acquire(aborted))
    try:
        await asyncio.sleep(0)
        assert not waiting.done()
        gate.release()
        await asyncio.sleep(0)
        assert not waiting.done()
        gate.release()
        assert await asyncio.wait_for(waiting, 1)
        gate.release()
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_dispatch_releases_waiters_on_resize_and_abort() -> None:
    gate = RolloutDispatchGate(1)
    aborted = asyncio.Event()
    assert await gate.acquire(asyncio.Event())
    waiting = asyncio.create_task(gate.acquire(asyncio.Event()))
    cancelled = asyncio.create_task(gate.acquire(aborted))
    try:
        aborted.set()
        assert not await asyncio.wait_for(cancelled, 1)
        assert not waiting.done()
        await gate.resize(2)
        assert await asyncio.wait_for(waiting, 1)
        gate.release()
        gate.release()
    finally:
        waiting.cancel()
        cancelled.cancel()
        await asyncio.gather(waiting, cancelled, return_exceptions=True)


@pytest.mark.asyncio
async def test_dispatch_resize_reaches_router_while_first_request_is_active(monkeypatch: pytest.MonkeyPatch) -> None:
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from relax.utils import http_utils

    sglang_rollout = pytest.importorskip("relax.engine.rollout.sglang_rollout", exc_type=ModuleNotFoundError)
    args = SimpleNamespace(
        _rollout_update_pool=True,
        sglang_server_concurrency=1,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=4,
        use_distributed_post=False,
        fully_async=True,
    )
    state = SimpleNamespace(abort_event=asyncio.Event())
    gate = RolloutDispatchGate(1)
    arrivals = asyncio.Queue()
    finish = asyncio.Event()

    async def generate(request: web.Request) -> web.Response:
        payload = await request.json()
        arrivals.put_nowait(payload["rid"])
        await finish.wait()
        return web.json_response(payload)

    app = web.Application()
    app.router.add_post("/generate", generate)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(http_utils, "_http_client", None)
    monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
    monkeypatch.setattr(http_utils, "_client_concurrency", 0)
    async with TestServer(app) as server:
        http_utils.init_http_client(args)
        url = str(server.make_url("/generate"))
        token = rollout_dispatch_gate.set(gate)
        tasks = []
        try:
            for rid in ("first", "second"):
                call = sglang_rollout._post_generation(args, state, url, {"rid": rid}, None, False)
                tasks.append(asyncio.create_task(call))
            assert await asyncio.wait_for(arrivals.get(), 3) == "first"
            await gate.resize(2)
            assert await asyncio.wait_for(arrivals.get(), 3) == "second"
            await gate.resize(1)
            finish.set()
            assert await asyncio.wait_for(asyncio.gather(*tasks), 3) == [{"rid": "first"}, {"rid": "second"}]
        finally:
            rollout_dispatch_gate.reset(token)
            finish.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await http_utils._http_client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_dispatch_defers_worker_abort_during_update(monkeypatch: pytest.MonkeyPatch, managed: bool) -> None:
    sglang_rollout = pytest.importorskip("relax.engine.rollout.sglang_rollout", exc_type=ModuleNotFoundError)

    gate = RolloutDispatchGate(1)
    state = SimpleNamespace(
        aborted=False, abort_event=asyncio.Event(), evaluating=0, protected_pendings=set(), pendings=set()
    )
    worker = "http://127.0.0.1:8001"
    worker_lookup = asyncio.Event()
    abort_requests = []

    async def worker_urls(router_url: str) -> list[str]:
        worker_lookup.set()
        return [worker]

    async def post(url: str, payload: dict[str, bool], *, headers) -> None:
        abort_requests.append((url, payload, headers))

    async def abort_workers() -> None:
        abort_requests.append("engine")

    abort_token = abort_rollout_workers.set(abort_workers if managed else None)

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "get_router_worker_urls", worker_urls)
    monkeypatch.setattr(sglang_rollout, "post", post)
    args = SimpleNamespace(
        sglang_router_ip="127.0.0.1", sglang_router_port=8000, partial_rollout=False, sglang_admin_api_key="test-only"
    )

    await gate.pause(1)
    token = rollout_dispatch_gate.set(gate)
    abort = asyncio.create_task(sglang_rollout.abort(args, 0))
    try:
        await asyncio.wait_for(state.abort_event.wait(), 1)
        assert not worker_lookup.is_set()
        assert not abort_requests
        await gate.resume()
        assert await asyncio.wait_for(abort, 1) == ([], [])
        if managed:
            assert not worker_lookup.is_set()
            assert abort_requests == ["engine"]
        else:
            assert abort_requests == [
                (f"{worker}/abort_request", {"abort_all": True}, {"Authorization": "Bearer test-only"})
            ]
    finally:
        await gate.resume()
        abort.cancel()
        await asyncio.gather(abort, return_exceptions=True)
        abort_rollout_workers.reset(abort_token)
        rollout_dispatch_gate.reset(token)
