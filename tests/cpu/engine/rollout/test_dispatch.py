# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from types import SimpleNamespace

import pytest

from relax.engine.rollout.dispatch import RolloutDispatchGate, rollout_dispatch_gate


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
async def test_dispatch_defers_worker_abort_during_update(monkeypatch: pytest.MonkeyPatch) -> None:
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

    async def post(url: str, payload: dict[str, bool]) -> None:
        abort_requests.append((url, payload))

    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(sglang_rollout, "get_router_worker_urls", worker_urls)
    monkeypatch.setattr(sglang_rollout, "post", post)
    args = SimpleNamespace(sglang_router_ip="127.0.0.1", sglang_router_port=8000, partial_rollout=False)

    await gate.pause(1)
    token = rollout_dispatch_gate.set(gate)
    abort = asyncio.create_task(sglang_rollout.abort(args, 0))
    try:
        await asyncio.wait_for(state.abort_event.wait(), 1)
        assert not worker_lookup.is_set()
        await gate.resume()
        assert await asyncio.wait_for(abort, 1) == ([], [])
        assert abort_requests == [(f"{worker}/abort_request", {"abort_all": True})]
    finally:
        await gate.resume()
        abort.cancel()
        await asyncio.gather(abort, return_exceptions=True)
        rollout_dispatch_gate.reset(token)
