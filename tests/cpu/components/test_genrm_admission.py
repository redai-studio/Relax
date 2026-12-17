# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Test scheduling and slot ownership within one GenRM engine."""

import asyncio
from array import array
from hashlib import blake2b

import pytest

from relax.components.genrm_admission import Admission


async def test_genrm_admission_reuses_full_pages_across_windows() -> None:
    gate = Admission(lanes=2, limit=2, refill=2, initial_wait=0)

    async def route(page: int, suffix: int) -> int:
        async with gate.admit([page] * 128 + [suffix]) as lane:
            return lane

    first = await asyncio.wait_for(asyncio.gather(route(1, 2), route(3, 4)), timeout=3)
    # Arrival order and the last token both change. The shared page identifies the rank.
    second = await asyncio.wait_for(asyncio.gather(route(3, 5), route(1, 6)), timeout=3)
    assert set(first) == {0, 1}
    assert second == first[::-1]


async def test_genrm_admission_recovers_slots_after_cancellation_and_failure() -> None:
    gate = Admission(lanes=1, limit=1, refill=1, initial_wait=0)
    entered = asyncio.Event()
    waiting = asyncio.Event()
    hold = asyncio.Event()

    async def active() -> None:
        async with gate.admit([1]):
            entered.set()
            await hold.wait()

    async def pending() -> None:
        waiting.set()
        async with gate.admit([2]):
            pytest.fail("An occupied engine admitted another request")

    running = asyncio.create_task(active())
    await asyncio.wait_for(entered.wait(), timeout=3)
    queued = asyncio.create_task(pending())
    try:
        await asyncio.wait_for(waiting.wait(), timeout=3)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        assert not gate.idle
    finally:
        running.cancel()
        await asyncio.gather(running, queued, return_exceptions=True)
    assert gate.idle

    async def retry(fail: bool) -> int:
        async with gate.admit([3]) as lane:
            if fail:
                raise ConnectionError
            return lane

    with pytest.raises(ConnectionError):
        await asyncio.wait_for(retry(True), timeout=3)
    assert await asyncio.wait_for(retry(False), timeout=3) == 0
    assert gate.idle


@pytest.mark.parametrize(("max_wait", "expected"), [(60, [2, 1]), (0, [1, 2])])
async def test_genrm_admission_priority_respects_expired_requests(max_wait: int, expected: list[int]) -> None:
    # A matching template goes first unless the older request already reached its deadline.
    template = blake2b(array("I", [2] * 128), digest_size=16).hexdigest()
    gate = Admission(lanes=1, limit=1, refill=1, initial_wait=0, max_wait=max_wait, priority_prefix=template)
    order = []
    ready = asyncio.Event()

    async def run(token: int) -> None:
        ready.set()
        async with gate.admit([token] * 128 + [0]):
            order.append(token)

    async with gate.admit([0]):
        first = asyncio.create_task(run(1))
        await asyncio.wait_for(ready.wait(), timeout=3)
        ready.clear()
        second = asyncio.create_task(run(2))
        await asyncio.wait_for(ready.wait(), timeout=3)
    await asyncio.wait_for(asyncio.gather(first, second), timeout=3)
    assert order == expected


async def test_genrm_admission_partial_window_uses_deadline_with_busy_engine() -> None:
    # With one of two slots occupied a full refill can never fit. The timer must
    # dispatch a single waiting request even when the first request hasn't returned.
    gate = Admission(lanes=1, limit=2, refill=2, initial_wait=0, max_wait=0.01)

    async def score() -> int:
        async with gate.admit([2]) as lane:
            return lane

    async with gate.admit([1]):
        assert await asyncio.wait_for(score(), timeout=3) == 0
    assert gate.idle
