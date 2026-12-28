# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from argparse import Namespace

import pytest

from relax.agentic.session.admission_coordinator import AdmissionCoordinator, RankAwarePermits


@pytest.mark.asyncio
async def test_sticky_permits_prioritize_free_rank_and_bound_bypass():
    pool = RankAwarePermits(2, 1)
    hot = ("a", 0)
    await pool.acquire("busy", hot)
    await pool.acquire("other", ("b", 0))
    tasks = [
        asyncio.create_task(pool.acquire(str(i), hint)) for i, hint in enumerate([hot, ("b", 0), ("a", 1), ("b", 1)])
    ]
    await asyncio.sleep(0)
    for release, expected in zip(["other", "1", "2", "0"], [1, 2, 0, 3], strict=True):
        pool.release(release)
        await asyncio.wait_for(tasks[expected], 1)
        assert set(pool.active) == {"busy", str(expected)}
    pool.release("busy")
    pool.release("3")
    assert not pool.loads


@pytest.mark.asyncio
async def test_cancellation_after_grant_does_not_leak():
    pool = RankAwarePermits(1, 1)
    await pool.acquire("a", None)
    queued = asyncio.create_task(pool.acquire("b", ("engine", 1)))
    await asyncio.sleep(0)
    pool.release("a")
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert not pool.loads
    await pool.acquire("a", None)
    next_task = asyncio.create_task(pool.acquire("c", None))
    await asyncio.sleep(0)
    assert not next_task.done()
    pool.release("a")
    await asyncio.wait_for(next_task, 1)
    pool.release("c")
    assert not pool.active and not pool.waiters


@pytest.mark.asyncio
@pytest.mark.parametrize(("dp", "attn_dp"), [(2, 1), (1, 2)])
async def test_manual_coordinator_keeps_fifo_when_every_rank_busy(dp, attn_dp):
    args = Namespace(
        agentic_program_admission=True,
        sglang_router_ip=None,
        sglang_router_port=None,
        agentic_admission_max_wait_s=5,
        agentic_admission_headroom=0.75,
        agentic_admission_pressure_threshold=0.95,
        sglang_server_concurrency=2,
        rollout_num_gpus=2,
        rollout_num_gpus_per_engine=2,
        sglang_dp_size=dp,
        sglang_attn_dp_size=attn_dp,
        sglang_router_policy="manual",
        router_dp_aware=True,
        sglang_max_running_requests=2,
    )
    coordinator = AdmissionCoordinator.__ray_metadata__.modified_class(args)
    try:
        assert isinstance(coordinator._request_permits, RankAwarePermits)
        hint = ("a", 0)
        assert await coordinator.acquire_request_permit("first", hint)
        assert await coordinator.acquire_request_permit("second")
        queued = asyncio.create_task(coordinator.acquire_request_permit("third", hint))
        await asyncio.sleep(0)
        assert not queued.done()
        await coordinator.cancel_request_permit("second")
        assert await asyncio.wait_for(queued, 1)
        await coordinator.release_request_permit("first")
        await coordinator.release_request_permit("first")
        await coordinator.release_request_permit("third")
        assert not coordinator._request_permits.active
    finally:
        await coordinator._client.aclose()
