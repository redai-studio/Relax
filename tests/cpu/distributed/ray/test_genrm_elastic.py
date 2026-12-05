# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.distributed.ray.genrm_elastic import GenRMElasticPool
from relax.utils.genrm_client import genrm_request_lease


BASELINE = ("judge-a", 16000)
EXTRA = ("judge-b", 16500)


class Backend:
    """Replace GPU allocation and shutdown only."""

    def __init__(self) -> None:
        self.retired = False
        self.fenced = False

    def retire_elastic(self, deadline: float, *, drain: bool, fence: bool) -> None:
        self.retired = True
        self.fenced = fence


def prepare(replica, _deadline):
    replica.pool = Backend()
    replica.endpoint = EXTRA


def test_pending_replica_is_hidden_and_shrink_waits_for_admitted_request():
    pool = GenRMElasticPool(1, {0: BASELINE})
    preparing, can_publish = Event(), Event()
    original_receipt, expand_id = pool.reserve("out", 2, 10)

    def slow_prepare(replica, deadline):
        prepare(replica, deadline)
        preparing.set()
        assert can_publish.wait(3)

    with ThreadPoolExecutor(max_workers=1) as executor:
        expansion = executor.submit(pool.execute, expand_id, slow_prepare)
        assert preparing.wait(3)
        try:
            assert pool.admit("early") == BASELINE
            pool.finish("early")
            duplicate, launch = pool.reserve("out", 2, 10)
            assert duplicate["request_id"] == original_receipt["request_id"] and launch is None
            conflict, launch = pool.reserve("out", 3, 10)
            assert conflict["status"] == "CONFLICT" and launch is None
        finally:
            can_publish.set()
        expansion.result(timeout=4)
        assert pool.status("out", expand_id)["status"] == "ACTIVE"

        # Two leaves prove the added backend actually participates in routing.
        each = {pool.admit(request_id): request_id for request_id in ("one", "two")}
        assert set(each) == {BASELINE, EXTRA}
        pool.finish(each[BASELINE])

        _, shrink_id = pool.reserve("in", 1, 10)
        draining = Event()
        original_wait = pool._condition.wait_for

        def observe_wait(*args, **kwargs):
            draining.set()
            return original_wait(*args, **kwargs)

        pool._condition.wait_for = observe_wait
        shrink = executor.submit(pool.execute, shrink_id, prepare)
        assert draining.wait(3)
        try:
            assert pool.admit("late") == BASELINE
            assert pool.status("in", shrink_id)["status"] == "DRAINING"
            pool.finish("late")
        finally:
            pool.finish(each[EXTRA])
        shrink.result(timeout=4)
        assert pool.status("in", shrink_id)["status"] == "COMPLETED"
        assert pool.describe()["current_replicas"] == 1
        assert pool.reserve("in", 1, 10)[0]["status"] == "NOOP"


def test_partial_preparation_failure_unpublishes_all_candidates():
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, operation = pool.reserve("out", 3, 10)
    backends = []

    def prepare_and_fail(replica, deadline):
        prepare(replica, deadline)
        backends.append(replica.pool)
        if len(backends) == 2:
            raise TimeoutError("test capacity deadline")

    pool.execute(operation, prepare_and_fail)
    assert pool.status("out", operation)["status"] == "FAILED"
    assert [backend.retired for backend in backends] == [True, True]
    assert pool.admit("new") == BASELINE
    assert pool.describe()["draining_replicas"] == 0


def test_lost_scoring_response_removes_route_and_fences_the_backend_before_retiring():
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, operation = pool.reserve("out", 2, 10)
    backend = Backend()

    def prepare_replica(replica, _deadline):
        replica.pool = backend
        replica.endpoint = EXTRA

    pool.execute(operation, prepare_replica)
    assert pool.admit("baseline") == BASELINE
    assert pool.admit("lost-response") == EXTRA

    pool.finish("lost-response", uncertain=True)
    assert pool.admit("later") == BASELINE
    assert not backend.retired
    pool.retry_cleanup()

    assert backend.retired and backend.fenced
    assert pool.describe()["draining_replicas"] == 0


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
