# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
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
        self.forced = False
        self.evicted = False

    def eviction_requested(self, *, require_response: bool = False) -> bool:
        return self.evicted

    def recover_elastic(self, request_ids, deadline):
        return False

    def retire_elastic(self, deadline: float, *, drain: bool, fence: bool, force: bool) -> None:
        self.retired = True
        self.fenced = fence
        self.forced = force


def prepare(replica, _deadline):
    replica.pool = Backend()
    replica.endpoint = EXTRA


@pytest.mark.parametrize(("direction", "target"), [("out", 1), ("in", 2)])
def test_already_satisfied_absolute_target_is_a_noop(direction, target):
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, expand_id = pool.reserve("out", 2, 10)
    pool.execute(expand_id, prepare)
    if direction == "in":
        _, shrink_id = pool.reserve("in", 1, 10)
        pool.execute(shrink_id, prepare)

    before = pool.describe()
    history = pool.list_requests(direction, status=None)
    receipt, launch = pool.reserve(direction, target, 10)

    assert receipt == {
        "status": "NOOP",
        "request_id": None,
        "current_replicas": before["current_replicas"],
        "target_replicas": target,
    }
    assert launch is None
    assert pool.describe() == before
    assert pool.list_requests(direction, status=None) == history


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


@pytest.mark.parametrize("evicted,monitor_polled", [(False, False), (True, False), (True, True)])
def test_shrink_timeout_only_restores_healthy_routes(monkeypatch, evicted, monitor_polled):
    pool = GenRMElasticPool(1, {0: BASELINE})
    backend = Backend()

    def bring_up(replica, _deadline):
        replica.pool = backend
        replica.endpoint = EXTRA

    _, expand_id = pool.reserve("out", 2, 10)
    pool.execute(expand_id, bring_up)
    assert pool.admit("first") == BASELINE
    pool.finish("first")
    assert pool.admit("in-flight") == EXTRA

    def expire_before_drain(drained, *, timeout):
        assert not drained()
        backend.evicted = evicted
        if monitor_polled:
            pool.fence_evicted_replicas()
        return False

    monkeypatch.setattr(pool._condition, "wait_for", expire_before_drain)
    _, shrink_id = pool.reserve("in", 1, 10)
    pool.execute(shrink_id, bring_up)
    assert pool.status("in", shrink_id)["status"] == "FAILED"
    assert {pool.admit("next"), pool.admit("other")} == ({BASELINE} if evicted else {BASELINE, EXTRA})
    assert not pool.needs_cleanup()
    pool.finish("in-flight")
    pool.retry_cleanup()
    assert backend.retired == evicted


@pytest.mark.parametrize("keep_partial", [False, True])
def test_scale_out_failure_applies_the_rollout_partial_success_policy(keep_partial):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep_partial)
    _, operation = pool.reserve("out", 3, 10)
    backends = []

    def prepare_and_fail(replica, deadline):
        prepare(replica, deadline)
        backends.append(replica.pool)
        if len(backends) == 2:
            raise TimeoutError("test capacity deadline")

    pool.execute(operation, prepare_and_fail)
    result = pool.status("out", operation)
    assert result["status"] == ("PARTIAL" if keep_partial else "FAILED")
    assert result["failed_engines"] == ["engine_2"]
    assert result["failure_categories"] == ["ENGINE_INIT_FAILED"]
    assert result["engine_ids"] == (["engine_1"] if keep_partial else [])
    assert result["current_replicas"] == (2 if keep_partial else 1)
    assert [backend.retired for backend in backends] == [not keep_partial, True]
    assert pool.admit("new") == BASELINE
    assert pool.admit("another") == (EXTRA if keep_partial else BASELINE)
    assert pool.describe()["draining_replicas"] == 0


@pytest.mark.parametrize("keep_partial", [False, True])
def test_scale_out_does_not_publish_a_staged_replica_evicted_during_batch_startup(keep_partial):
    pool = GenRMElasticPool(1, {0: BASELINE}, keep_partial=keep_partial)
    backends = [Backend(), Backend()]

    def bring_up(replica, _deadline):
        replica.pool = backends[replica.rank - 1]
        replica.endpoint = ("judge-b", 16500 + replica.rank)
        if replica.rank == 2:
            backends[0].evicted = True

    _, expand_id = pool.reserve("out", 3, 10)
    pool.execute(expand_id, bring_up)
    receipt = pool.status("out", expand_id)
    assert receipt["status"] == ("PARTIAL" if keep_partial else "FAILED")
    assert receipt["failed_engines"] == ["engine_1"]
    assert receipt["engine_ids"] == (["engine_2"] if keep_partial else [])
    assert [backend.retired for backend in backends] == [True, not keep_partial]


def test_scale_out_cancel_during_startup_waits_for_candidate_cleanup():
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, request_id = pool.reserve("out", 2, 10)
    starting, finish_start, retiring, finish_retire = Event(), Event(), Event(), Event()

    class SlowBackend(Backend):
        def retire_elastic(self, deadline: float, **options) -> None:
            if not retiring.is_set():
                retiring.set()
                assert finish_retire.wait(3)
                raise TimeoutError("shutdown not yet confirmed")
            super().retire_elastic(deadline, **options)

    backend = SlowBackend()

    def bring_up(replica, _deadline):
        replica.pool = backend
        replica.endpoint = EXTRA
        starting.set()
        assert finish_start.wait(3)

    with ThreadPoolExecutor(max_workers=1) as executor:
        expansion = executor.submit(pool.execute, request_id, bring_up)
        try:
            assert starting.wait(3)
            assert pool.cancel_scale_out(request_id)["status"] == "REMOVING"
            finish_start.set()
            assert retiring.wait(3)
            assert pool.status("out", request_id)["status"] == "REMOVING"
            assert pool.reserve("out", 3, 10)[0]["status"] == "CONFLICT"
            assert pool.admit("during-cancel") == BASELINE
        finally:
            finish_start.set()
            finish_retire.set()
        expansion.result(timeout=4)
    assert pool.status("out", request_id)["status"] == "REMOVING"
    assert pool.needs_cleanup()
    pool.retry_cleanup()
    assert backend.retired
    assert pool.status("out", request_id)["status"] == "CANCELLED"
    assert pool.reserve("out", 2, 10)[1] is not None


def test_targeted_force_shrink_preview_and_live_operation_protect_other_replicas():
    pool = GenRMElasticPool(1, {0: BASELINE})
    third = ("judge-c", 16510)
    backends = {}

    def bring_up(replica, _deadline):
        replica.pool = backends[replica.rank] = Backend()
        replica.endpoint = EXTRA if replica.rank == 1 else third

    _, expand_id = pool.reserve("out", 3, 10)
    pool.execute(expand_id, bring_up)
    invalid, launch = pool.reserve("in", 0, 10, engine_urls=("judge-a:16000",), force=True)
    assert invalid["status"] == "FAILED" and invalid["selected_engines"] == [] and launch is None
    urls = ("http://judge-b:16500", "judge-a:16000")
    preview, launch = pool.reserve("in", 0, 10, engine_urls=urls, force=True, dry_run=True)
    assert launch is None and preview["selected_engines"] == ["engine_1"]
    assert not any(backend.retired for backend in backends.values())
    assert pool.list_requests("in", "COMPLETED")[0]["removed_engines"] == []

    admitted = {pool.admit(rid): rid for rid in ("a", "b", "c")}
    _, shrink_id = pool.reserve("in", 0, 10, engine_urls=urls, force=True)
    pool.execute(shrink_id, bring_up)
    result = pool.status("in", shrink_id)
    assert result["status"] == "COMPLETED"
    assert result["removed_engines"] == ["engine_1"]
    assert result["current_replicas"] == 2
    assert backends[1].retired and backends[1].forced and not backends[2].retired
    assert pool.finish(admitted[EXTRA], uncertain=True)
    assert not pool.finish(admitted[third])
    assert {pool.admit("after-one"), pool.admit("after-two")} == {BASELINE, third}


def test_scale_in_reports_failure_if_any_selected_replica_cannot_be_released():
    pool = GenRMElasticPool(1, {0: BASELINE})

    class SlowBackend(Backend):
        def retire_elastic(self, deadline: float, **options) -> None:
            raise TimeoutError("shutdown not yet confirmed")

    def bring_up(replica, _deadline):
        replica.pool = SlowBackend() if replica.rank == 1 else Backend()
        replica.endpoint = ("judge-b", 16500 + replica.rank)

    _, expand_id = pool.reserve("out", 3, 10)
    pool.execute(expand_id, bring_up)
    _, shrink_id = pool.reserve("in", 1, 10)
    pool.execute(shrink_id, bring_up)
    result = pool.status("in", shrink_id)
    assert result["status"] == "FAILED"
    assert result["removed_engines"] == ["engine_2"]
    assert result["failed_engines"] == ["engine_1"]
    assert pool.needs_cleanup()


def test_lost_scoring_response_fences_and_retires_when_recovery_unconfirmed():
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


def test_force_scale_in_can_release_an_already_fenced_replica():
    pool = GenRMElasticPool(1, {0: BASELINE})

    class StalledBackend(Backend):
        def retire_elastic(self, deadline: float, *, drain: bool, fence: bool, force: bool) -> None:
            if not force:
                raise TimeoutError("server stopped responding")
            super().retire_elastic(deadline, drain=drain, fence=fence, force=force)

    backend = StalledBackend()

    def bring_up(replica, _deadline):
        replica.pool = backend
        replica.endpoint = EXTRA

    _, expand_id = pool.reserve("out", 2, 10)
    pool.execute(expand_id, bring_up)
    assert pool.admit("baseline") == BASELINE
    assert pool.admit("lost-response") == EXTRA
    pool.finish("lost-response", uncertain=True)
    pool.retry_cleanup()
    assert pool.needs_cleanup()

    receipt, shrink_id = pool.reserve("in", 0, 10, engine_urls=("http://judge-b:16500",), force=True)
    assert receipt["status"] == "PENDING"
    assert receipt["target_replicas"] == 1
    pool.execute(shrink_id, bring_up)
    assert pool.status("in", shrink_id)["removed_engines"] == ["engine_1"]
    assert backend.forced and pool.describe()["draining_replicas"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "draining"),
    [(httpx.PoolTimeout, 0), (httpx.ConnectTimeout, 0), (httpx.ConnectError, 0), (httpx.ReadTimeout, 1)],
)
async def test_scoring_transport_error_only_retires_replica_if_request_may_have_arrived(error_type, draining):
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, expand_id = pool.reserve("out", 2, 10)
    pool.execute(expand_id, prepare)
    assert pool.admit("warmup") == BASELINE
    pool.finish("warmup")

    async def admit(request_id):
        return pool.admit(request_id)

    async def finish(request_id, uncertain):
        return pool.finish(request_id, uncertain=uncertain)

    manager = SimpleNamespace(
        admit_genrm_request=SimpleNamespace(remote=admit),
        finish_genrm_request=SimpleNamespace(remote=finish),
    )

    def fail_before_response(request):
        raise error_type("injected HTTP failure", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_before_response)) as client:
        with pytest.raises(error_type):
            async with genrm_request_lease(manager) as lease:
                assert (lease.host, lease.port) == EXTRA
                lease.dispatched = True
                await client.post(f"{lease.url}/generate")

    result = pool.describe()
    assert result["active_requests"] == 0
    assert result["draining_replicas"] == draining
    assert result["current_replicas"] == 2 - draining


def test_forced_shutdown_retires_extra_even_with_an_in_flight_lease(monkeypatch):
    pool = GenRMElasticPool(1, {0: BASELINE})
    backend = Backend()

    def bring_up(replica, _deadline):
        replica.pool = backend
        replica.endpoint = EXTRA

    _, expand_id = pool.reserve("out", 2, 10)
    pool.execute(expand_id, bring_up)
    assert pool.admit("warmup") == BASELINE
    pool.finish("warmup")
    assert pool.admit("in-flight") == EXTRA

    waiting = Event()
    original_wait_for = pool._condition.wait_for

    def wait_for(predicate, *, timeout):
        waiting.set()
        return original_wait_for(predicate, timeout=timeout)

    monkeypatch.setattr(pool._condition, "wait_for", wait_for)
    _, shrink_id = pool.reserve("in", 1, 10)
    with ThreadPoolExecutor(max_workers=1) as executor:
        active_shrink = executor.submit(pool.execute, shrink_id, bring_up)
        try:
            assert waiting.wait(2)
            pool.stop_admission()
            active_shrink.result(timeout=2)
            assert pool.status("in", shrink_id)["status"] == "FAILED"

            pool.close(force=True)
            assert backend.retired and backend.forced
            assert pool.describe()["draining_replicas"] == 0
        finally:
            interrupted = pool.finish("in-flight")
    assert interrupted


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


def test_genrm_unknown_requests_recover_only_after_last_lease_and_backend_fence():
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, op = pool.reserve("out", 2, 30)
    recovered = []

    class Recoverable(Backend):
        def recover_elastic(self, request_ids, deadline):
            recovered.append(set(request_ids))
            return True

    backend = Recoverable()

    def start(replica, deadline):
        replica.pool, replica.endpoint = backend, EXTRA

    pool.execute(op, start)
    for key in ("first", "second", "last"):
        assert pool.admit(key + "-base") == BASELINE
        pool.finish(key + "-base")
        assert pool.admit(key) == EXTRA
    pool.finish("first", uncertain=True)
    pool.finish("second", uncertain=True)
    pool.retry_cleanup()
    assert not recovered and not backend.retired
    assert pool.describe()["current_replicas"] == 1
    pool.finish("last")
    pool.retry_cleanup()
    assert recovered == [{"first", "second"}]
    assert not backend.retired and pool.describe()["draining_replicas"] == 0
    assert pool.admit("next") == BASELINE
    assert pool.admit("back") == EXTRA


def test_genrm_recovery_cannot_reopen_admission_during_shutdown():
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, op = pool.reserve("out", 2, 30)
    started, release = Event(), Event()

    class BlockingBackend(Backend):
        def recover_elastic(self, request_ids, deadline):
            started.set()
            assert release.wait(3)
            return True

    backend = BlockingBackend()

    def start(replica, deadline):
        replica.pool, replica.endpoint = backend, EXTRA

    pool.execute(op, start)
    pool.admit("baseline")
    assert pool.admit("lost") == EXTRA
    pool.finish("lost", uncertain=True)
    with ThreadPoolExecutor(max_workers=1) as ex:
        task = ex.submit(pool.retry_cleanup)
        try:
            assert started.wait(3)
            pool.stop_admission()
        finally:
            release.set()
        task.result(timeout=3)
    assert pool.describe()["current_replicas"] == 1
    assert backend.retired and backend.fenced


@pytest.mark.parametrize("phase", ["before_shrink", "noop_shrink", "during_expand", "after_expand"])
def test_recovery_cannot_exceed_absolute_replica_target(phase):
    pool = GenRMElasticPool(1, {0: BASELINE})
    _, initial = pool.reserve("out", 2, 30)
    backend = Backend()
    backend.recover_elastic = lambda ids, deadline: True

    def start(replica, deadline):
        replica.pool, replica.endpoint = backend, EXTRA

    pool.execute(initial, start)
    pool.admit("first")
    assert pool.admit("lost") == EXTRA
    pool.finish("first")
    if phase == "before_shrink":
        _, shrink = pool.reserve("in", 1, 30)
    pool.finish("lost", uncertain=True)

    if phase == "noop_shrink":
        assert pool.reserve("in", 1, 30)[0]["status"] == "NOOP"
    if phase in {"before_shrink", "noop_shrink"}:
        if phase == "before_shrink":
            pool.execute(shrink, prepare)
        pool.retry_cleanup()
        assert pool.describe()["current_replicas"] == 1 and backend.retired
        return

    def replace(replica, deadline):
        if phase == "during_expand":
            pool.retry_cleanup()
        replica.pool, replica.endpoint = Backend(), ("judge-c", 17000)

    _, expansion = pool.reserve("out", 2, 30)
    pool.execute(expansion, replace)
    pool.retry_cleanup()
    assert pool.describe()["current_replicas"] == 2
    assert pool.status("out", expansion)["status"] == "ACTIVE"
    assert pool.describe()["draining_replicas"] == 0
