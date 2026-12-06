# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Retired exports and recorder finalization across real Shard cleanup
retries."""

import asyncio
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from relax.agentic.observability import SessionObservation
from relax.agentic.pipeline import SessionExportTransport
from relax.agentic.session import service
from relax.agentic.session.service import AgenticSessionShard, ResidentGroup, _SessionRecord, _SessionResultCell
from tests.cpu.agentic.test_session_close_control_retry import SID, make_backend


async def until(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.001)


def shard_session(backend):
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = SimpleNamespace(agentic_session_lifecycle=True, agentic_native_replay_dir="enabled")
    shard._closed = False
    shard._agent_cleanup_tasks, shard._permit_cleanup_tasks = set(), set()
    shard._inflight_exports = set()
    shard._export_executor = ThreadPoolExecutor(max_workers=1)
    shard._pending_backend_cleanups = {}
    shard._lifecycle_close_count = shard._lifecycle_close_failure_count = 0
    shard._state_revision, shard._state_changed = 0, asyncio.Event()
    shard._generation_backend = backend
    shard._trajectory_recorder = SimpleNamespace(record_session=Mock(), aclose=AsyncMock())
    cell = _SessionResultCell()
    group = ResidentGroup("train", "g", {SID: cell}, [])
    session = _SessionRecord(group, SID, {}, cell, observation=SessionObservation())
    group.sessions.append(session)
    shard._groups, shard._session_records = {"g": group}, {SID: session}
    return shard, group, session


@pytest.mark.asyncio
async def test_cleanup_retries_release_delivered_exports_and_observe_terminal_once(monkeypatch):
    retry_entered, retry_allowed = asyncio.Event(), asyncio.Event()
    calls = 0

    async def close_session(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return False
        retry_entered.set()
        await retry_allowed.wait()
        return True

    backend = SimpleNamespace(close_session=close_session, record_session_outcome=Mock())
    shard, group, session = shard_session(backend)
    monkeypatch.setattr(service, "_BACKEND_CLEANUP_RETRY_SECONDS", 0.01)
    outcome = SessionExportTransport(
        ({"name": "answer", "sample_payload": {"tokens": list(range(10000)), "metadata": {}, "reward": 1.0}},)
    )
    reference = weakref.ref(outcome)
    try:
        await shard._finish_session(session, outcome)
        assert group.result_cells[SID].take() is outcome
        del outcome
        await asyncio.wait_for(retry_entered.wait(), 3)
        gc.collect()
        assert reference() is None, "a cleanup retry retained the delivered training payload"
        assert backend.record_session_outcome.call_count == 1
        terminal = [c for c in shard._trajectory_recorder.record_session.call_args_list if c.kwargs.get("is_terminal")]
        assert len(terminal) == 1 and terminal[0].kwargs["status"] == "completed"
        retry_allowed.set()
        await until(lambda: not shard._agent_cleanup_tasks)
        assert backend.record_session_outcome.call_count == 1
        terminal = [c for c in shard._trajectory_recorder.record_session.call_args_list if c.kwargs.get("is_terminal")]
        assert len(terminal) == 1
    finally:
        shard._closed = True
        retry_allowed.set()
        if session.cleanup_retry is not None:
            session.cleanup_retry.cancel()
        if shard._agent_cleanup_tasks:
            await asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True)


@pytest.mark.asyncio
async def test_shutdown_allows_complete_final_three_window_close(monkeypatch):
    import relax.agentic.pipeline.runtime as runtime

    calls, cancelled = 0, []

    async def transport(request):
        nonlocal calls
        calls += 1
        if calls <= 2:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(calls)
        await asyncio.sleep(0.6)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        backend = make_backend(runtime, client, ["http://worker:8000"])
        backend.shutdown = AsyncMock()
        shard, _group, session = shard_session(backend)
        shard.args.agentic_native_replay_dir = None
        # A retired Session still owns its unconfirmed close target.
        shard._groups.clear()
        shard._session_records.clear()
        shard._pending_backend_cleanups[SID] = session
        await shard._shutdown()
        assert calls == 3 and len(cancelled) == 2
        assert not shard._pending_backend_cleanups
        backend.shutdown.assert_awaited_once()
        shard._trajectory_recorder.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_unconfirmed_shutdown_finalizes_recorders_and_keeps_backend_ownership():
    native = SimpleNamespace(close=Mock())
    backend = SimpleNamespace(close_session=AsyncMock(return_value=False), shutdown=AsyncMock(), _native_replay=native)
    shard, _group, session = shard_session(backend)
    shard.args.agentic_native_replay_dir = None
    shard._groups.clear()
    shard._session_records.clear()
    shard._pending_backend_cleanups[SID] = session
    with pytest.raises(service.RuntimeGroupError, match="retain request and version ownership"):
        await shard._shutdown()
    shard._trajectory_recorder.aclose.assert_awaited_once()
    native.close.assert_called_once()
    backend.shutdown.assert_not_awaited()
    assert SID in shard._pending_backend_cleanups


class _ObservedReceipt(asyncio.Future):
    """External resource proof that signals when cleanup starts waiting for
    it."""

    def __init__(self):
        super().__init__()
        self.entered = asyncio.Event()

    def add_done_callback(self, callback, *, context=None):
        self.entered.set()
        return super().add_done_callback(callback, context=context)


def _shard_with_resource_receipts(count):
    native = SimpleNamespace(close=Mock())
    backend = SimpleNamespace(shutdown=AsyncMock(), _native_replay=native)
    shard, _, _ = shard_session(backend)
    shard._groups.clear()
    shard._session_records.clear()
    shard._resource_release_receipts = {}
    receipts = []
    for index in range(count):
        proof = _ObservedReceipt()
        group = ResidentGroup("train", f"g{index}", {}, [], requires_resource_release=True)
        group.resource_cleanup_tasks.add(proof)
        shard._groups[group.group_id] = group
        receipts.append(proof)
    return shard, backend, native, receipts


@pytest.mark.asyncio
async def test_shutdown_starts_all_group_cleanup_before_waiting_for_resource_receipts():
    shard, backend, _, receipts = _shard_with_resource_receipts(3)
    groups = tuple(shard._groups.values())
    shutdown = asyncio.create_task(shard._shutdown())
    try:
        await asyncio.wait_for(asyncio.gather(*(proof.entered.wait() for proof in receipts)), timeout=3)
        assert not shutdown.done()
        for proof in receipts:
            proof.set_result(None)
        await asyncio.wait_for(shutdown, timeout=3)
        assert not shard._groups
        backend.shutdown.assert_awaited_once()
        shard._trajectory_recorder.aclose.assert_awaited_once()
    finally:
        for proof in receipts:
            if not proof.done():
                proof.set_result(None)
        await asyncio.gather(
            shutdown, *(g.drop_task for g in groups if g.drop_task is not None), return_exceptions=True
        )


@pytest.mark.asyncio
async def test_shutdown_deadline_finalizes_recorders_without_releasing_unconfirmed_group_owners(monkeypatch):
    monkeypatch.setattr(service, "_RESOURCE_CLEANUP_TIMEOUT_S", 0.05)
    monkeypatch.setattr(service, "_SHUTDOWN_CLEANUP_GRACE_S", 0.05)
    shard, backend, native, receipts = _shard_with_resource_receipts(3)
    groups = tuple(shard._groups.values())
    try:
        with pytest.raises(service.RuntimeGroupError, match="retain request and version ownership"):
            await asyncio.wait_for(shard._shutdown(), timeout=2)
        assert shard._groups
        shard._trajectory_recorder.aclose.assert_awaited_once()
        native.close.assert_called_once()
        backend.shutdown.assert_not_awaited()
    finally:
        for proof in receipts:
            if not proof.done():
                proof.set_result(None)
        await asyncio.gather(*(g.drop_task for g in groups if g.drop_task is not None), return_exceptions=True)
