# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Acceptance-scenario tests for weight version tracking metrics and span
isolation."""

from __future__ import annotations

import asyncio
import dataclasses
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from relax.agentic.observability import SessionObservation
from relax.agentic.pipeline import SessionExportTransport
from relax.agentic.pipeline.runtime import BackendGenerateResult
from relax.agentic.runner.ipc import SessionOutput
from relax.agentic.session.service import (
    AgenticSessionShard,
    GroupOwnership,
    ResidentGroup,
    SessionPhase,
    _SessionRecord,
    _SessionResultCell,
)
from relax.agentic.session.state import InflightRequest, RequestKind, SessionForest
from relax.utils.agentic_obs.version_audit import compute_sample_stats
from relax.utils.types import WeightVersionSpan
from tests.cpu.agentic import helpers


def _shard_new():
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = SimpleNamespace(fully_async=True, partial_rollout=False, use_rollout_routing_replay=False)
    return shard


def _requeue_ir(abort_count: int = 0, prefix=(300,), request_id: str = "r1") -> InflightRequest:
    return InflightRequest(
        request_id=request_id,
        parent_state_hash="hash",
        rollout_id=0,
        kind=RequestKind.FRESH,
        abort_count=abort_count,
        waiter=asyncio.get_running_loop().create_future(),
        wall_started_at=0.0,
        pending_token_delta=list(prefix),
    )


def _router_recovery_shard():
    shard = _shard_new()
    shard.args = SimpleNamespace(
        fully_async=True,
        partial_rollout=False,
        partial_rollout_max_aborted_count=None,
        use_slime_router=False,
        router_cb_timeout_duration_secs=0,
        use_rollout_routing_replay=False,
    )
    shard._train_generation_open = True
    shard._state_revision = 0
    shard._state_changed = asyncio.Event()
    group = ResidentGroup(rollout_mode="train", group_id="g1", result_cells={}, sessions=[])
    group.ownership = GroupOwnership.RUNTIME
    session = _SessionRecord(
        group=group, session_id="s1", session_sampling_params={}, result_cell=_SessionResultCell()
    )
    session.forest = SessionForest
    group.sessions.append(session)
    group.result_cells[session.session_id] = session.result_cell
    shard._groups = {group.group_id: group}
    shard._set_runtime_timeouts_active = AsyncMock()
    shard._dispatch_queued_irs_locked = lambda _session: None
    shard._notify_state_change = lambda _group=None: None

    @asynccontextmanager
    async def no_lease(*_args):
        yield

    shard._admission_lease = no_lease
    shard._sglang_request_permit = no_lease
    ir = _requeue_ir(prefix=(300,))
    ir.sampling_params = {"max_new_tokens": 8}
    session.live_irs.add(ir)
    return shard, group, session, ir


def _finalize_fixture():
    """Shard wired for ``_finalize_terminal_session``: recorder, session
    records, and a Session whose first-round response is already committed.

    The agent-process stand-in carries the terminal ``SessionOutput`` the
    finalize path reads; the trajectory recorder counts real records so an
    orphan export (the P1 regression) is observable as a non-empty list.
    """

    shard, group, session, _ = _router_recovery_shard()
    shard.args.agentic_reasoning_parser = None
    shard.args.agentic_tool_call_parser = None
    shard.args.agentic_native_replay_dir = None
    shard._generation_backend = SimpleNamespace(tokenizer=helpers.FakeTokenizer())
    session.observation = SessionObservation()
    recorded: list[dict] = []
    shard._trajectory_recorder = SimpleNamespace(
        enabled=True,
        next_sample_export_id=lambda: 1,
        record=lambda **kwargs: recorded.append(kwargs),
    )
    shard._session_records = {session.session_id: session}
    shard._schedule_agent_cleanup = lambda _session, _outcome=None: None

    forest, observation = helpers.forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    first = InflightRequest(
        request_id="r1",
        parent_state_hash=observation.state_hash,
        rollout_id=0,
        kind=RequestKind.FRESH,
        abort_count=0,
        waiter=asyncio.get_running_loop().create_future(),
        wall_started_at=0.0,
        pending_token_delta=[],
    )
    first.sampling_params = {"max_new_tokens": 8}
    session.live_irs.add(first)
    session.observation.begin_call("r1")
    shard._apply_generate_result(first, _result([97], "stop", "2"))
    first.pending_status = "completed"
    shard._terminal_response_locked(session=session, ir=first, finish_type="stop")
    session.resources = SimpleNamespace(
        process=SimpleNamespace(output=SessionOutput(metadata={}, reward=0.5, records=()))
    )
    return shard, group, session, first, recorded


def _result(tokens, finish_type, weight_version):
    meta_info = {"prompt_tokens": 1}
    if weight_version is not None:
        meta_info["weight_version"] = weight_version
    return BackendGenerateResult(
        new_tokens=list(tokens),
        new_log_probs=[-0.5] * len(tokens),
        finish_type=finish_type,
        meta_info=meta_info,
        elapsed=0.1,
        new_topk_token_ids=np.array([[t, 100] for t in tokens], dtype=np.int32) if tokens else None,
        new_topk_log_probs=np.array([[-0.5, -2.0] for _ in tokens], dtype=np.float32) if tokens else None,
    )


def test_acceptance_6_tool_wait_two_weight_updates_reproducible_example():
    """Reproducible example: per-turn token provenance and consumption age when
    two weight updates land during the agent's tool waits.

    Timeline: v1 generates turn 1's resp (2 tokens) -> tool wait -> v2 released
    -> v3 generates turn 2's resp (3 tokens) -> wait -> v4, v5 released ->
    training consumes the sample (current=5).
    """
    spans = [
        WeightVersionSpan(version="1", token_start=0, token_end=2, attempt_seq=0),
        WeightVersionSpan(version="3", token_start=2, token_end=5, attempt_seq=0),
    ]
    stats = compute_sample_stats(
        [dataclasses.asdict(span) for span in spans],
        consumed_weight_version="5",
        effective_ranges=[(0, 5)],
    )
    # Per-turn provenance: turn 1 from v1 (age 5-1=4), turn 2 from v3 (age 5-3=2).
    assert stats["oldest_version"] == "1"
    assert stats["newest_version"] == "3"
    assert stats["generation_span"] == 2  # generation crossed v1 -> v3
    assert stats["oldest_lag"] == 4
    assert stats["newest_lag"] == 2
    assert stats["newest_lag"] == 2  # age of the newest segment: 5-3
    assert stats["token_weighted_lag"] == (4 * 2 + 2 * 3) / 5  # 2.8
    assert stats["known_token_count"] == 5
    assert stats["unknown_token_count"] == 0


def test_metric_distinction_generation_span_vs_consumption_lag():
    """Metric distinction: generation_span and the consumption lags stay
    numerically separate (acceptance criterion 4)."""
    spans = [
        {"version": "2", "token_start": 0, "token_end": 1, "attempt_seq": 0},
        {"version": "4", "token_start": 1, "token_end": 2, "attempt_seq": 0},
    ]
    stats = compute_sample_stats(spans, consumed_weight_version="10", effective_ranges=[(0, 2)])
    assert stats["generation_span"] == 2  # generation crossed two versions (4-2)
    assert stats["oldest_lag"] == 8  # consumption lag (oldest): 10-2
    assert stats["newest_lag"] == 6
    # The newest segment's age IS newest_lag; the post-generation wait (which
    # needs the release in force when generation finished) is a separate column.
    assert stats["generation_span"] != stats["oldest_lag"] != stats["newest_lag"]


async def test_cancelled_ir_spans_never_reach_any_stream():
    """Acceptance criterion 2: cancelled or replaced segments never enter the
    stats.

    Once the session drops an IR, its pending spans vanish with it — no code
    path writes them into any forest node. A control IR's spans commit
    normally.
    """
    shard, _group, session, ir = _router_recovery_shard()
    # Control IR: commits normally, spans land on the resp node.
    shard.args.agentic_reasoning_parser = None
    shard.args.agentic_tool_call_parser = None
    shard._generation_backend = SimpleNamespace(tokenizer=helpers.FakeTokenizer())
    forest, observation = helpers.forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    ir.pending_token_delta = []
    shard._apply_generate_result(ir, _result([97], "stop", "2"))
    ir.pending_status = "completed"
    shard._terminal_response_locked(session=session, ir=ir, finish_type="stop")
    leaf = session.resp_state_hash_by_request_id[ir.request_id]
    committed_spans = session.forest.nodes_by_hash[leaf].weight_version_spans
    assert committed_spans == [WeightVersionSpan(version="2", token_start=0, token_end=1, attempt_seq=0)]
    # Dropped IR: accumulates a pending span, then the session drops it (no referrer).
    dropped = _requeue_ir(request_id="r2", prefix=())
    dropped.sampling_params = {"max_new_tokens": 8}
    session.live_irs.add(dropped)
    shard._apply_generate_result(dropped, _result([97], "abort", "1"))
    assert len(dropped.pending_weight_version_spans) == 1
    session.live_irs.discard(dropped)
    dropped = None
    # The drop path writes no node: only the control IR's spans exist in the forest.
    for node in session.forest.nodes_by_hash.values():
        if node is session.forest.nodes_by_hash[leaf]:
            assert node.weight_version_spans == committed_spans
        else:
            assert node.weight_version_spans == []


async def test_late_reply_during_finalize_query_is_rejected_by_finalizing_phase():
    """The completion-stamp query must not keep the Session's commit window
    open.

    owner (yuanlehome, 2026-12-14, P1): while ``_finalize_terminal_session`` was
    awaiting the bounded stamp RPC the Session stayed ACTIVE, so a second round's
    response landing during that wait still passed ``is_current`` and committed
    into the Forest — with observation on, the export could flip from the agent's
    truncated first-round outcome to ``completed`` with the second round's tokens.
    The window must close (FINALIZING) before the query goes out, under the lock.

    The second round starts while the Session is ACTIVE and parks inside a real
    ``generate`` call; finalize closes the window and hangs in the stamp query;
    the parked reply then lands and must be rejected on the runner's
    ``is_current`` path. The exported tokens/mask/final state are the
    first-round outcome, proven through the real ``SessionExportTransport``.
    """
    shard, _group, session, first, recorded = _finalize_fixture()
    leaf = session.resp_state_hash_by_request_id[first.request_id]

    # A second-round IR starts now, while the Session is still ACTIVE, and
    # parks inside a real backend generate call.
    second = InflightRequest(
        request_id="r2",
        parent_state_hash=leaf,
        rollout_id=0,
        kind=RequestKind.FRESH,
        abort_count=0,
        waiter=asyncio.get_running_loop().create_future(),
        wall_started_at=0.0,
        pending_token_delta=[],
    )
    second.sampling_params = {"max_new_tokens": 8}
    session.live_irs.add(second)
    session.observation.begin_call("r2")
    generate_entered = asyncio.Event()
    generate_release = asyncio.Event()

    async def generate(**_kwargs):
        generate_entered.set()
        await generate_release.wait()
        return _result([98, 99], "stop", "9")

    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=helpers.FakeTokenizer())
    second_task = asyncio.create_task(shard._run_ir(session, second))
    second.runner_task = second_task
    await asyncio.wait_for(generate_entered.wait(), 2)

    # Finalize closes the commit window, then hangs in the stamp query.
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hanging_status():
        entered.set()
        await release.wait()
        return {"default_version": "4"}

    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=hanging_status))
    finalize_task = asyncio.ensure_future(shard._finalize_terminal_session(session))
    await asyncio.wait_for(entered.wait(), 2)

    # The commit window is provably closed while the query is in flight.
    async with session.lock:
        assert session.phase is SessionPhase.FINALIZING

    # The parked second-round reply lands on the real runner result path; it
    # must be rejected instead of committing the second round's tokens.
    generate_release.set()
    assert await asyncio.wait_for(second_task, 2) is None  # the runner bailed at its phase check
    assert second.pending_weight_version_spans == []  # the v9 reply was never accepted

    release.set()
    await asyncio.wait_for(finalize_task, 2)

    # The export is the first-round outcome, through the real publish path.
    payload = session.result_cell.payload
    assert isinstance(payload, SessionExportTransport)
    sample_payload = payload.exports[0]["sample_payload"]
    assert list(sample_payload["tokens"]) == [112, 97]
    assert list(sample_payload["loss_mask"]) == [1]
    assert sample_payload["weight_versions"] == ["2"]
    assert sample_payload["metadata"]["agentic_trace"]["terminal_status"] == "completed"
    assert len(recorded) == 1  # one trajectory for the first round only
    node = session.forest.nodes_by_hash[leaf]
    assert node.weight_version_spans == [WeightVersionSpan(version="2", token_start=0, token_end=1, attempt_seq=0)]


async def test_finalize_after_group_drop_during_stamp_query_keeps_the_dropped_result():
    """A group drop racing the stamp query must own the Session's result.

    owner review (2026-12-15, P1): the stamp query releases ``session.lock``,
    and while it is in flight ``_drop_group`` can finish the Session (publish
    ``None``, detach it from the group, start its finish task) and schedule
    cleanup that clears ``resources`` and ``forest``. Re-acquiring the lock
    without re-checking that terminal state let finalize crash on the cleared
    resources (turning a normal controlled drop into a fatal
    ``RuntimeGroupError`` in eager mode) or write an orphan trajectory no
    later drop could mark failed.
    """

    shard, group, session, _first, recorded = _finalize_fixture()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hanging_status():
        entered.set()
        await release.wait()
        return {"default_version": "4"}

    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=hanging_status))
    finalize_task = asyncio.ensure_future(shard._finalize_terminal_session(session))
    await asyncio.wait_for(entered.wait(), 2)
    assert session.phase is SessionPhase.FINALIZING

    # A controlled drop finishes the Session while finalize is parked in the
    # stamp query: the drop publishes its own result and detaches the Session.
    await shard._finish_session(session, None, failure=("group_discarded", "selection", "dropped"))
    assert session.result_cell.terminal
    assert session not in group.sessions
    assert session.finish_task is not None

    release.set()
    await asyncio.wait_for(finalize_task, 2)

    # The drop's result stands: no second publish, no orphan trajectory, and
    # no export crash on the drop's state.
    assert session.result_cell.dropped
    assert len(recorded) == 0
