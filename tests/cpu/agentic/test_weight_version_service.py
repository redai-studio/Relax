# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for weight version span capture at the Session service layer."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np

from relax.agentic.observability import ShardTrajectoryRecorder
from relax.agentic.pipeline.runtime import BackendGenerateResult
from relax.agentic.session import service as service_module
from relax.agentic.session.service import (
    AgenticSessionShard,
    GroupOwnership,
    ResidentGroup,
    _SessionRecord,
    _SessionResultCell,
)
from relax.agentic.session.state import InflightRequest, RequestKind, SessionForest
from relax.engine.lora_versions.manager import LoRAVersionManager
from relax.engine.lora_versions.runtime import LoRAVersionRuntime
from relax.utils.agentic_obs.version_audit import compute_sample_stats
from relax.utils.types import WeightVersionSpan
from tests.cpu.agentic import helpers
from tests.cpu.engine.lora_versions.test_manager import ENGINES, publish


def _shard_new():
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = SimpleNamespace(fully_async=True, partial_rollout=False, use_rollout_routing_replay=False)
    return shard


def _requeue_ir(abort_count: int = 0, prefix=(300,)) -> InflightRequest:
    return InflightRequest(
        request_id="r1",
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


def _committed(shard, session, ir):
    """Commit the terminal state and return (resp_node, sample)."""
    leaf = session.resp_state_hash_by_request_id[ir.request_id]
    return session.forest.nodes_by_hash[leaf], session.forest.build_sample(
        leaf_state_hash=leaf, tokenizer=helpers.FakeTokenizer()
    )


def _completion_version_shard():
    """Shard with just the fields `_completion_weight_version` reads."""
    shard = _shard_new()
    cell = _SessionResultCell()
    group = ResidentGroup(rollout_mode="train", group_id="g1", result_cells={}, sessions=[])
    session = _SessionRecord(group=group, session_id="s1", session_sampling_params={}, result_cell=cell)
    group.sessions.append(session)
    group.result_cells[session.session_id] = cell
    return shard, session


def _runtime_host():
    """A real LoRAVersionRuntime status surface over a real empty ledger."""
    host = LoRAVersionRuntime.__ray_metadata__.modified_class()
    manager = LoRAVersionManager(ENGINES)
    manager.register_shard("s", "s0")
    host._publisher = SimpleNamespace(manager=manager)
    return host, manager


async def test_completion_weight_version_skips_rpc_when_observability_off():
    # The completion version only feeds trajectory auditing; with dumping off
    # the query would be a pure extra RPC on the finalize path.
    shard, session = _completion_version_shard()
    shard._trajectory_recorder = ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    assert not shard._trajectory_recorder.enabled
    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=AsyncMock()))
    assert await shard._completion_weight_version(session) is None
    shard._lora_runtime.status.remote.assert_not_awaited()


async def test_completion_weight_version_returns_none_on_hung_rpc(monkeypatch):
    # A queued or slow status reply must not delay the normal export: past the
    # bound the boundary exports as unknown, same as an RPC failure.
    monkeypatch.setattr(service_module, "_COMPLETION_VERSION_TIMEOUT_S", 0.05)
    shard, session = _completion_version_shard()
    shard._trajectory_recorder = SimpleNamespace(enabled=True)  # Only the gate is exercised here.
    hung = asyncio.get_running_loop().create_future()
    # status.remote() is sync in Ray and returns an awaitable ObjectRef.
    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=Mock(return_value=hung)))
    started = time.monotonic()
    assert await shard._completion_weight_version(session) is None
    assert time.monotonic() - started < 1.0
    shard._lora_runtime.status.remote.assert_called_once()


async def test_completion_stamp_reads_the_release_ledger_at_the_event(tmp_path):
    """Use the release published during the final tool call for the stamp.

    The final segment generates at v3; v4 is published while the Session's last
    tool call is still returning (no new attempt exists to echo it); training
    consumes at v5. The completion stamp is the ledger value read through the
    real runtime status — v4, not the last attempt's v3 — so the audit reports
    the wait as 1 while the newest segment is 2 releases old. The reply comes
    from the real ``LoRAVersionRuntime.status`` over a real
    ``LoRAVersionManager`` ledger, not a canned dict: a stamp taken from
    anywhere else (the attempt label, the engine probe) cannot produce "4"
    here.
    """

    shard, session = _completion_version_shard()
    shard._trajectory_recorder = ShardTrajectoryRecorder(
        SimpleNamespace(dump_agentic_obs=str(tmp_path), agentic_obs_run_id="run_test", dump_agentic_obs_media=False),
        shard_ordinal=0,
    )
    assert shard._trajectory_recorder.enabled
    # Real capture path: one attempt that generated at v3 (the last attempt;
    # the v4 publication happens after it, during the tool return).
    ir = _requeue_ir()
    shard._apply_generate_result(ir, _result([97], "stop", "3"), session=session)
    # A real publication ledger holding v4, read through the real status code.
    host, manager = _runtime_host()
    publish(manager, 4)
    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=lambda: host.status()))
    completion = await shard._completion_weight_version(session)
    assert completion == "4"  # the ledger value where the finalize marker lands

    stats = compute_sample_stats(
        [dataclasses.asdict(span) for span in ir.pending_weight_version_spans],
        consumed_weight_version="5",
        effective_ranges=[(0, 1)],
        completion_weight_version=completion,
    )
    assert stats["newest_lag"] == 2  # 5 - 3: includes the tool-wait release
    assert stats["post_generation_lag"] == 1  # 5 - 4: the wait past the boundary


async def test_completion_stamp_carries_a_commit_that_races_the_marker(tmp_path):
    """A commit landing inside the marker's transit is part of the boundary.

    The finalize marker is one status RPC, so a release committing between the
    Session's completion event and the actor-side read falls on the same
    sortable edge as the stamp: the boundary is defined where the marker meets
    the ledger, not at the Session's local entry instant, and no cross-process
    clock comparison is involved. Interleaved with a real event, the v5 commit
    lands before the read executes and the stamp reads v5 — the declared
    bounded approximation, not a misjudged value.
    """

    shard, session = _completion_version_shard()
    shard._trajectory_recorder = ShardTrajectoryRecorder(
        SimpleNamespace(dump_agentic_obs=str(tmp_path), agentic_obs_run_id="run_test", dump_agentic_obs_media=False),
        shard_ordinal=0,
    )
    assert shard._trajectory_recorder.enabled
    # One attempt generated at v3; the ledger holds v4 when finalize enters.
    ir = _requeue_ir()
    shard._apply_generate_result(ir, _result([97], "stop", "3"), session=session)
    host, manager = _runtime_host()
    publish(manager, 4)
    gated = asyncio.Event()
    # The read gate signals once the status RPC is actually waiting, so the v5
    # commit below provably lands after the RPC started waiting and before the
    # ledger is read — not merely before the submission coroutine ran.
    entered = asyncio.Event()

    async def read_after_the_commit():
        # Read the ledger only after the racing publication commits: the gate
        # proves the v5 commit precedes the status read, so the stamp of v5 is
        # the declared boundary where the marker meets the ledger.
        entered.set()
        await gated.wait()
        return await host.status()

    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=read_after_the_commit))
    read_task = asyncio.ensure_future(shard._completion_weight_version(session))
    await asyncio.wait_for(entered.wait(), 2.0)  # the status RPC is waiting at the gate
    publish(manager, 5)
    gated.set()
    completion = await asyncio.wait_for(read_task, 2.0)
    assert completion == "5"  # the boundary is the marker's arrival at the ledger

    stats = compute_sample_stats(
        [dataclasses.asdict(span) for span in ir.pending_weight_version_spans],
        consumed_weight_version="5",
        effective_ranges=[(0, 1)],
        completion_weight_version=completion,
    )
    assert stats["newest_lag"] == 2  # 5 - 3: bound from the newest segment
    assert stats["post_generation_lag"] == 0  # from the marker's arrival, v5 was already in force


async def test_completion_stamp_is_unknown_when_the_status_has_no_default(tmp_path):
    # A status reply without a default_version (no publisher, bare shape)
    # leaves the boundary unknown; nothing else may stand in for the ledger.
    shard, session = _completion_version_shard()
    shard._trajectory_recorder = ShardTrajectoryRecorder(
        SimpleNamespace(dump_agentic_obs=str(tmp_path), agentic_obs_run_id="run_test", dump_agentic_obs_media=False),
        shard_ordinal=0,
    )
    assert shard._trajectory_recorder.enabled
    shard._lora_runtime = SimpleNamespace(status=SimpleNamespace(remote=AsyncMock(return_value={})))
    assert await shard._completion_weight_version(session) is None


async def test_apply_generate_result_records_span_per_attempt():
    shard, _group, session, ir = _router_recovery_shard()
    # Span coordinates start at the pending tokens already accumulated before
    # this attempt; drop the fixture's 300-token prefix so the first attempt
    # starts at 0 (otherwise its first span would start at 1).
    ir.pending_token_delta = []
    shard._apply_generate_result(ir, _result([97, 98], "abort", "1"))
    shard._apply_generate_result(ir, _result([99], "stop", "3"))
    assert ir.pending_weight_version_spans == [
        WeightVersionSpan(version="1", token_start=0, token_end=2, attempt_seq=0),
        WeightVersionSpan(version="3", token_start=2, token_end=3, attempt_seq=1),
    ]
    assert ir.weight_version_attempt_count == 2


async def test_apply_generate_result_records_unknown_version_as_none():
    shard, _group, session, ir = _router_recovery_shard()
    ir.pending_token_delta = []
    # The engine did not report (no weight_version key in meta_info): record version=None explicitly.
    shard._apply_generate_result(ir, _result([97], "stop", None))
    assert ir.pending_weight_version_spans == [
        WeightVersionSpan(version=None, token_start=0, token_end=1, attempt_seq=0)
    ]
    # The legacy field keeps its semantics: unknown versions are not appended.
    assert ir.pending_weight_version_delta == []


async def test_traditional_adapter_mode_does_not_claim_the_engine_version():
    """Unmanaged adapter mode sends no ``lora_path``, so the engine's counter
    cannot prove this request used the adapter.

    owner (yuanlehome, 2026-12-14, P1): ``--use-agentic-rollout`` with
    ``--lora-adapter-mode`` but no managed binding builds the request without
    ``lora_path``, so SGLang 0.5.21 serves the frozen base while the engine's
    weight counter still advances on every adapter publish. Stamping the span
    with that counter would attribute base-generated tokens to the new policy
    and read lag 0 for them. The span must record ``None`` (unknown), while the
    engine's own label stays available as ``engine_weight_version``.
    """
    shard, _group, session, ir = _router_recovery_shard()
    shard.args.lora_adapter_mode = True
    shard.args.agentic_reasoning_parser = None
    shard.args.agentic_tool_call_parser = None
    shard._generation_backend = SimpleNamespace(tokenizer=helpers.FakeTokenizer())

    async def generate(**_kwargs):
        return _result([97], "stop", "2")

    shard._generation_backend.generate = generate

    forest, observation = helpers.forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    ir.pending_token_delta = []

    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    assert session.lora_binding is None  # unmanaged: no adapter binding exists
    assert ir.latest_backend_meta.get("engine_weight_version") == "2"
    assert ir.latest_backend_meta.get("weight_version") is None
    assert ir.pending_weight_version_spans == [
        WeightVersionSpan(version=None, token_start=0, token_end=1, attempt_seq=0)
    ]


async def test_managed_binding_still_claims_the_publisher_version():
    # The managed branch must keep stamping the confirmed publisher version.
    shard, _group, session, ir = _router_recovery_shard()
    from relax.engine.lora_versions.identity import VersionIdentity

    shard.args.lora_adapter_mode = True
    session.lora_binding = VersionIdentity(version_id=7, digest="0" * 64)
    forest, observation = helpers.forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    ir.pending_token_delta = []
    ir.latest_backend_meta = {"weight_version": "7", "engine_weight_version": "mutable"}
    shard._apply_generate_result(ir, _result([97], "stop", "7"))
    assert ir.pending_weight_version_spans == [
        WeightVersionSpan(version="7", token_start=0, token_end=1, attempt_seq=0)
    ]


async def test_apply_generate_result_skips_empty_attempts():
    shard, _group, session, ir = _router_recovery_shard()
    ir.pending_token_delta = []
    # Aborted with no new tokens: no empty span, but the attempt counter still advances.
    shard._apply_generate_result(ir, _result([], "abort", "1"))
    assert ir.pending_weight_version_spans == []
    assert ir.weight_version_attempt_count == 1


async def test_spans_survive_abort_requeue_and_commit():
    shard, _group, session, ir = _router_recovery_shard()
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
    shard._apply_generate_result(ir, _result([97], "abort", "1"))
    # Abort requeue: spans stay on the IR (same lifetime as pending_weight_version_delta).
    session.queued_irs.append(ir)
    shard._apply_generate_result(ir, _result([98], "stop", "2"))
    ir.pending_status = "completed"
    # Terminal commit: spans land on the resp node and the sample.
    shard._terminal_response_locked(session=session, ir=ir, finish_type="stop")
    node, sample = _committed(shard, session, ir)
    assert node.weight_version_spans == [
        WeightVersionSpan(version="1", token_start=0, token_end=1, attempt_seq=0),
        WeightVersionSpan(version="2", token_start=1, token_end=2, attempt_seq=1),
    ]
    # A single resp node flattens at response_start=0, so coordinates are unchanged.
    assert sample.weight_version_spans == node.weight_version_spans


async def test_committed_sample_keeps_attempt_ordinals_after_an_empty_attempt():
    """An attempt that produced no token must still consume its ordinal.

    The request buffer is not the contract: what training sees is the Sample.
    If commit renumbered the spans it kept, the tokens after the empty attempt
    would be re-attributed to attempt 0 and trace back to the wrong segment.
    """
    shard, _group, session, ir = _router_recovery_shard()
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
    # Attempt 0 is an aborted request that committed no token; attempt 1 then
    # produces the only tokens this turn keeps.
    shard._apply_generate_result(ir, _result([], "abort", "1"))
    session.queued_irs.append(ir)
    shard._apply_generate_result(ir, _result([98], "stop", "2"))
    ir.pending_status = "completed"
    shard._terminal_response_locked(session=session, ir=ir, finish_type="stop")
    node, sample = _committed(shard, session, ir)

    expected = [WeightVersionSpan(version="2", token_start=0, token_end=1, attempt_seq=1)]
    assert node.weight_version_spans == expected
    assert sample.weight_version_spans == expected
    # Exactly one attempt is represented, and it is attempt 1 — not renumbered to 0.
    assert [span.attempt_seq for span in sample.weight_version_spans] == [1]
    assert all(span.token_end > span.token_start for span in sample.weight_version_spans)


async def test_committed_sample_keeps_an_unknown_terminal_attempt_unknown():
    # The terminal attempt may itself carry no version; commit must not fill in
    # a neighbour's version or drop the span.
    shard, _group, session, ir = _router_recovery_shard()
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
    shard._apply_generate_result(ir, _result([97], "abort", "1"))
    session.queued_irs.append(ir)
    shard._apply_generate_result(ir, _result([98], "stop", None))
    ir.pending_status = "completed"
    shard._terminal_response_locked(session=session, ir=ir, finish_type="stop")
    _node, sample = _committed(shard, session, ir)

    assert sample.weight_version_spans == [
        WeightVersionSpan(version="1", token_start=0, token_end=1, attempt_seq=0),
        WeightVersionSpan(version=None, token_start=1, token_end=2, attempt_seq=1),
    ]


async def test_router_503_retry_span_names_the_completed_attempt(monkeypatch):
    """A retried attempt numbers its span with the dispatch ordinal.

    owner (yuanlehome, 2026-12-14, P2): the observation timeline allocates an
    attempt index on every entry into ``backend.generate`` (a 503 yields ``[(0,
    failed), (1, completed)]``), but spans read a counter that only moved once
    a result arrived — so the kept tokens were labeled attempt 0, the failed
    one. The span must name attempt 1: allocated at dispatch, on the same path
    the timeline numbers.
    """
    import httpx

    shard, _group, session, ir = _router_recovery_shard()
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

    calls = []

    async def generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            request = httpx.Request("POST", "http://router/generate")
            raise httpx.HTTPStatusError(
                "no workers",
                request=request,
                response=httpx.Response(503, request=request, json={"error": {"code": "no_available_workers"}}),
            )
        return _result([97], "stop", "3")

    async def sleep(_seconds):
        return None

    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=helpers.FakeTokenizer())
    monkeypatch.setattr(asyncio, "sleep", sleep)
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    assert len(calls) == 2  # the router rejection was retried once
    assert ir.pending_weight_version_spans == [
        WeightVersionSpan(version="3", token_start=0, token_end=1, attempt_seq=1)
    ]
    # The span ordinal matches the dispatch ordinal the timeline would see.
    assert ir.weight_version_attempt_count == 2
