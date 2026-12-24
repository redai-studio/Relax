# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Weight-version observations across the Session export boundary.

The span serialization into the trajectory stream is covered by
``tests/cpu/test_agentic_observability.py::test_all_six_streams_join_from_prompt_to_committed_update``;
this file keeps the completion-stamp case that scenario cannot replace: the
real Session export path stamps ``generation_complete_weight_version`` and the
offline audit CLI reads it back as ``post_generation_lag``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.agentic.observability import ShardTrajectoryRecorder
from relax.utils.agentic_obs import resolve_agentic_obs_config
from relax.utils.types import WeightVersionSpan
from tests.cpu.agentic import helpers
from tests.cpu.agentic.helpers import read_jsonl


@pytest.fixture
def rollout_module(monkeypatch):
    """Exercise real orchestration with its unrelated GPU logging import
    stubbed."""
    import importlib
    from types import ModuleType

    import relax.agentic

    logging_module = ModuleType("relax.distributed.ray.rollout")
    logging_module._log_rollout_data = lambda *args, **kwargs: None
    logging_module.get_local_rollout_manager = lambda: SimpleNamespace(training_weight_updating=False)
    monkeypatch.setitem(sys.modules, "relax.distributed.ray.rollout", logging_module)
    # Import also sets the parent package attribute. Restore both references after the stubbed import.
    monkeypatch.setattr(relax.agentic, "rollout", None, raising=False)
    monkeypatch.delitem(sys.modules, "relax.agentic.rollout", raising=False)
    module = importlib.import_module("relax.agentic.rollout")
    yield module
    sys.modules.pop("relax.agentic.rollout", None)


def _session_observation_fixture(tmp_path):
    from relax.agentic.observability import SessionObservation
    from relax.agentic.session import service

    shard = object.__new__(service.AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = helpers.obs_args(
        tmp_path,
        agentic_session_lifecycle=False,
        partial_rollout=True,
        partial_rollout_max_aborted_count=3,
        fully_async=False,
        use_slime_router=False,
    )
    shard._trajectory_recorder = ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    shard._generation_backend = SimpleNamespace(abort_request=AsyncMock(), tokenizer=helpers.FakeTokenizer())
    shard._notify_state_change = lambda group=None: None
    shard._train_generation_open = True
    shard._agent_cleanup_tasks = set()
    shard._pending_backend_cleanups = {}
    cell = service._SessionResultCell()
    group = service.ResidentGroup("train", "g", {"s": cell}, [], ownership=service.GroupOwnership.RUNTIME)
    session = service._SessionRecord(group, "s", {}, cell, observation=SessionObservation())
    group.sessions.append(session)
    shard._session_records = {"s": session}
    shard._groups = {"g": group}
    return shard, session


def test_session_export_to_audit_cli_carries_the_completion_version(tmp_path, rollout_module):
    """The completion version travels the whole boundary: the implicit export
    path stamps it into the trajectory, and the offline audit CLI reads it back
    from the same field location to report ``post_generation_lag``."""
    from relax.utils.agentic_obs import version_audit

    shard, session = _session_observation_fixture(tmp_path)
    # The implicit export path hashes the template state through the compiler.
    shard._generation_backend = SimpleNamespace(
        abort_request=AsyncMock(),
        tokenizer=helpers.FakeTokenizer(),
        compiler=SimpleNamespace(apply_chat_template_kwargs={}),
    )
    forest, leaf_hash = helpers.two_turn_forest()
    forest.session_id = session.session_id
    session.forest = forest
    # forest.lineage includes the synthetic root at index 0, so the two resp
    # nodes sit at forest-side indices 2 and 4. Spans v1 and v3, completed at
    # v4, consumed at v7: the post-generation wait is 7 - 4 = 3.
    forest.lineage(leaf_hash)[2].weight_version_spans.append(
        WeightVersionSpan(version="1", token_start=0, token_end=1, attempt_seq=0)
    )
    forest.lineage(leaf_hash)[4].weight_version_spans.append(
        WeightVersionSpan(version="3", token_start=0, token_end=2, attempt_seq=0)
    )

    shard._build_session_export_transport(
        session=session,
        reward={"score": 0.8},
        metadata={},
        output_records=(),
        finalize_events={"generation_complete_weight_version": "4"},
    )
    asyncio.run(shard._trajectory_recorder.aclose())

    config = resolve_agentic_obs_config(shard.args)
    (trajectory,) = read_jsonl(config.trajectory_path(0))
    assert trajectory["agentic_trace"]["events"]["generation_complete_weight_version"] == "4"

    # Feed the exported row to the audit CLI as a run directory, with the train
    # record and committed stage stream that mark the sample consumed at v7.
    export_id = trajectory["sample_export_id"]
    root = tmp_path / "audit-run"
    root.mkdir()
    (root / "trajectories").mkdir()
    (root / "trajectories" / "shard_00.jsonl").write_text(json.dumps(trajectory) + "\n", encoding="utf-8")
    train_row = {
        "schema_version": "3.2.0",
        "run_id": config.run_id,
        "train_generation_id": "generation",
        "update_id": "actor:3:2",
        "stage_id": "actor:3:2:0",
        "dp_rank": 0,
        "samples": [
            {"sample_export_id": str(export_id), "consumed_weight_version": "7", "loss_mask": {"ranges": [[0, 8, 1]]}}
        ],
    }
    (root / "train").mkdir()
    (root / "train" / "step_00000003_dp_000.jsonl").write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    stage_rows = []
    for event_seq, status in enumerate(("start", "completed"), 1):
        stage_rows.append(
            {
                "run_id": config.run_id,
                "train_generation_id": "generation",
                "update_id": "actor:3:2",
                "scope": "update_fragment",
                "stage": "train",
                "rollout_id": 3,
                "step_id": 2,
                "update_sequence": 0,
                "dp_rank": 0,
                "dp_world_size": 1,
                "status": status,
                "stage_id": "actor:3:2:0",
                "event_seq": event_seq,
                "optimizer_successful": True if status == "completed" else None,
                "input_complete": status == "completed",
                "groups_finalized": status == "completed",
                "group_ids": ["g"],
            }
        )
    (root / "stages").mkdir()
    (root / "stages" / "actor_00000003_dp_000.jsonl").write_text(
        "\n".join(json.dumps(row) for row in stage_rows) + "\n", encoding="utf-8"
    )

    out = _capture_stdout(version_audit.main, [str(root), "--jsonl"])
    (detail,) = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert detail["confirmed"] is True
    assert detail["consumed_weight_version"] == "7"
    assert detail["newest_lag"] == 4  # 7 - 3: bound from the newest segment
    assert detail["post_generation_lag"] == 3  # 7 - 4: the wait after completion


def _capture_stdout(fn, *args):
    """Run ``fn`` under redirected stdout and return the captured text.

    ``version_audit.main`` prints its report to stdout; asserting on that
    output exercises the CLI contract instead of internals.
    """

    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        fn(*args)
    return buffer.getvalue()
