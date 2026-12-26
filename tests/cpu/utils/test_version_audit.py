# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for the weight version audit offline tool."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import pytest

from relax.utils.agentic_obs.version_audit import (
    compute_run_summary,
    compute_sample_stats,
    main,
)


if TYPE_CHECKING:
    from pathlib import Path


def _span(version, start, end, attempt=0):
    return {"version": version, "token_start": start, "token_end": end, "attempt_seq": attempt}


def _full_mask(length):
    """A loss mask that keeps every response token, as train records encode
    it."""
    return [(0, length)] if length else []


@pytest.fixture
def audit_warnings(monkeypatch):
    """Collect the audit module's own log records (its logger does not
    propagate)."""
    records = []

    handler = logging.Handler()
    handler.emit = records.append
    module_logger = logging.getLogger("relax.utils.agentic_obs.version_audit")
    monkeypatch.setattr(module_logger, "handlers", [handler])
    monkeypatch.setattr(module_logger, "propagate", False)
    return records


class TestSampleStats:
    def test_known_versions_full_metrics(self):
        # Two generation turns: v1 produced 2 tokens, v3 produced 2; consumed at v7.
        spans = [_span("1", 0, 2), _span("3", 2, 4)]
        stats = compute_sample_stats(spans, consumed_weight_version="7", effective_ranges=_full_mask(4))
        assert stats["oldest_version"] == "1"
        assert stats["newest_version"] == "3"
        assert stats["generation_span"] == 2  # 3 - 1
        assert stats["oldest_lag"] == 6  # 7 - 1
        assert stats["newest_lag"] == 4  # 7 - 3
        assert stats["token_weighted_lag"] == pytest.approx(5.0)  # (6*2+4*2)/4
        assert stats["known_token_count"] == 4
        assert stats["unknown_token_count"] == 0
        assert stats["effective_token_count"] == 4
        assert stats["mask_known"] is True
        assert stats["span_missing_rate"] == 0.0
        assert stats["token_missing_rate"] == 0.0

    def test_unknown_versions_excluded_from_lag_means(self):
        # Half the tokens are unknown: lags cover known tokens only, the gap is a missing rate.
        spans = [_span("1", 0, 2), _span(None, 2, 4)]
        stats = compute_sample_stats(spans, consumed_weight_version="3", effective_ranges=_full_mask(4))
        assert stats["oldest_version"] == "1"
        assert stats["token_weighted_lag"] == 2.0  # (2*2)/2
        assert stats["known_token_count"] == 2
        assert stats["unknown_token_count"] == 2
        assert stats["span_missing_rate"] == 0.5
        assert stats["token_missing_rate"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "raw_version",
        [None, "v1"],
        ids=["null_version", "non_numeric_version"],
    )
    def test_unresolvable_versions_are_unknown_not_guessed(self, raw_version):
        # A span whose version cannot parse as an int (null or non-numeric) is
        # unknown: excluded from lags, counted in the missing rates, never read
        # as 0 or the newest version.
        spans = [_span(raw_version, 0, 2)]
        stats = compute_sample_stats(spans, consumed_weight_version="5", effective_ranges=_full_mask(2))
        assert stats["oldest_version"] is None
        assert stats["newest_version"] is None
        assert stats["oldest_lag"] is None
        assert stats["newest_lag"] is None
        assert stats["token_weighted_lag"] is None
        assert stats["known_token_count"] == 0
        assert stats["unknown_token_count"] == 2
        assert stats["span_missing_rate"] == 1.0

    def test_empty_spans(self):
        stats = compute_sample_stats([], consumed_weight_version="5", effective_ranges=_full_mask(0))
        assert stats["oldest_version"] is None
        assert stats["span_missing_rate"] is None  # no spans, no denominator

    def test_zero_token_known_span_no_division_crash(self):
        # A known span with token_start == token_end has a zero lag denominator: None, not a crash.
        stats = compute_sample_stats(
            [{"version": "5", "token_start": 3, "token_end": 3}],
            consumed_weight_version="7",
            effective_ranges=_full_mask(4),
        )
        assert stats["oldest_lag"] == 2
        assert stats["token_weighted_lag"] is None

    def test_loss_mask_limits_token_weighting(self):
        # The mask keeps response tokens [0,2) only; the v9 span is entirely masked
        # out, so it must not pull the token-weighted lag towards its value.
        spans = [_span("1", 0, 2), _span("9", 2, 4)]
        stats = compute_sample_stats(spans, consumed_weight_version="7", effective_ranges=[(0, 2)])
        assert stats["known_token_count"] == 2
        assert stats["effective_token_count"] == 2
        assert stats["token_weighted_lag"] == 6.0  # (7-1)*2/2
        assert stats["oldest_lag"] == 6  # version lags still cover every known span
        assert stats["newest_lag"] == -2

    def test_all_zero_mask_reports_no_token_weighting(self):
        # A sample training on none of its tokens contributes no weighted lag.
        spans = [_span("1", 0, 4)]
        stats = compute_sample_stats(spans, consumed_weight_version="7", effective_ranges=[])
        assert stats["effective_token_count"] == 0
        assert stats["token_weighted_lag"] is None
        assert stats["token_missing_rate"] is None
        assert stats["oldest_lag"] == 6
        assert stats["mask_known"] is True  # an empty mask is evidence of zero, not absence

    def test_missing_mask_is_unknown_not_full_length(self):
        # No mask evidence (older schema): token counts are unknown, not the
        # span length — an old record must not read as "trained on everything".
        stats = compute_sample_stats([_span("1", 0, 3)], consumed_weight_version="7", effective_ranges=None)
        assert stats["mask_known"] is False
        assert stats["effective_token_count"] is None
        assert stats["known_token_count"] is None
        assert stats["unknown_token_count"] is None
        assert stats["token_weighted_lag"] is None
        assert stats["token_missing_rate"] is None
        # Version-level metrics do not depend on the mask.
        assert stats["oldest_lag"] == 6
        assert stats["generation_span"] == 0


class TestPostGenerationLag:
    def test_wait_starts_at_the_completion_boundary(self):
        # Last segment is v3, rollout publishes v4 while the final tool call
        # returns, training consumes at v5: the wait after completion is 1,
        # even though the newest segment is 2 releases old.
        stats = compute_sample_stats(
            [_span("3", 0, 2)],
            consumed_weight_version="5",
            effective_ranges=_full_mask(2),
            completion_weight_version="4",
        )
        assert stats["post_generation_lag"] == 1  # what actually happened

    def test_missing_completion_boundary_leaves_the_wait_unknown(self):
        stats = compute_sample_stats([_span("3", 0, 2)], consumed_weight_version="5", effective_ranges=_full_mask(2))
        assert stats["post_generation_lag"] is None

    @pytest.mark.parametrize("span_versions_known", [True, False], ids=["known-spans", "unknown-spans"])
    def test_cli_reads_the_completion_version_from_the_trajectory(self, tmp_path, capsys, span_versions_known):
        root = tmp_path / "run-1"
        row = json.loads(json.dumps(TRAJECTORY_ROW))
        if not span_versions_known:
            for node in row["lineage"]:
                node["weight_versions"] = []
                for span in node["weight_version_spans"]:
                    span["version"] = None
        row["agentic_trace"] = {"events": {"generation_complete_weight_version": "4"}}
        _write_jsonl(root / "trajectories" / "shard_00.jsonl", [row])
        _write_jsonl(
            root / "train" / "step_00000003_dp_000.jsonl",
            [{**TRAIN_ROW, "samples": [{**TRAIN_ROW["samples"][0], "loss_mask": _aligned_mask_ranges(8)}]}],
        )
        _write_committed_stage(root)

        main([str(root), "--jsonl"])
        (detail,) = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
        # The ledger stamps completion at v4 even if the backend did not
        # label the generation spans (otherwise v1 and v3).
        assert detail["newest_lag"] == (4 if span_versions_known else None)
        assert detail["post_generation_lag"] == 3  # 7 - 4


class TestRunSummary:
    def test_run_level_aggregates_exclude_unknown_from_means(self):
        rows = [
            {  # all known
                "oldest_lag": 6,
                "newest_lag": 4,
                "token_weighted_lag": 5.0,
                "lag_token_sum": 20.0,
                "lag_token_count": 4,
                "generation_span": 2,
                "known_token_count": 4,
                "unknown_token_count": 0,
                "effective_token_count": 4,
                "spans_count": 2,
                "unknown_spans": 0,
            },
            {  # consumption stamp missing -> lags None, excluded from the means
                "oldest_lag": None,
                "newest_lag": None,
                "token_weighted_lag": None,
                "lag_token_sum": None,
                "lag_token_count": 0,
                "generation_span": 2,
                "known_token_count": 4,
                "unknown_token_count": 0,
                "effective_token_count": 4,
                "spans_count": 2,
                "unknown_spans": 0,
            },
            {  # fully unknown -> lags None
                "oldest_lag": None,
                "newest_lag": None,
                "token_weighted_lag": None,
                "lag_token_sum": None,
                "lag_token_count": 0,
                "generation_span": None,
                "known_token_count": 0,
                "unknown_token_count": 3,
                "effective_token_count": 3,
                "spans_count": 1,
                "unknown_spans": 1,
            },
        ]
        summary = compute_run_summary(rows)
        assert summary["sample_count"] == 3
        assert summary["lag_sample_count"] == 1  # only the first enters the means
        assert summary["oldest_lag_mean"] == 6.0
        assert summary["newest_lag_mean"] == 4.0
        assert summary["token_weighted_lag_mean"] == 5.0
        assert summary["generation_span_mean"] == 2.0  # first two have known versions
        assert summary["effective_token_count"] == 11
        assert summary["zero_effective_sample_count"] == 0
        assert summary["span_missing_rate"] == pytest.approx(1 / 5)
        assert summary["token_missing_rate"] == pytest.approx(3 / 11)
        assert summary["sample_missing_rate"] == pytest.approx(1 / 3)

    def test_spanless_export_is_unmeasured_not_zero_effective(self):
        # An export predating span capture has no spans: it is unmeasured, not
        # a sample that trained on nothing.
        rows = [
            {
                "oldest_lag": None,
                "newest_lag": None,
                "token_weighted_lag": None,
                "lag_token_sum": None,
                "lag_token_count": 0,
                "generation_span": None,
                "known_token_count": 0,
                "unknown_token_count": 0,
                "effective_token_count": 0,
                "spans_count": 0,
                "unknown_spans": 0,
            }
        ]
        summary = compute_run_summary(rows)
        assert summary["zero_effective_sample_count"] == 0
        assert summary["span_missing_rate"] is None
        assert summary["sample_missing_rate"] == 0.0

    def test_median_and_max(self):
        rows = [
            {
                "oldest_lag": 1,
                "newest_lag": 1,
                "token_weighted_lag": 1.0,
                "lag_token_sum": 1.0,
                "lag_token_count": 1,
                "generation_span": 0,
                "known_token_count": 1,
                "unknown_token_count": 0,
                "effective_token_count": 1,
                "spans_count": 1,
                "unknown_spans": 0,
            },
            {
                "oldest_lag": 3,
                "newest_lag": 2,
                "token_weighted_lag": 2.5,
                "lag_token_sum": 5.0,
                "lag_token_count": 2,
                "generation_span": 1,
                "known_token_count": 2,
                "unknown_token_count": 0,
                "effective_token_count": 2,
                "spans_count": 2,
                "unknown_spans": 0,
            },
            {
                "oldest_lag": 10,
                "newest_lag": 5,
                "token_weighted_lag": 8.0,
                "lag_token_sum": 24.0,
                "lag_token_count": 3,
                "generation_span": 4,
                "known_token_count": 3,
                "unknown_token_count": 0,
                "effective_token_count": 3,
                "spans_count": 3,
                "unknown_spans": 0,
            },
        ]
        summary = compute_run_summary(rows)
        assert summary["oldest_lag_median"] == 3
        assert summary["oldest_lag_max"] == 10
        assert summary["newest_lag_median"] == 2
        assert summary["newest_lag_max"] == 5

    def test_token_weighted_mean_weights_by_token_not_by_sample(self):
        # One 1-token sample aged 10 and one 99-token sample aged 0. Averaging
        # the per-sample ratios would weigh the two samples equally and report
        # 5.0; the token-level mean is (10*1 + 0*99) / 100.
        rows = [
            compute_sample_stats([_span("0", 0, 1)], consumed_weight_version="10", effective_ranges=[(0, 1)]),
            compute_sample_stats([_span("10", 0, 99)], consumed_weight_version="10", effective_ranges=[(0, 99)]),
        ]
        summary = compute_run_summary(rows)
        assert [row["token_weighted_lag"] for row in rows] == [10.0, 0.0]
        assert summary["token_weighted_lag_mean"] == pytest.approx(0.1)
        assert summary["lag_sample_count"] == 2


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


TRAJECTORY_ROW = {
    "schema_version": "3.2.0",
    "run_id": "run-1",
    "session_id": "sess-1",
    "group_id": "g-1",
    "sample_export_id": "1001",
    "lineage": [
        {"kind": "obs", "state_hash": "h0", "token_count": 2, "weight_versions": [], "weight_version_spans": []},
        {
            "kind": "resp",
            "state_hash": "h1",
            "token_count": 2,
            "weight_versions": ["1"],
            "weight_version_spans": [{"version": "1", "token_start": 0, "token_end": 2, "attempt_seq": 0}],
        },
        {"kind": "obs", "state_hash": "h2", "token_count": 4, "weight_versions": [], "weight_version_spans": []},
        {
            "kind": "resp",
            "state_hash": "h3",
            "token_count": 2,
            "weight_versions": ["3"],
            "weight_version_spans": [{"version": "3", "token_start": 0, "token_end": 2, "attempt_seq": 1}],
        },
    ],
}

# A train record carries the full identity the optimizer verdict is keyed by:
# ``update_id`` alone repeats across actor-group generations.
TRAIN_ROW = {
    "schema_version": "3.2.0",
    "run_id": "run-1",
    "train_generation_id": "generation-1",
    "update_id": "actor:3:2",
    "stage_id": "actor:3:2:0",
    "dp_rank": 0,
    "samples": [{"sample_export_id": "1001", "consumed_weight_version": "7"}],
}


def _aligned_mask_ranges(response_length: int) -> dict:
    """A loss mask that keeps every response token."""
    return {"ranges": [[0, response_length, 1]]}


def _committed_stage_rows(
    update_id: str, *, status: str = "completed", size: int = 1, generation: str = "generation-1"
) -> list[dict]:
    """Stage rows merge_train_updates reads to call one update ``committed``.

    ``committed`` requires every DP rank to have exactly one start and one
    outcome with matching stage_id / step_id / event_seq and a boolean
    optimizer_successful. ``failed`` flips the boolean and the status.
    """
    rows = []
    for rank in range(size):
        for index, phase in enumerate(("start", "completed"), 1):
            successful = status == "completed"
            rows.append(
                {
                    "run_id": "run-1",
                    "train_generation_id": generation,
                    "update_id": update_id,
                    "scope": "update_fragment",
                    "stage": "train",
                    "rollout_id": 3,
                    "step_id": 2,
                    "update_sequence": 0,
                    "dp_rank": rank,
                    "dp_world_size": size,
                    "status": "start" if index == 1 else status,
                    "stage_id": f"{update_id}:{rank}",
                    "event_seq": index,
                    "optimizer_successful": successful if index == 2 else None,
                    "input_complete": index == 2,
                    "groups_finalized": index == 2,
                    "group_ids": ["g-1"],
                }
            )
    return rows


def _write_committed_stage(root: Path, update_id: str = "actor:3:2", *, status: str = "completed") -> None:
    _write_jsonl(root / "stages" / "actor_00000003_dp_000.jsonl", _committed_stage_rows(update_id, status=status))


def test_cli_joins_streams_and_emits_report(tmp_path, capsys):
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    # The mask keeps only the first resp node's tokens [0,2): the v3 span
    # [6,8) is entirely masked out and must contribute no token weighting.
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [{**TRAIN_ROW, "samples": [{**TRAIN_ROW["samples"][0], "loss_mask": {"ranges": [[0, 2, 1]]}}]}],
    )
    _write_committed_stage(root)

    main([str(root)])
    out = capsys.readouterr().out
    # Summary JSON comes first; detail lines start with ``sample=``.
    lines = out.splitlines()
    detail_start = next(index for index, line in enumerate(lines) if line.startswith("sample="))
    summary = json.loads("\n".join(lines[:detail_start]))
    # The mask scope rides on every summary: token metrics cover the mask
    # snapshotted with the training input, not the final loss target.
    assert summary["mask_space"] == "training_input"
    # The join hits: span v1 [0,2) and v3 [6,8) in response coordinates (the
    # 4-token observation sits between the two resp nodes), consumed at 7, so
    # the oldest lag is 6.
    assert summary["lag_sample_count"] == 1
    assert summary["oldest_lag_max"] == 6
    assert summary["span_missing_rate"] == 0.0
    assert summary["unconfirmed_sample_count"] == 0
    # Non-empty mask scope rides on the token counters: only the v1 span's two
    # tokens are kept, so the count is 2 (not 0 or 4) and the run-level
    # weighting averages the v1 lag (7-1) over those tokens alone.
    assert summary["effective_token_count"] == 2
    assert summary["token_weighted_lag_mean"] == 6.0
    # Detail lines carry the traceback chain and consumption age.
    assert "sess-1" in out
    assert "tokens=[0,2)" in out and "tokens=[6,8)" in out
    assert "age=6" in out and "age=4" in out


def test_cli_excludes_unconsumed_exports_from_training_population(tmp_path, capsys):
    # One exported trajectory reached training, another did not (filtered or
    # evaluation-only). The unconsumed export's unknown-version spans must not
    # enter sample_count or the missing rates: with one consumed sample the
    # span missing rate stays 0, not 1/4 as a naive left join would report.
    root = tmp_path / "run-1"
    unconsumed = json.loads(json.dumps(TRAJECTORY_ROW))
    unconsumed["sample_export_id"] = "1002"
    unconsumed["lineage"][1]["weight_version_spans"] = [
        {"version": None, "token_start": 0, "token_end": 2, "attempt_seq": 0}
    ]
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW, unconsumed])
    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [TRAIN_ROW])
    _write_committed_stage(root)

    main([str(root)])
    out = capsys.readouterr().out
    summary = json.loads(out.split("sample=")[0])
    assert summary["sample_count"] == 1
    assert summary["unconfirmed_sample_count"] == 1
    assert summary["span_missing_rate"] == 0.0
    assert "sample=1002" in out and "unconfirmed=true" in out


def test_cli_keeps_consumed_sample_whose_trajectory_was_dropped(tmp_path, capsys):
    """A consumed sample missing its trajectory must not vanish from the stats.

    The trajectory writer is best-effort and drops records under backpressure
    while training keeps going. Iterating only the trajectory stream made such
    samples disappear: two consumed samples, one dropped trajectory, reported
    ``sample_count=1`` with a zero missing rate. The train record defines the
    population, so the sample stays with its export id, consumed version and
    mask, and its generation source marked unknown.
    """
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [
            {
                **TRAIN_ROW,
                "samples": [
                    {"sample_export_id": "1001", "consumed_weight_version": "7", "loss_mask": _aligned_mask_ranges(2)},
                    {"sample_export_id": "1002", "consumed_weight_version": "5", "loss_mask": _aligned_mask_ranges(2)},
                ],
            }
        ],
    )
    _write_committed_stage(root)

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    by_id = {row["sample_export_id"]: row for row in rows}
    assert set(by_id) == {"1001", "1002"}
    orphan = by_id["1002"]
    assert orphan["confirmed"] is True
    assert orphan["trajectory_missing"] is True
    assert orphan["consumed_weight_version"] == "5"  # consumption evidence kept
    assert orphan["effective_token_count"] == 2  # the mask it trained with is kept
    assert orphan["unknown_token_count"] == 2 and orphan["known_token_count"] == 0
    assert orphan["token_missing_rate"] == 1.0  # source unknown for every token
    assert orphan["spans"] == [] and orphan["oldest_lag"] is None

    main([str(root), "--missing-only", "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [row["sample_export_id"] for row in rows] == ["1002"]  # surfaced as needing a look

    main([str(root)])
    out = capsys.readouterr().out
    summary = json.loads(out.split("sample=")[0])
    assert summary["sample_count"] == 2  # the dropped-trajectory sample is in the population
    assert summary["trajectory_missing_sample_count"] == 1
    # Its version source is unknown, so it counts toward sample_missing_rate
    # alongside samples whose spans are all unknown.
    assert summary["sample_missing_rate"] == 0.5
    assert "trajectory_missing=true" in out and "consumed_version=5" in out


def test_cli_dropped_trajectory_is_not_counted_when_its_step_did_not_commit(tmp_path, capsys):
    # Same population rule as the join: a train record under a failed optimizer
    # never trained the policy, so the orphan row stays out of the population.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [
            {
                **TRAIN_ROW,
                "samples": [
                    {"sample_export_id": "1001", "consumed_weight_version": "7"},
                    {"sample_export_id": "1002", "consumed_weight_version": "5"},
                ],
            }
        ],
    )
    _write_committed_stage(root, status="failed")

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    # 1001 has a trajectory and is reported unconfirmed; 1002 has none and its
    # step failed, so it is excluded from the population entirely.
    assert [row["sample_export_id"] for row in rows] == ["1001"]
    assert rows[0]["confirmed"] is False


def test_cli_keeps_consumed_sample_with_unknown_version(tmp_path, capsys):
    # A train record with no consumed version is still confirmed consumption:
    # the sample stays in the population, its lags read as unknown, and the
    # generation span (which needs no stamp) is still computed.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [{**TRAIN_ROW, "samples": [{"sample_export_id": "1001", "consumed_weight_version": None}]}],
    )
    _write_committed_stage(root)

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["confirmed"] is True
    assert rows[0]["consumed_weight_version"] is None
    assert rows[0]["oldest_lag"] is None
    assert rows[0]["generation_span"] == 2


def test_cli_missing_only_filter_and_jsonl(tmp_path, capsys):
    root = tmp_path / "run-1"
    unknown_row = json.loads(json.dumps(TRAJECTORY_ROW))
    unknown_row["sample_export_id"] = "1002"
    unknown_row["lineage"][1]["weight_version_spans"] = [
        {"version": None, "token_start": 0, "token_end": 2, "attempt_seq": 0}
    ]
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW, unknown_row])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [
            {**TRAIN_ROW, "samples": [{**TRAIN_ROW["samples"][0], "loss_mask": _aligned_mask_ranges(8)}]},
            {
                **TRAIN_ROW,
                "samples": [
                    {"sample_export_id": "1002", "consumed_weight_version": "7", "loss_mask": _aligned_mask_ranges(8)}
                ],
            },
        ],
    )
    _write_committed_stage(root)

    main([str(root), "--missing-only", "--jsonl"])
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["sample_export_id"] == "1002"
    assert rows[0]["spans"][0]["version"] is None


def test_latest_train_step_wins_including_overflow_shards(tmp_path, capsys):
    # Under backpressure train_hooks renames the rewritten shard to
    # overflow_step_...; lexicographic order would let the overflow's old stamp
    # clobber the newer step's, so shards sort numerically by
    # (rollout_id, dp_rank, is_overflow) and step 3's version 7 is final.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000002_dp_000.jsonl",
        [{**TRAIN_ROW, "samples": [{"sample_export_id": "1001", "consumed_weight_version": "5"}]}],
    )
    _write_jsonl(
        root / "train" / "overflow_step_00000003_dp_000.jsonl",
        [TRAIN_ROW],
    )
    _write_committed_stage(root)

    main([str(root), "--jsonl"])
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["consumed_weight_version"] == "7"
    assert rows[0]["oldest_lag"] == 6  # 7 - 1: the join used version 7, not 5


def test_cli_group_filter(tmp_path, capsys):
    root = tmp_path / "run-1"
    other_group = json.loads(json.dumps(TRAJECTORY_ROW))
    other_group["sample_export_id"] = "1002"
    other_group["group_id"] = "g-2"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW, other_group])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [
            TRAIN_ROW,
            {**TRAIN_ROW, "samples": [{"sample_export_id": "1002", "consumed_weight_version": "7"}]},
        ],
    )
    _write_committed_stage(root)

    main([str(root), "--group", "g-1", "--jsonl"])
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert [row["sample_export_id"] for row in rows] == ["1001"]
    assert rows[0]["session_id"] == "sess-1"

    main([str(root), "--group", "g-9", "--jsonl"])
    out = capsys.readouterr().out
    assert out.strip() == ""


def _cjk_torn_tail() -> bytes:
    # A real sample line with CJK text, truncated inside the 3-byte character
    # "中": decoding the whole line raises UnicodeDecodeError — text-mode
    # iteration would raise from the line iterator and bypass the json guard.
    row = dict(TRAJECTORY_ROW, sample_export_id="2001", label="中文")
    encoded = json.dumps(row, ensure_ascii=False).encode("utf-8")
    char_start = encoded.index("中".encode())
    return encoded[: char_start + 2]  # keep only the first 2 of the 3 bytes


@pytest.mark.parametrize(
    "tail",
    [
        b'{"schema_version": "3.2',  # ASCII cut mid-object -> JSONDecodeError
        _cjk_torn_tail(),  # cut inside a multibyte character -> UnicodeDecodeError
        b'{"samples": [{"sample_ex' + b"\n\n",  # trailing blank lines: the last content line is the tail
    ],
    ids=["ascii_cut", "cjk_multibyte_cut", "tail_after_blank_lines"],
)
def test_cli_tolerates_torn_final_jsonl_line(tmp_path, capsys, tail):
    # The writer contract allows a crash to leave half a line (writers.py); a
    # post-mortem audit must skip the torn final line instead of crashing. The
    # tail is the last non-blank line: trailing blank lines carry no record.
    root = tmp_path / "run-1"
    shard = root / "trajectories" / "shard_00.jsonl"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(json.dumps(TRAJECTORY_ROW).encode("utf-8") + b"\n" + tail)
    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [TRAIN_ROW])
    _write_committed_stage(root)

    main([str(root)])
    summary = json.loads(capsys.readouterr().out.split("sample=")[0])
    assert summary["lag_sample_count"] == 1  # the complete first line still joins
    assert summary["oldest_lag_max"] == 6


def test_cli_excludes_samples_whose_optimizer_did_not_commit(tmp_path, capsys):
    # train_hooks writes the record even when the optimizer step is skipped or
    # fails, so a train record alone does not prove the policy learned from the
    # sample. The stage stream says whether the step committed: the sample
    # leaves the training population but keeps its known "failed" verdict
    # instead of collapsing into "unknown" and hiding why the step was dropped.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [TRAIN_ROW])
    _write_committed_stage(root, status="failed")

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["confirmed"] is False
    assert rows[0]["reason"] == "optimizer-not-committed"
    assert rows[0]["optimizer_status"] == "failed"
    assert rows[0]["optimizer_filter_applied"] is True

    main([str(root)])
    out = capsys.readouterr().out
    summary = json.loads(out.split("sample=")[0])
    assert summary["optimizer_filter_applied"] is True
    assert summary["sample_count"] == 0
    assert summary["unconfirmed_sample_count"] == 1
    assert "reason=optimizer-not-committed" in out


def test_cli_without_a_stage_stream_keeps_records_and_says_so(tmp_path, capsys):
    # No stage stream: the optimizer outcome cannot be judged. Keeping the
    # recorded samples is the honest reading, but the summary must not look as
    # if the filter ran.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [TRAIN_ROW])

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [row["optimizer_status"] for row in rows] == ["unknown"]
    # The row itself carries the compatibility flag: unknown means "cannot be
    # judged", not "judged and failed".
    assert [row["optimizer_filter_applied"] for row in rows] == [False]
    assert rows[0]["confirmed"] is True


def test_cli_keeps_generations_apart_in_the_optimizer_join(tmp_path, capsys):
    # update_id is derived from (rollout_id, step_id) and repeats across
    # actor-group generations. Keying the verdict by update_id alone lets the
    # younger generation's failure mark the older committed one as pending.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    older = {
        **TRAIN_ROW,
        "train_generation_id": "generation-old",
        "samples": [{**TRAIN_ROW["samples"][0], "loss_mask": _aligned_mask_ranges(8)}],
    }
    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [older])
    _write_jsonl(
        root / "stages" / "actor_00000003_dp_000.jsonl",
        _committed_stage_rows("actor:3:2", generation="generation-old"),
    )
    # Same run and update_id, younger generation, failed. A join on update_id
    # alone would let this overwrite the committed verdict.
    _write_jsonl(
        root / "stages" / "actor_00000004_dp_000.jsonl",
        _committed_stage_rows("actor:3:2", status="failed", generation="generation-new"),
    )

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["confirmed"] is True
    assert rows[0]["optimizer_status"] == "committed"


def test_cli_rejects_a_train_record_from_a_superseded_attempt(tmp_path, capsys):
    # The committed boundary is the attempt with this stage_id. A record written
    # by a different attempt of the same update must not inherit its verdict.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [{**TRAIN_ROW, "stage_id": "stale-attempt"}],
    )
    _write_committed_stage(root)

    main([str(root)])
    out = capsys.readouterr().out
    summary = json.loads(out.split("sample=")[0])
    assert summary["sample_count"] == 0
    assert "reason=optimizer-not-committed" in out


def test_cli_binds_the_optimizer_verdict_to_the_records_own_dp_rank(tmp_path, capsys):
    # stage ids are per-DP: DP1's committed boundary is "actor:3:2:1". A DP1
    # train record stamped with DP0's stage describes a different boundary, so
    # it must not inherit DP0's verdict — keying the stage lookup without the
    # record's own dp_rank would confirm it.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_001.jsonl",
        [{**TRAIN_ROW, "dp_rank": 1, "stage_id": "actor:3:2:0"}],
    )
    _write_jsonl(root / "stages" / "actor_00000003_dp_000.jsonl", _committed_stage_rows("actor:3:2", size=2))

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["confirmed"] is False
    assert rows[0]["reason"] == "optimizer-not-committed"
    assert rows[0]["optimizer_filter_applied"] is True


def test_cli_matches_the_stage_of_the_records_own_dp_rank(tmp_path, capsys):
    # Same two-rank setup, but the DP1 record now carries DP1's own stage: the
    # verdict is bound per rank, so this record is confirmed as committed.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_001.jsonl",
        [{**TRAIN_ROW, "dp_rank": 1, "stage_id": "actor:3:2:1"}],
    )
    _write_jsonl(root / "stages" / "actor_00000003_dp_000.jsonl", _committed_stage_rows("actor:3:2", size=2))

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["confirmed"] is True
    assert rows[0]["optimizer_status"] == "committed"
    assert rows[0]["optimizer_filter_applied"] is True


def test_cli_rejects_a_train_record_missing_its_stage_identity(tmp_path, capsys):
    # A record with neither dp_rank nor stage_id cannot be paired with any
    # boundary. Without the guard, the per-rank lookup's None for the absent
    # rank would equal the record's missing stage_id and inherit the update's
    # committed verdict — merge_train_updates requires a valid stage first.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    unidentified = {key: value for key, value in TRAIN_ROW.items() if key not in ("dp_rank", "stage_id")}
    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [unidentified])
    _write_committed_stage(root)

    main([str(root), "--jsonl"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["confirmed"] is False
    assert rows[0]["reason"] == "optimizer-not-committed"
    assert rows[0]["optimizer_status"] == "unknown"
    assert rows[0]["optimizer_filter_applied"] is True


def test_cli_all_zero_loss_mask_reports_zero_effective_tokens(tmp_path, capsys):
    # The only consumed sample trained on nothing (zero mask) or carries no
    # mask at all (older schema): both surface as separate counters, token
    # metrics stay unknown rather than averaging over wrong denominators, and
    # the version-level lag is unaffected.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    _write_jsonl(
        root / "train" / "step_00000003_dp_000.jsonl",
        [{**TRAIN_ROW, "samples": [{**TRAIN_ROW["samples"][0], "loss_mask": {"ranges": []}}]}],
    )
    _write_committed_stage(root)

    main([str(root)])
    summary = json.loads(capsys.readouterr().out.split("sample=")[0])
    assert summary["sample_count"] == 1
    assert summary["effective_token_count"] == 0
    assert summary["zero_effective_sample_count"] == 1
    assert summary["mask_missing_sample_count"] == 0
    assert summary["token_weighted_lag_mean"] is None
    assert summary["token_missing_rate"] is None
    assert summary["oldest_lag_max"] == 6

    _write_jsonl(root / "train" / "step_00000003_dp_000.jsonl", [TRAIN_ROW])  # no mask at all
    main([str(root)])
    summary = json.loads(capsys.readouterr().out.split("sample=")[0])
    assert summary["zero_effective_sample_count"] == 0  # unknown, not zero
    assert summary["mask_missing_sample_count"] == 1
    assert summary["effective_token_count"] is None
    assert summary["token_missing_rate"] is None
    assert summary["oldest_lag_max"] == 6  # version-level metric unaffected


def test_cli_rejects_a_non_object_record(tmp_path, capsys):
    # json.loads(b"null") succeeds with None, which is the same sentinel as a
    # skipped torn tail. A complete-but-wrong-shaped line must be an error, not
    # a silent disappearance of one train record.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    train = root / "train" / "step_00000003_dp_000.jsonl"
    train.parent.mkdir(parents=True)
    train.write_bytes(b"null\n" + json.dumps(TRAIN_ROW).encode("utf-8") + b"\n")
    _write_committed_stage(root)

    assert main([str(root)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{train}:1" in captured.err
    assert "non-object JSON" in captured.err


def test_cli_rejects_a_corrupt_line_that_is_not_the_tail(tmp_path, capsys):
    # A crash can only tear the FINAL line. A damaged record in the middle of
    # the train stream means the consumption evidence is incomplete; skipping
    # it would relabel a consumed sample as "no-train-record" and report a
    # training population that silently shrank.
    root = tmp_path / "run-1"
    _write_jsonl(root / "trajectories" / "shard_00.jsonl", [TRAJECTORY_ROW])
    train = root / "train" / "step_00000003_dp_000.jsonl"
    train.parent.mkdir(parents=True)
    corrupt = b'{"schema_version": "4.0.0", "samples": [{"sample_ex'
    train.write_bytes(corrupt + b"\n" + json.dumps(TRAIN_ROW).encode("utf-8") + b"\n")
    _write_committed_stage(root)

    assert main([str(root)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""  # no report built on a damaged stream
    assert f"{train}:1" in captured.err
    assert "only a torn final line may be skipped" in captured.err


def test_cli_rejects_missing_run_dir(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([str(tmp_path / "no-such-run")])
    assert excinfo.value.code == 2  # argparse parser.error
    assert "run directory not found" in capsys.readouterr().err
