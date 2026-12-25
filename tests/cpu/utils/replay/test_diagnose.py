# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Structured diagnosis, cohort triage and baseline diff tests."""

from __future__ import annotations

import json

import pytest
import torch

from relax.utils.replay.capture import build_bundle_from_record
from relax.utils.replay.diagnose import (
    DiagnosisStatus,
    diagnose_bundle,
    diagnose_path,
    diff_diagnoses,
)
from tests.utils.replay.helpers import build_grpo_bundle, make_capture_record, resign_metadata_checksums


def test_diagnose_bundle_pass_reports_metadata_and_stages(tmp_path):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle")
    diagnosis = diagnose_bundle(bundle)

    assert diagnosis.status == DiagnosisStatus.PASS.value
    assert diagnosis.first_divergent_stage is None
    assert diagnosis.bundle_id == "b-00001"
    assert diagnosis.validation["valid"] is True
    assert diagnosis.sample_count == 4
    assert diagnosis.payload_count == 6
    assert diagnosis.identity["actor_step_id"] == {"rollout_id": 120, "step_id": 0}
    assert diagnosis.stage_contracts["loss.value"] == "unsupported"
    stages = {stage.stage: stage for stage in diagnosis.stages}
    assert list(stages) == ["sample", "advantage.kl", "advantage.estimate", "loss.policy", "loss.value"]
    assert stages["sample"].status == "pass"
    assert stages["loss.value"].status == "skipped"
    assert stages["advantage.estimate"].mismatch_count == 0


def test_diagnose_bundle_divergence_summarizes_scope_and_fields(tmp_path):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle", corrupt="reward")
    diagnosis = diagnose_bundle(bundle)

    assert diagnosis.status == DiagnosisStatus.FAIL.value
    assert diagnosis.first_divergent_stage == "advantage.estimate"
    stage = next(stage for stage in diagnosis.stages if stage.stage == "advantage.estimate")
    assert stage.status == "fail"
    assert stage.failure_categories == ["tolerance"]
    assert stage.mismatch_count > 0
    assert stage.max_abs_error > 0
    assert stage.affected_samples
    assert set(stage.affected_samples) <= {"s-0", "s-1"}
    assert stage.affected_groups == {"g-0": stage.mismatch_count}
    assert stage.affected_batches == {"mb-0007": stage.mismatch_count}
    assert stage.field_mismatches == {"advantages": stage.mismatch_count}
    assert len(stage.divergences) <= 10


def test_diagnose_bundle_invalid_reports_integrity_category(tmp_path):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle")
    (bundle / "COMPLETE").unlink()
    diagnosis = diagnose_bundle(bundle)

    assert diagnosis.status == DiagnosisStatus.INVALID.value
    assert diagnosis.validation["valid"] is False
    assert "integrity" in diagnosis.failure_categories
    assert diagnosis.stages == []
    assert diagnosis.message


@pytest.mark.parametrize(
    ("mutate", "category"),
    [
        (lambda index: index["config"].__setitem__("advantage_estimator", "ppo"), "unsupported_topology"),
        (lambda index: index["identity"]["rank"].__setitem__("cp", 2), "unsupported_topology"),
    ],
)
def test_diagnose_bundle_unsupported_topology(tmp_path, mutate, category):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle")
    index_path = bundle / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    mutate(index)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(bundle)

    diagnosis = diagnose_bundle(bundle)

    assert diagnosis.status == DiagnosisStatus.UNSUPPORTED.value
    assert diagnosis.failure_categories == [category]
    assert diagnosis.validation["valid"] is False


def test_diagnose_bundle_classifies_non_finite_payload(tmp_path):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle", corrupt="nan")
    diagnosis = diagnose_bundle(bundle)

    assert diagnosis.status == DiagnosisStatus.INVALID.value
    assert diagnosis.failure_categories == ["non_finite"]


def test_diagnose_bundle_classifies_missing_expected_and_exact_field(tmp_path):
    missing_bundle = build_grpo_bundle(tmp_path / "missing")[0]
    expected_path = missing_bundle / "expected.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    expected.pop("loss.policy")
    expected_path.write_text(json.dumps(expected), encoding="utf-8")
    resign_metadata_checksums(missing_bundle)

    missing = diagnose_bundle(missing_bundle)
    missing_stage = next(stage for stage in missing.stages if stage.stage == "loss.policy")
    assert missing.status == DiagnosisStatus.FAIL.value
    assert missing_stage.failure_categories == ["missing_expected"]
    assert "no expected loss metrics recorded" in missing_stage.message

    field_bundle = build_grpo_bundle(tmp_path / "field")[0]
    expected_path = field_bundle / "expected.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    del expected["loss.policy"]["pg_loss"]
    expected_path.write_text(json.dumps(expected), encoding="utf-8")
    resign_metadata_checksums(field_bundle)

    field = diagnose_bundle(field_bundle)
    field_stage = next(stage for stage in field.stages if stage.stage == "loss.policy")
    assert field.status == DiagnosisStatus.FAIL.value
    assert field_stage.failure_categories == ["exact_field"]
    assert field_stage.field_mismatches == {"pg_loss": 1}
    assert field_stage.mismatch_count == 1


def test_diagnose_path_capture_directory_aggregates_bundles(tmp_path):
    build_grpo_bundle(tmp_path / "pass")
    build_grpo_bundle(tmp_path / "fail", corrupt="reward")

    report = diagnose_path(tmp_path)

    assert report.status == DiagnosisStatus.FAIL.value
    assert [bundle.key for bundle in report.bundles] == ["fail", "pass"]
    assert report.summary["pass"] == 1
    assert report.summary["fail"] == 1
    assert report.cohorts == []
    by_key = {bundle.key: bundle for bundle in report.bundles}
    assert by_key["pass"].status == DiagnosisStatus.PASS.value
    assert by_key["fail"].first_divergent_stage == "advantage.estimate"


def test_diagnose_path_incomplete_cohort_is_partial(tmp_path):
    record0 = make_capture_record("b-cohort")
    record0.capture_rank = 0
    record0.expected_ranks = [0, 1]
    rank0 = build_bundle_from_record(record0, tmp_path)

    report = diagnose_path(tmp_path)

    assert report.status == DiagnosisStatus.PARTIAL.value
    assert report.summary["partial"] == 1
    assert [
        (cohort.path, cohort.expected_ranks, cohort.present_ranks, cohort.missing_ranks) for cohort in report.cohorts
    ] == [("b-cohort", [0, 1], [0], [1])]
    assert report.cohorts[0].complete is False
    assert report.bundles[0].key == "b-cohort/rank-0"
    assert report.bundles[0].failure_categories == ["incomplete_cohort"]
    assert diagnose_bundle(rank0).status == DiagnosisStatus.PARTIAL.value

    direct = diagnose_path(tmp_path / "b-cohort")
    assert direct.status == DiagnosisStatus.PARTIAL.value
    assert direct.cohorts[0].path == "b-cohort"
    assert direct.bundles[0].key == "rank-0"

    record1 = make_capture_record("b-cohort")
    record1.capture_rank = 1
    record1.expected_ranks = [0, 1]
    build_bundle_from_record(record1, tmp_path)

    completed = diagnose_path(tmp_path)
    assert completed.status == DiagnosisStatus.PASS.value
    assert completed.cohorts[0].complete is True
    assert completed.cohorts[0].missing_ranks == []
    assert [bundle.status for bundle in completed.bundles] == ["pass", "pass"]


def test_diagnose_path_missing_root_is_invalid(tmp_path):
    report = diagnose_path(tmp_path / "missing")
    assert report.status == DiagnosisStatus.INVALID.value
    assert report.summary["invalid"] == 1
    assert report.bundles[0].failure_categories == ["missing_bundle"]

    not_bundle = tmp_path / "not-a-bundle"
    not_bundle.write_text("not a directory", encoding="utf-8")
    file_report = diagnose_path(not_bundle)
    assert file_report.status == DiagnosisStatus.INVALID.value
    assert file_report.bundles[0].failure_categories == ["integrity"]


def test_diff_diagnoses_classifies_changes(tmp_path):
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    build_grpo_bundle(baseline_root / "regressed")
    build_grpo_bundle(baseline_root / "fixed", corrupt="reward")
    build_grpo_bundle(baseline_root / "removed")
    build_grpo_bundle(baseline_root / "same")
    build_grpo_bundle(candidate_root / "regressed", corrupt="reward")
    build_grpo_bundle(candidate_root / "fixed")
    build_grpo_bundle(candidate_root / "added")
    build_grpo_bundle(candidate_root / "same")

    baseline = diagnose_path(baseline_root)
    candidate = diagnose_path(candidate_root)
    diff = diff_diagnoses(baseline, candidate)

    changes = {change.key: change for change in diff.changes}
    assert changes["regressed"].change == "regression"
    assert changes["regressed"].details == ["pass -> fail"]
    assert changes["fixed"].change == "fixed"
    assert changes["fixed"].details == ["fail -> pass"]
    assert changes["added"].change == "added"
    assert changes["added"].candidate_status == "pass"
    assert changes["removed"].change == "removed"
    assert changes["removed"].baseline_status == "pass"
    assert changes["same"].change == "unchanged"
    assert diff.summary == {"added": 1, "removed": 1, "regression": 1, "fixed": 1, "changed": 0, "unchanged": 1}
    assert diff.has_regressions is True
    assert diff.baseline_root == str(baseline_root)
    assert diff.candidate_root == str(candidate_root)


def test_diff_diagnoses_stage_move_direction(tmp_path):
    old_log_probs = torch.tensor([0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5])
    baseline = diagnose_path(
        build_grpo_bundle(tmp_path / "baseline", corrupt="mask_token", old_log_probs=old_log_probs)[0]
    )
    candidate = diagnose_path(build_grpo_bundle(tmp_path / "candidate", corrupt="reward")[0])

    earlier = diff_diagnoses(baseline, candidate).changes[0]
    assert earlier.baseline_first_divergent_stage == "loss.policy"
    assert earlier.candidate_first_divergent_stage == "advantage.estimate"
    assert earlier.change == "regression"
    assert any("first_divergent_stage changed" in detail for detail in earlier.details)

    later = diff_diagnoses(candidate, baseline).changes[0]
    assert later.change == "changed"
    assert diff_diagnoses(candidate, baseline).has_regressions is False
