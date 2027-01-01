# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Structured diagnosis, cohort triage and baseline diff tests."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
import torch

from relax.utils.replay.bundle import BundleReader, sha256_file
from relax.utils.replay.capture import build_bundle_from_record
from relax.utils.replay.diagnose import (
    DiagnosisStatus,
    _stage_diagnosis,
    diagnose_bundle,
    diagnose_path,
    diff_diagnoses,
)
from relax.utils.replay.report import FieldDivergence, StageResult, StageStatus
from relax.utils.replay.report_render import render_json
from relax.utils.replay.validate import validate_bundle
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


def _edit_expected_scalar(bundle: Path, stage: str, field: str, value: float) -> None:
    expected_path = bundle / "expected.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    expected[stage][field] = value
    expected_path.write_text(json.dumps(expected, allow_nan=True), encoding="utf-8")
    resign_metadata_checksums(bundle)


def _replace_payload_shape(bundle: Path, name: str, tensor: torch.Tensor) -> None:
    payload_path = bundle / "payloads" / f"{name}.pt"
    torch.save(tensor, payload_path)
    checksum = sha256_file(payload_path)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payloads"][name].update(
        shape=list(tensor.shape),
        bytes=payload_path.stat().st_size,
        sha256=checksum,
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for shard_path in sorted(bundle.glob("COMPLETE.*")):
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        if name in shard.get("payloads", {}):
            shard["payloads"][name] = checksum
            shard_path.write_text(json.dumps(shard), encoding="utf-8")
    resign_metadata_checksums(bundle)


def test_diagnose_cohort_handles_malformed_shard_and_missing_parent_shards(tmp_path):
    record0 = make_capture_record("b-cohort")
    record0.capture_rank = 0
    record0.expected_ranks = [0, 1]
    build_bundle_from_record(record0, tmp_path)

    shard = tmp_path / "b-cohort" / "COMPLETE.0"
    shard.write_text("null", encoding="utf-8")
    malformed = diagnose_path(tmp_path)
    assert malformed.status == DiagnosisStatus.PARTIAL.value
    assert malformed.cohorts[0].expected_ranks == [0, 1]
    assert malformed.cohorts[0].missing_ranks == [1]
    assert malformed.cohorts[0].complete is False

    shard.unlink()
    missing_shard = diagnose_path(tmp_path / "b-cohort")
    assert missing_shard.status == DiagnosisStatus.PARTIAL.value
    assert missing_shard.cohorts[0].expected_ranks == [0, 1]
    assert missing_shard.cohorts[0].missing_ranks == [1]
    assert missing_shard.cohorts[0].complete is False


def test_diagnose_cohort_single_rank_without_parent_complete_is_complete(tmp_path):
    cohort = tmp_path / "cohort"
    build_grpo_bundle(cohort / "rank-0")

    report = diagnose_path(cohort)

    assert report.status == DiagnosisStatus.PASS.value
    assert report.cohorts[0].expected_ranks == [0]
    assert report.cohorts[0].present_ranks == [0]
    assert report.cohorts[0].missing_ranks == []
    assert report.cohorts[0].complete is True
    assert report.bundles[0].key == "rank-0"


def test_diagnose_cohort_detects_order_anchor_and_extra_rank(tmp_path):
    def build_complete_cohort(directory: Path) -> Path:
        for rank in (0, 1):
            record = make_capture_record("b-cohort")
            record.capture_rank = rank
            record.expected_ranks = [0, 1]
            build_bundle_from_record(record, directory)
        return directory / "b-cohort"

    cohort = build_complete_cohort(tmp_path / "order")
    complete_path = cohort / "COMPLETE"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    complete["ranks"] = [1, 0]
    complete_path.write_text(json.dumps(complete), encoding="utf-8")
    order = diagnose_path(tmp_path / "order")
    assert order.status == DiagnosisStatus.PARTIAL.value
    assert order.cohorts[0].complete is False

    complete["ranks"] = [0, 1]
    complete["shards"]["1"]["actor_step_id"] = {"rollout_id": 121, "step_id": 0}
    complete_path.write_text(json.dumps(complete), encoding="utf-8")
    anchor = diagnose_path(tmp_path / "order")
    assert anchor.status == DiagnosisStatus.PARTIAL.value
    assert anchor.cohorts[0].complete is False

    extra_root = tmp_path / "extra"
    extra_cohort = build_complete_cohort(extra_root)
    shutil.copytree(extra_cohort / "rank-0", extra_cohort / "rank-2")
    extra = diagnose_path(extra_root)
    assert extra.status == DiagnosisStatus.PARTIAL.value
    assert extra.cohorts[0].present_ranks == [0, 1, 2]
    assert extra.cohorts[0].complete is False


def test_diagnose_validation_categories_ignore_path_words_and_classify_schema(tmp_path):
    path_named_cohort = tmp_path / "cohort_debug" / "incomplete_bundle"
    bundle, _, _ = build_grpo_bundle(path_named_cohort)
    (bundle / "COMPLETE").unlink()
    missing_complete = diagnose_bundle(bundle)
    assert missing_complete.status == DiagnosisStatus.INVALID.value
    assert missing_complete.failure_categories == ["integrity"]

    manifest_bundle = build_grpo_bundle(tmp_path / "schema")[0]
    manifest_path = manifest_bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = "1.0.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    resign_metadata_checksums(manifest_bundle)
    schema_version = diagnose_bundle(manifest_bundle)
    assert schema_version.status == DiagnosisStatus.INVALID.value
    assert schema_version.failure_categories == ["schema"]

    missing_field_bundle = build_grpo_bundle(tmp_path / "missing-field")[0]
    index_path = missing_field_bundle / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    del index["samples"]
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(missing_field_bundle)
    missing_field = diagnose_bundle(missing_field_bundle)
    assert missing_field.status == DiagnosisStatus.INVALID.value
    assert missing_field.failure_categories == ["schema"]


def test_diagnose_early_stage_shape_mismatch_is_regression(tmp_path):
    old_log_probs = torch.tensor([0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5])
    baseline = diagnose_path(
        build_grpo_bundle(tmp_path / "baseline", corrupt="mask_token", old_log_probs=old_log_probs)[0]
    )
    candidate_bundle = build_grpo_bundle(tmp_path / "candidate")[0]
    _replace_payload_shape(candidate_bundle, "kl", torch.zeros(4))
    assert validate_bundle(candidate_bundle).valid is True

    candidate = diagnose_path(candidate_bundle)
    assert candidate.status == DiagnosisStatus.FAIL.value
    assert candidate.bundles[0].first_divergent_stage == "advantage.kl"
    kl_stage = next(stage for stage in candidate.bundles[0].stages if stage.stage == "advantage.kl")
    assert kl_stage.status == "fail"
    assert kl_stage.failure_categories == ["shape_mismatch"]

    diff = diff_diagnoses(baseline, candidate)
    assert diff.changes[0].baseline_first_divergent_stage == "loss.policy"
    assert diff.changes[0].candidate_first_divergent_stage == "advantage.kl"
    assert diff.changes[0].change == "regression"


def test_diagnose_scalar_metrics_and_non_finite_serialization(tmp_path):
    baseline_bundle = build_grpo_bundle(tmp_path / "baseline")[0]
    _edit_expected_scalar(baseline_bundle, "loss.policy", "pg_loss", 0.001)
    candidate_bundle = build_grpo_bundle(tmp_path / "candidate")[0]
    _edit_expected_scalar(candidate_bundle, "loss.policy", "pg_loss", 0.1)

    baseline = diagnose_bundle(baseline_bundle)
    candidate = diagnose_bundle(candidate_bundle)
    baseline_stage = next(stage for stage in baseline.stages if stage.stage == "loss.policy")
    candidate_stage = next(stage for stage in candidate.stages if stage.stage == "loss.policy")
    assert baseline_stage.max_abs_error == pytest.approx(0.001)
    assert candidate_stage.max_abs_error == pytest.approx(0.1)
    diff = diff_diagnoses(diagnose_path(baseline_bundle), diagnose_path(candidate_bundle))
    assert diff.changes[0].change == "changed"
    assert diff.changes[0].details == ["stage metrics or failure categories changed"]

    nan_bundle = build_grpo_bundle(tmp_path / "nan")[0]
    _edit_expected_scalar(nan_bundle, "loss.policy", "pg_loss", float("nan"))
    nan_diag = diagnose_bundle(nan_bundle)
    nan_stage = next(stage for stage in nan_diag.stages if stage.stage == "loss.policy")
    assert nan_stage.non_finite_count == 1
    assert math.isinf(nan_stage.max_abs_error)
    assert nan_stage.failure_categories == ["non_finite"]

    rendered = render_json(diagnose_path(nan_bundle))
    parsed = json.loads(
        rendered,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"non-finite literal {value}")),
    )
    json_stage = next(stage for stage in parsed["bundles"][0]["stages"] if stage["stage"] == "loss.policy")
    assert json_stage["max_abs_error"] == "Infinity"
    assert json_stage["divergences"][0]["expected"] == "NaN"

    nan_candidate_bundle = build_grpo_bundle(tmp_path / "nan-candidate")[0]
    _edit_expected_scalar(nan_candidate_bundle, "loss.policy", "pg_loss", float("nan"))
    self_diff = diff_diagnoses(diagnose_path(nan_bundle), diagnose_path(nan_candidate_bundle))
    assert self_diff.changes[0].change == "unchanged"


def test_diagnose_group_labels_follow_replay_group_ids(tmp_path):
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle", corrupt="reward")
    index_path = bundle / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["identity"]["semantic_group_ids"] = []
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(bundle)

    diagnosis = diagnose_bundle(bundle)

    stage = next(stage for stage in diagnosis.stages if stage.stage == "advantage.estimate")
    assert stage.affected_groups == {"g-0": stage.mismatch_count}


def test_diagnose_bundle_loads_valid_bundle_once(tmp_path, monkeypatch):
    calls = 0
    original_load = BundleReader.load

    def counting_load(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(BundleReader, "load", counting_load)
    bundle, _, _ = build_grpo_bundle(tmp_path / "bundle")

    diagnosis = diagnose_bundle(bundle)

    assert diagnosis.status == DiagnosisStatus.PASS.value
    assert calls == 1


def test_diagnose_cohort_rejects_copied_rank_directory_and_duplicate_rank_names(tmp_path):
    def build_complete_cohort(directory: Path) -> Path:
        for rank in (0, 1):
            record = make_capture_record("b-cohort")
            record.capture_rank = rank
            record.expected_ranks = [0, 1]
            build_bundle_from_record(record, directory)
        return directory / "b-cohort"

    copied_root = tmp_path / "copied"
    copied_cohort = build_complete_cohort(copied_root)
    shutil.rmtree(copied_cohort / "rank-1")
    shutil.copytree(copied_cohort / "rank-0", copied_cohort / "rank-1")
    copied = diagnose_path(copied_root)
    assert copied.status == DiagnosisStatus.PARTIAL.value
    assert copied.cohorts[0].complete is False

    duplicate_root = tmp_path / "duplicate"
    duplicate_cohort = build_complete_cohort(duplicate_root)
    shutil.copytree(duplicate_cohort / "rank-0", duplicate_cohort / "rank-00")
    duplicate = diagnose_path(duplicate_root)
    assert duplicate.status == DiagnosisStatus.PARTIAL.value
    assert duplicate.cohorts[0].complete is False


def test_diagnose_cohort_with_only_sentinel_is_partial(tmp_path):
    record = make_capture_record("b-cohort")
    record.capture_rank = 0
    record.expected_ranks = [0, 1]
    build_bundle_from_record(record, tmp_path)
    cohort = tmp_path / "b-cohort"
    shutil.rmtree(cohort / "rank-0")

    report = diagnose_path(tmp_path)

    assert report.status == DiagnosisStatus.PARTIAL.value
    assert report.bundles == []
    assert len(report.cohorts) == 1
    assert report.cohorts[0].expected_ranks == [0, 1]
    assert report.cohorts[0].present_ranks == []
    assert report.cohorts[0].missing_ranks == [0, 1]
    assert report.cohorts[0].complete is False

    direct = diagnose_path(cohort)
    assert direct.status == DiagnosisStatus.PARTIAL.value
    assert direct.cohorts[0].missing_ranks == [0, 1]

    sibling_root = tmp_path / "sibling"
    sibling_record = make_capture_record("b-cohort")
    sibling_record.capture_rank = 0
    sibling_record.expected_ranks = [0, 1]
    build_bundle_from_record(sibling_record, sibling_root)
    shutil.rmtree(sibling_root / "b-cohort" / "rank-0")
    build_grpo_bundle(sibling_root / "healthy")
    sibling = diagnose_path(sibling_root)
    assert sibling.status == DiagnosisStatus.PARTIAL.value
    assert sibling.summary["pass"] == 1
    assert sibling.cohorts[0].missing_ranks == [0, 1]


def test_diagnose_cohort_anchor_ignores_actor_step_extension_keys(tmp_path):
    for rank in (0, 1):
        record = make_capture_record("b-cohort")
        record.capture_rank = rank
        record.expected_ranks = [0, 1]
        build_bundle_from_record(record, tmp_path)
    rank0 = tmp_path / "b-cohort" / "rank-0"
    index_path = rank0 / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["identity"]["actor_step_id"]["future_extension"] = "ignored"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(rank0)

    report = diagnose_path(tmp_path)

    assert report.status == DiagnosisStatus.PASS.value
    assert report.cohorts[0].complete is True


def test_diagnose_validation_categories_handle_key_errors_and_path_names(tmp_path):
    missing_dtype = build_grpo_bundle(tmp_path / "missing-dtype")[0]
    manifest_path = missing_dtype / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["payloads"]["kl"]["dtype"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    resign_metadata_checksums(missing_dtype)
    dtype_error = diagnose_bundle(missing_dtype)
    assert dtype_error.status == DiagnosisStatus.INVALID.value
    assert dtype_error.failure_categories == ["schema"]

    invalid_lengths = build_grpo_bundle(tmp_path / "invalid-lengths")[0]
    index_path = invalid_lengths / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["samples"][0]["total_length"] = 1
    index_path.write_text(json.dumps(index), encoding="utf-8")
    resign_metadata_checksums(invalid_lengths)
    length_error = diagnose_bundle(invalid_lengths)
    assert length_error.status == DiagnosisStatus.INVALID.value
    assert length_error.failure_categories == ["schema"]

    expected_path_bundle = build_grpo_bundle(tmp_path / "expected.json" / "bundle")[0]
    (expected_path_bundle / "COMPLETE").unlink()
    path_error = diagnose_bundle(expected_path_bundle)
    assert path_error.status == DiagnosisStatus.INVALID.value
    assert path_error.failure_categories == ["integrity"]


def test_stage_diagnosis_preserves_non_finite_tensor_max_error():
    result = StageResult(
        stage="advantage.kl",
        status=StageStatus.FAIL,
        max_abs_error=math.inf,
        non_finite_count=1,
        divergences=[
            FieldDivergence(field="kl", sample_id="s-0", token_offset=0, expected=0.0, actual=0.5, abs_error=0.5),
            FieldDivergence(
                field="kl", sample_id="s-0", token_offset=1, expected=0.0, actual=math.inf, abs_error=math.inf
            ),
        ],
    )

    stage = _stage_diagnosis(result, {})

    assert math.isinf(stage.max_abs_error)
    assert stage.non_finite_count == 1
    assert "non_finite" in stage.failure_categories


def test_diagnose_scalar_mixed_finite_and_non_finite_metrics(tmp_path):
    bundle = build_grpo_bundle(tmp_path / "bundle")[0]
    expected_path = bundle / "expected.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    expected["loss.policy"]["pg_loss"] = 0.001
    expected["loss.policy"]["loss"] = float("nan")
    expected_path.write_text(json.dumps(expected, allow_nan=True), encoding="utf-8")
    resign_metadata_checksums(bundle)

    stage = next(item for item in diagnose_bundle(bundle).stages if item.stage == "loss.policy")

    assert math.isinf(stage.max_abs_error)
    assert stage.non_finite_count == 1
    assert "non_finite" in stage.failure_categories


def test_diagnose_capture_root_ignores_non_shard_sentinel_files(tmp_path):
    root = tmp_path / "capture"
    build_grpo_bundle(root / "healthy")
    (root / "COMPLETE.md").write_text("report", encoding="utf-8")

    report = diagnose_path(root)

    assert report.status == DiagnosisStatus.PASS.value
    assert [bundle.key for bundle in report.bundles] == ["healthy"]
    assert report.cohorts == []

    root_with_parent = tmp_path / "capture-parent"
    build_grpo_bundle(root_with_parent / "healthy")
    (root_with_parent / "COMPLETE").write_text("null", encoding="utf-8")
    parent_report = diagnose_path(root_with_parent)
    assert parent_report.status == DiagnosisStatus.PASS.value
    assert [bundle.key for bundle in parent_report.bundles] == ["healthy"]
    assert parent_report.cohorts == []


def test_diagnose_cohort_rejects_non_integer_actor_step_coordinates(tmp_path):
    for rank in (0, 1):
        record = make_capture_record("b-cohort")
        record.capture_rank = rank
        record.expected_ranks = [0, 1]
        build_bundle_from_record(record, tmp_path)
    cohort = tmp_path / "b-cohort"
    for rank in (0, 1):
        rank_dir = cohort / f"rank-{rank}"
        index_path = rank_dir / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["identity"]["actor_step_id"]["step_id"] = float(rank)
        index_path.write_text(json.dumps(index), encoding="utf-8")
        shard_path = rank_dir / f"COMPLETE.{rank}"
        shard = json.loads(shard_path.read_text(encoding="utf-8"))
        shard["actor_step_id"]["step_id"] = float(rank)
        shard_path.write_text(json.dumps(shard), encoding="utf-8")
        resign_metadata_checksums(rank_dir)
        parent_shard_path = cohort / f"COMPLETE.{rank}"
        parent_shard = json.loads(parent_shard_path.read_text(encoding="utf-8"))
        parent_shard["actor_step_id"]["step_id"] = float(rank)
        parent_shard_path.write_text(json.dumps(parent_shard), encoding="utf-8")
    complete_path = cohort / "COMPLETE"
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    for rank in (0, 1):
        complete["shards"][str(rank)]["actor_step_id"]["step_id"] = float(rank)
    complete_path.write_text(json.dumps(complete), encoding="utf-8")

    report = diagnose_path(tmp_path)

    assert report.status == DiagnosisStatus.PARTIAL.value
    assert report.cohorts[0].complete is False
