# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Structured offline diagnosis for replay bundles.

This module sits on top of the deterministic replay primitives. It runs bundle
validation and replay once, classifies failures, aggregates multiple bundles /
cohorts in a capture directory, and compares two diagnoses for regressions.
It does not change replay math or bundle schema semantics.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from relax.utils.replay.bundle import cohort_expected_ranks
from relax.utils.replay.report import StageResult, StageStatus
from relax.utils.replay.runner import replay
from relax.utils.replay.schema import STAGE_ORDER
from relax.utils.replay.validate import ValidationResult, validate_bundle


class DiagnosisStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INVALID = "invalid"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class FailureCategory(str, Enum):
    INTEGRITY = "integrity"
    SCHEMA = "schema"
    MISSING_EXPECTED = "missing_expected"
    SHAPE_MISMATCH = "shape_mismatch"
    TOLERANCE = "tolerance"
    EXACT_FIELD = "exact_field"
    NON_FINITE = "non_finite"
    UNSUPPORTED_TOPOLOGY = "unsupported_topology"
    REPLAY_ERROR = "replay_error"
    INCOMPLETE_COHORT = "incomplete_cohort"
    MISSING_BUNDLE = "missing_bundle"


@dataclass
class StageDiagnosis:
    stage: str
    status: str
    message: str = ""
    failure_categories: list[str] = field(default_factory=list)
    mismatch_count: int = 0
    non_finite_count: int = 0
    max_abs_error: float | None = None
    affected_samples: dict[str, int] = field(default_factory=dict)
    affected_groups: dict[str, int] = field(default_factory=dict)
    affected_batches: dict[str, int] = field(default_factory=dict)
    field_mismatches: dict[str, int] = field(default_factory=dict)
    divergences: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Diagnosis:
    key: str
    path: str
    bundle_id: str | None
    status: str
    first_divergent_stage: str | None = None
    failure_categories: list[str] = field(default_factory=list)
    validation: dict[str, Any] = field(default_factory=dict)
    identity: dict[str, Any] = field(default_factory=dict)
    producer: dict[str, Any] = field(default_factory=dict)
    format_version: str | None = None
    sample_count: int = 0
    stage_contracts: dict[str, str] = field(default_factory=dict)
    payload_count: int = 0
    message: str = ""
    stages: list[StageDiagnosis] = field(default_factory=list)


@dataclass
class CohortInfo:
    path: str
    expected_ranks: list[int]
    present_ranks: list[int]
    missing_ranks: list[int]
    complete: bool


@dataclass
class DiagnosisReport:
    root: str
    status: str
    bundles: list[Diagnosis]
    cohorts: list[CohortInfo]
    summary: dict[str, int]
    baseline: BaselineDiff | None = None


@dataclass
class BaselineChange:
    key: str
    change: str
    baseline_status: str | None = None
    candidate_status: str | None = None
    baseline_first_divergent_stage: str | None = None
    candidate_first_divergent_stage: str | None = None
    details: list[str] = field(default_factory=list)


@dataclass
class BaselineDiff:
    baseline_root: str
    candidate_root: str
    changes: list[BaselineChange]
    summary: dict[str, int]

    @property
    def has_regressions(self) -> bool:
        return any(change.change in ("regression", "removed") for change in self.changes)


_STATUS_VALUES = tuple(status.value for status in DiagnosisStatus)
_CHANGE_VALUES = ("added", "removed", "regression", "fixed", "changed", "unchanged")
_STAGE_INDEX = {stage.value: index for index, stage in enumerate(STAGE_ORDER)}


def _failure_name(category: FailureCategory) -> str:
    return category.value


def _classify_validation_errors(errors: list[str]) -> list[str]:
    categories: set[str] = set()
    for error in errors:
        lower = error.lower()
        if "cohort" in lower and any(token in lower for token in ("incomplete", "missing complete", "expected_ranks")):
            categories.add(_failure_name(FailureCategory.INCOMPLETE_COHORT))
        elif "contains nan or inf" in lower:
            categories.add(_failure_name(FailureCategory.NON_FINITE))
        elif "unsupported" in lower and any(
            token in lower for token in ("advantage_estimator", "context parallel", "topology")
        ):
            categories.add(_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY))
        elif any(token in lower for token in ("no expected", "expected output", "expected payload")):
            categories.add(_failure_name(FailureCategory.MISSING_EXPECTED))
        elif any(
            token in lower for token in ("checksum", "byte size", "missing", "not found", "read failed", "payload")
        ):
            categories.add(_failure_name(FailureCategory.INTEGRITY))
        elif any(token in lower for token in ("duplicate", "no samples", "invalid", "unsupported", "closure")):
            categories.add(_failure_name(FailureCategory.SCHEMA))
        else:
            categories.add(_failure_name(FailureCategory.INTEGRITY))
    return sorted(categories) or [_failure_name(FailureCategory.INTEGRITY)]


def _validation_status(categories: list[str]) -> str:
    if categories == [_failure_name(FailureCategory.INCOMPLETE_COHORT)]:
        return DiagnosisStatus.PARTIAL.value
    if categories == [_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY)]:
        return DiagnosisStatus.UNSUPPORTED.value
    return DiagnosisStatus.INVALID.value


def _classify_stage(result: StageResult) -> list[str]:
    if result.status != StageStatus.FAIL:
        return []
    categories: set[str] = set()
    message = result.message.lower()
    if result.non_finite_count:
        categories.add(_failure_name(FailureCategory.NON_FINITE))
    if "shape mismatch" in message:
        categories.add(_failure_name(FailureCategory.SHAPE_MISMATCH))
    if "unsupported" in message or "capability=" in message:
        categories.add(_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY))
    if "no expected" in message or ("missing" in message and "expected" in message) or "upstream" in message:
        categories.add(_failure_name(FailureCategory.MISSING_EXPECTED))
    for divergence in result.divergences:
        if divergence.abs_error is None:
            categories.add(_failure_name(FailureCategory.EXACT_FIELD))
        else:
            categories.add(_failure_name(FailureCategory.TOLERANCE))
    if not categories:
        categories.add(_failure_name(FailureCategory.REPLAY_ERROR))
    return sorted(categories)


def _sample_scope(index: dict[str, Any], identity: dict[str, Any]) -> dict[str, dict[str, str | None]]:
    """Map sample ids to human-readable semantic group and micro-batch labels."""
    raw_groups = identity.get("semantic_group_ids")
    group_ids = raw_groups if isinstance(raw_groups, list) else []
    scope: dict[str, dict[str, str | None]] = {}
    samples = index.get("samples", [])
    if not isinstance(samples, list):
        return scope
    for record in samples:
        if not isinstance(record, dict) or not isinstance(record.get("sample_id"), str):
            continue
        sample_id = record["sample_id"]
        group_index = record.get("group_index")
        group: str | None = None
        if isinstance(group_index, int):
            if 0 <= group_index < len(group_ids):
                group = str(group_ids[group_index])
            else:
                group = f"group-{group_index}"
        batch = record.get("micro_batch_id")
        scope[sample_id] = {"group": group, "batch": batch if isinstance(batch, str) else None}
    return scope


def _stage_diagnosis(result: StageResult, scope: dict[str, dict[str, str | None]]) -> StageDiagnosis:
    affected = dict(sorted(result.affected_samples.items()))
    fields = dict(sorted(result.field_mismatches.items()))
    if not affected:
        for divergence in result.divergences:
            if divergence.sample_id is not None:
                affected[divergence.sample_id] = affected.get(divergence.sample_id, 0) + 1
    if not fields:
        for divergence in result.divergences:
            fields[divergence.field] = fields.get(divergence.field, 0) + 1
    groups: dict[str, int] = {}
    batches: dict[str, int] = {}
    for sample_id, count in affected.items():
        entry = scope.get(sample_id)
        if not entry:
            continue
        group = entry.get("group")
        batch = entry.get("batch")
        if group:
            groups[group] = groups.get(group, 0) + count
        if batch:
            batches[batch] = batches.get(batch, 0) + count
    return StageDiagnosis(
        stage=result.stage,
        status=result.status.value,
        message=result.message,
        failure_categories=_classify_stage(result),
        mismatch_count=result.mismatch_count or len(result.divergences),
        non_finite_count=result.non_finite_count,
        max_abs_error=result.max_abs_error,
        affected_samples=affected,
        affected_groups=dict(sorted(groups.items())),
        affected_batches=dict(sorted(batches.items())),
        field_mismatches=fields,
        divergences=[asdict(divergence) for divergence in result.divergences],
    )


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_bundle_metadata(path: Path) -> dict[str, Any]:
    manifest = _read_json_dict(path / "manifest.json")
    index = _read_json_dict(path / "index.json")
    contracts = manifest.get("stage_contracts", {})
    payloads = manifest.get("payloads", {})
    samples = index.get("samples", [])
    bundle_id = index.get("bundle_id") if isinstance(index.get("bundle_id"), str) else manifest.get("bundle_id")
    identity = index.get("identity", {}) if isinstance(index.get("identity"), dict) else {}
    return {
        "bundle_id": bundle_id if isinstance(bundle_id, str) else None,
        "identity": identity,
        "sample_scope": _sample_scope(index, identity),
        "producer": manifest.get("producer", {}) if isinstance(manifest.get("producer"), dict) else {},
        "format_version": manifest.get("format_version") if isinstance(manifest.get("format_version"), str) else None,
        "sample_count": len(samples) if isinstance(samples, list) else 0,
        "stage_contracts": {
            str(stage): str(contract.get("capability", ""))
            for stage, contract in sorted(contracts.items())
            if isinstance(contract, dict)
        }
        if isinstance(contracts, dict)
        else {},
        "payload_count": len(payloads) if isinstance(payloads, dict) else 0,
    }


def diagnose_bundle(path: str | Path, *, key: str | None = None) -> Diagnosis:
    """Validate and replay one bundle, returning a serializable diagnosis."""
    bundle_path = Path(path)
    metadata = _read_bundle_metadata(bundle_path)
    try:
        validation = validate_bundle(bundle_path)
    except Exception as exc:  # noqa: BLE001 — diagnosis must surface read failures as data
        validation = ValidationResult(valid=False, errors=[f"bundle read failed: {exc}"])
    validation_dict = {
        "valid": validation.valid,
        "errors": list(validation.errors),
        "warnings": list(validation.warnings),
    }
    sample_scope = metadata["sample_scope"]
    base = dict(
        key=key if key is not None else bundle_path.name or ".",
        path=str(bundle_path),
        bundle_id=metadata["bundle_id"],
        validation=validation_dict,
        identity=metadata["identity"],
        producer=metadata["producer"],
        format_version=metadata["format_version"],
        sample_count=metadata["sample_count"],
        stage_contracts=metadata["stage_contracts"],
        payload_count=metadata["payload_count"],
    )
    if not validation.valid:
        categories = (
            [_failure_name(FailureCategory.MISSING_BUNDLE)]
            if not bundle_path.exists()
            else _classify_validation_errors(validation.errors)
        )
        return Diagnosis(
            **base,
            status=_validation_status(categories),
            failure_categories=categories,
            message="; ".join(validation.errors),
        )

    try:
        replay_report = replay(bundle_path)
    except Exception as exc:  # noqa: BLE001 — diagnosis must report replay failures as data
        message = str(exc)
        lower = message.lower()
        categories = [_failure_name(FailureCategory.REPLAY_ERROR)]
        status = DiagnosisStatus.FAIL.value
        if "unsupported replay topology" in lower:
            categories = [_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY)]
            status = DiagnosisStatus.UNSUPPORTED.value
        elif "shape mismatch" in lower:
            categories = [_failure_name(FailureCategory.SHAPE_MISMATCH)]
        return Diagnosis(**base, status=status, failure_categories=categories, message=message)

    stages = [_stage_diagnosis(result, sample_scope) for result in replay_report.stages]
    categories = sorted({category for stage in stages for category in stage.failure_categories})
    status = DiagnosisStatus.PASS.value if replay_report.passed else DiagnosisStatus.FAIL.value
    return Diagnosis(
        **base,
        status=status,
        first_divergent_stage=replay_report.first_divergent_stage,
        failure_categories=categories,
        stages=stages,
    )


def _is_bundle_dir(path: Path) -> bool:
    return path.is_dir() and ((path / "index.json").is_file() or (path / "manifest.json").is_file())


def _relative_key(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _rank_from_dir_name(name: str) -> int | None:
    if not name.startswith("rank-"):
        return None
    suffix = name[len("rank-") :]
    try:
        return int(suffix)
    except ValueError:
        return None


def _complete_ranks(cohort_dir: Path) -> list[int] | None:
    ranks = _read_json_dict(cohort_dir / "COMPLETE").get("ranks")
    if (
        isinstance(ranks, list)
        and ranks
        and all(isinstance(rank, int) and not isinstance(rank, bool) for rank in ranks)
    ):
        return [int(rank) for rank in ranks]
    return None


def _cohort_info(cohort_dir: Path, root: Path) -> tuple[CohortInfo | None, list[Path]]:
    if not cohort_dir.is_dir():
        return None, []
    rank_dirs = sorted(
        (path for path in cohort_dir.iterdir() if path.is_dir() and _rank_from_dir_name(path.name) is not None),
        key=lambda path: _rank_from_dir_name(path.name) or 0,
    )
    if not rank_dirs:
        return None, []
    present = [rank for rank in (_rank_from_dir_name(path.name) for path in rank_dirs) if rank is not None]
    expected = cohort_expected_ranks(cohort_dir) or _complete_ranks(cohort_dir)
    if expected is None:
        expected = list(present)
    missing = sorted(set(expected) - set(present))
    complete_ranks = _complete_ranks(cohort_dir)
    complete = complete_ranks is not None and not missing and sorted(complete_ranks) == sorted(expected)
    path = cohort_dir.name if cohort_dir == root else _relative_key(cohort_dir, root)
    info = CohortInfo(
        path=path,
        expected_ranks=list(expected),
        present_ranks=present,
        missing_ranks=missing,
        complete=complete,
    )
    return info, rank_dirs


def _discover_bundles_and_cohorts(root: Path) -> tuple[list[Path], list[CohortInfo]]:
    if _is_bundle_dir(root):
        return [root], []
    if not root.is_dir():
        return [], []
    root_cohort, root_rank_dirs = _cohort_info(root, root)
    if root_cohort is not None:
        return root_rank_dirs, [root_cohort]
    bundles: list[Path] = []
    cohorts: list[CohortInfo] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if _is_bundle_dir(child):
            bundles.append(child)
            continue
        info, rank_dirs = _cohort_info(child, root)
        if info is None:
            continue
        cohorts.append(info)
        bundles.extend(rank_dirs)
    return bundles, cohorts


def _report_status(bundles: list[Diagnosis], cohorts: list[CohortInfo]) -> str:
    summary = {status: 0 for status in _STATUS_VALUES}
    for diagnosis in bundles:
        summary[diagnosis.status] = summary.get(diagnosis.status, 0) + 1
    if summary.get(DiagnosisStatus.FAIL.value):
        return DiagnosisStatus.FAIL.value
    if summary.get(DiagnosisStatus.INVALID.value) or not bundles:
        return DiagnosisStatus.INVALID.value
    if summary.get(DiagnosisStatus.UNSUPPORTED.value):
        return DiagnosisStatus.UNSUPPORTED.value
    if any(not cohort.complete or cohort.missing_ranks for cohort in cohorts):
        return DiagnosisStatus.PARTIAL.value
    if summary.get(DiagnosisStatus.PARTIAL.value):
        return DiagnosisStatus.PARTIAL.value
    return DiagnosisStatus.PASS.value


def diagnose_path(path: str | Path) -> DiagnosisReport:
    """Diagnose a single bundle, a capture directory, or a cohort directory."""
    root = Path(path)
    bundles, cohorts = _discover_bundles_and_cohorts(root)
    if not bundles and not cohorts:
        # Let validate report a useful missing/empty bundle error.
        diagnosis = diagnose_bundle(root, key=".")
        return DiagnosisReport(
            root=str(root),
            status=DiagnosisStatus.INVALID.value,
            bundles=[diagnosis],
            cohorts=[],
            summary={status: int(diagnosis.status == status) for status in _STATUS_VALUES},
        )
    diagnoses = [diagnose_bundle(bundle, key=_relative_key(bundle, root)) for bundle in bundles]
    summary = {status: 0 for status in _STATUS_VALUES}
    for diagnosis in diagnoses:
        summary[diagnosis.status] = summary.get(diagnosis.status, 0) + 1
    return DiagnosisReport(
        root=str(root),
        status=_report_status(diagnoses, cohorts),
        bundles=diagnoses,
        cohorts=cohorts,
        summary=summary,
    )


def _stage_rank(stage: str | None) -> int | None:
    if stage is None:
        return None
    return _STAGE_INDEX.get(stage)


def _metrics_signature(diagnosis: Diagnosis) -> list[tuple[str, str, int, int, float | None, list[str]]]:
    return [
        (
            stage.stage,
            stage.status,
            stage.mismatch_count,
            stage.non_finite_count,
            stage.max_abs_error,
            stage.failure_categories,
        )
        for stage in diagnosis.stages
    ]


def _diff_entry(key: str, baseline: Diagnosis | None, candidate: Diagnosis | None) -> BaselineChange:
    if baseline is None and candidate is not None:
        return BaselineChange(
            key=key,
            change="added",
            candidate_status=candidate.status,
            candidate_first_divergent_stage=candidate.first_divergent_stage,
            details=[f"bundle added in candidate ({candidate.status})"],
        )
    if candidate is None and baseline is not None:
        return BaselineChange(
            key=key,
            change="removed",
            baseline_status=baseline.status,
            baseline_first_divergent_stage=baseline.first_divergent_stage,
            details=[f"bundle missing in candidate (baseline status {baseline.status})"],
        )
    assert baseline is not None and candidate is not None
    change = BaselineChange(
        key=key,
        change="unchanged",
        baseline_status=baseline.status,
        candidate_status=candidate.status,
        baseline_first_divergent_stage=baseline.first_divergent_stage,
        candidate_first_divergent_stage=candidate.first_divergent_stage,
    )
    if baseline.status == DiagnosisStatus.PASS.value and candidate.status != DiagnosisStatus.PASS.value:
        change.change = "regression"
        change.details.append(f"pass -> {candidate.status}")
        return change
    if baseline.status != DiagnosisStatus.PASS.value and candidate.status == DiagnosisStatus.PASS.value:
        change.change = "fixed"
        change.details.append(f"{baseline.status} -> pass")
        return change
    if baseline.status != candidate.status:
        change.change = "changed"
        change.details.append(f"status changed: {baseline.status} -> {candidate.status}")
        return change
    if baseline.first_divergent_stage != candidate.first_divergent_stage:
        baseline_rank = _stage_rank(baseline.first_divergent_stage)
        candidate_rank = _stage_rank(candidate.first_divergent_stage)
        change.details.append(
            f"first_divergent_stage changed: {baseline.first_divergent_stage or '<none>'} -> "
            f"{candidate.first_divergent_stage or '<none>'}"
        )
        if baseline_rank is not None and candidate_rank is not None and candidate_rank < baseline_rank:
            change.change = "regression"
        else:
            change.change = "changed"
        return change
    if _metrics_signature(baseline) != _metrics_signature(candidate):
        change.change = "changed"
        change.details.append("stage metrics or failure categories changed")
    return change


def diff_diagnoses(baseline: DiagnosisReport, candidate: DiagnosisReport) -> BaselineDiff:
    """Compare a baseline and candidate diagnosis by relative bundle key."""
    baseline_by_key = {diagnosis.key: diagnosis for diagnosis in baseline.bundles}
    candidate_by_key = {diagnosis.key: diagnosis for diagnosis in candidate.bundles}
    changes = [
        _diff_entry(key, baseline_by_key.get(key), candidate_by_key.get(key))
        for key in sorted(set(baseline_by_key) | set(candidate_by_key))
    ]
    summary = {change: 0 for change in _CHANGE_VALUES}
    for item in changes:
        summary[item.change] = summary.get(item.change, 0) + 1
    return BaselineDiff(
        baseline_root=baseline.root,
        candidate_root=candidate.root,
        changes=changes,
        summary=summary,
    )


def baseline_to_dict(diff: BaselineDiff | None) -> dict[str, Any] | None:
    if diff is None:
        return None
    payload = asdict(diff)
    payload["has_regressions"] = diff.has_regressions
    return payload


def report_to_dict(report: DiagnosisReport) -> dict[str, Any]:
    payload = asdict(report)
    payload["baseline"] = baseline_to_dict(report.baseline)
    return payload
