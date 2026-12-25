# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Structured offline diagnosis for replay bundles.

This module sits on top of the deterministic replay primitives. It runs bundle
validation and replay once, classifies failures, aggregates multiple bundles /
cohorts in a capture directory, and compares two diagnoses for regressions.
It does not change replay math or bundle schema semantics.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from relax.utils.replay.report import StageResult, StageStatus
from relax.utils.replay.runner import replay_bundle
from relax.utils.replay.schema import STAGE_ORDER
from relax.utils.replay.validate import ValidationResult, validate_bundle_with_loaded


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


_INCOMPLETE_COHORT_PATTERNS = (
    re.compile(r"cohort .+ is incomplete \(missing complete\) for multi-rank bundle "),
    re.compile(r"cohort .+ ranks .+ != expected_ranks "),
)

_SCHEMA_TOKENS = (
    "unsupported bundle format version",
    "identity must set exactly one of",
    "invalid actor step coordinate",
    "invalid rollout id",
    "has no group_index",
    "has invalid lengths",
    "loss_mask length",
    "reward length",
    "duplicate sample_id",
    "bundle index has no samples",
    "dependency closure",
    "closure does not cover",
    "malformed complete",
    "manifest bundle_id",
    "sample record",
)

_INTEGRITY_TOKENS = (
    "checksum",
    "byte size",
    "missing complete",
    "missing payload",
    "missing rank shard",
    "payload file",
    "payload ",
    "bundle directory not found",
    "no such file",
    "not found",
    "could not be loaded",
    "dtype",
    "shape ",
    "incomplete",
    "rank shards do not match",
    "payloads",
)


def _validation_payload(error: str) -> str:
    return error.removeprefix("bundle read failed: ")


_MISSING_EXPECTED_PATTERNS = (
    re.compile(r"^missing expected\.json in "),
    re.compile(r"no such file or directory: .*expected\.json['\"]?$"),
)


def _classify_validation_errors(errors: list[str]) -> list[str]:
    categories: set[str] = set()
    for error in errors:
        payload = _validation_payload(error.strip())
        lower = payload.lower()
        if lower.startswith("payload ") and "contains nan or inf" in lower:
            categories.add(_failure_name(FailureCategory.NON_FINITE))
        elif any(pattern.search(lower) for pattern in _INCOMPLETE_COHORT_PATTERNS):
            categories.add(_failure_name(FailureCategory.INCOMPLETE_COHORT))
        elif lower.startswith("unsupported advantage_estimator") or lower.startswith(
            "unsupported context parallel cp="
        ):
            categories.add(_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY))
        elif any(token in lower for token in _SCHEMA_TOKENS):
            categories.add(_failure_name(FailureCategory.SCHEMA))
        elif any(pattern.search(lower) for pattern in _MISSING_EXPECTED_PATTERNS):
            categories.add(_failure_name(FailureCategory.MISSING_EXPECTED))
        elif any(token in lower for token in ("no expected", "expected output", "expected payload")):
            categories.add(_failure_name(FailureCategory.MISSING_EXPECTED))
        elif lower.startswith("'") and lower.endswith("'") and " " not in lower:
            # KeyError from a missing schema field in manifest/index JSON.
            categories.add(_failure_name(FailureCategory.SCHEMA))
        elif any(token in lower for token in _INTEGRITY_TOKENS):
            categories.add(_failure_name(FailureCategory.INTEGRITY))
        else:
            categories.add(_failure_name(FailureCategory.INTEGRITY))
    return sorted(categories)


def _validation_status(categories: list[str]) -> str:
    if categories == [_failure_name(FailureCategory.INCOMPLETE_COHORT)]:
        return DiagnosisStatus.PARTIAL.value
    if categories == [_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY)]:
        return DiagnosisStatus.UNSUPPORTED.value
    return DiagnosisStatus.INVALID.value


def _classify_stage(result: StageResult, *, non_finite_count: int = 0) -> list[str]:
    if result.status != StageStatus.FAIL:
        return []
    categories: set[str] = set()
    message = result.message.lower()
    if non_finite_count or result.non_finite_count:
        categories.add(_failure_name(FailureCategory.NON_FINITE))
    if "shape mismatch" in message:
        categories.add(_failure_name(FailureCategory.SHAPE_MISMATCH))
    if "unsupported" in message or "capability=" in message:
        categories.add(_failure_name(FailureCategory.UNSUPPORTED_TOPOLOGY))
    if "no expected" in message or ("missing" in message and "expected" in message) or "upstream" in message:
        categories.add(_failure_name(FailureCategory.MISSING_EXPECTED))
    for divergence in result.divergences:
        if (divergence.actual is not None and not math.isfinite(divergence.actual)) or (
            divergence.expected is not None and not math.isfinite(divergence.expected)
        ):
            categories.add(_failure_name(FailureCategory.NON_FINITE))
        if divergence.abs_error is None:
            categories.add(_failure_name(FailureCategory.EXACT_FIELD))
        elif math.isfinite(divergence.abs_error):
            categories.add(_failure_name(FailureCategory.TOLERANCE))
    if not categories:
        categories.add(_failure_name(FailureCategory.REPLAY_ERROR))
    return sorted(categories)


def _sample_scope(index: dict[str, Any]) -> dict[str, dict[str, str | None]]:
    """Map sample ids to semantic group and micro-batch labels.

    Group labels follow identity._sample_to_group (``g-{group_index}``) so a
    reported group id can be passed back to ``replay --group``.
    """
    scope: dict[str, dict[str, str | None]] = {}
    samples = index.get("samples", [])
    if not isinstance(samples, list):
        return scope
    for record in samples:
        if not isinstance(record, dict) or not isinstance(record.get("sample_id"), str):
            continue
        sample_id = record["sample_id"]
        group_index = record.get("group_index")
        group = f"g-{group_index}" if isinstance(group_index, int) and not isinstance(group_index, bool) else None
        batch = record.get("micro_batch_id")
        scope[sample_id] = {"group": group, "batch": batch if isinstance(batch, str) else None}
    return scope


def _aggregate_stage_metrics(result: StageResult) -> tuple[float | None, int]:
    """Derive scalar-stage error and non-finite summaries without changing replay."""
    divergences = result.divergences
    non_finite = result.non_finite_count
    if not non_finite:
        non_finite = sum(
            1
            for divergence in divergences
            if (divergence.actual is not None and not math.isfinite(divergence.actual))
            or (divergence.expected is not None and not math.isfinite(divergence.expected))
        )
    max_abs_error = result.max_abs_error
    if max_abs_error is None:
        non_finite_abs_error = any(
            divergence.abs_error is not None and not math.isfinite(divergence.abs_error) for divergence in divergences
        )
        if non_finite or non_finite_abs_error:
            max_abs_error = math.inf
        else:
            finite_errors = [
                divergence.abs_error
                for divergence in divergences
                if divergence.abs_error is not None and math.isfinite(divergence.abs_error)
            ]
            if finite_errors:
                max_abs_error = max(finite_errors)
    return max_abs_error, non_finite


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
    max_abs_error, non_finite_count = _aggregate_stage_metrics(result)
    return StageDiagnosis(
        stage=result.stage,
        status=result.status.value,
        message=result.message,
        failure_categories=_classify_stage(result, non_finite_count=non_finite_count),
        mismatch_count=result.mismatch_count or len(result.divergences),
        non_finite_count=non_finite_count,
        max_abs_error=max_abs_error,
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


_IDENTITY_KEYS = (
    "actor_step_id",
    "rollout_id",
    "rollout_partition_ids",
    "consumer_batch_ids",
    "micro_batch_ids",
    "semantic_group_ids",
    "weight_lineage",
    "rank",
)
_PRODUCER_KEYS = ("commit", "dirty_patch_digest", "torch_version")
_RANK_KEYS = ("dp", "tp", "pp", "cp")


def _only_keys(mapping: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        return {}
    return {key: mapping[key] for key in keys if key in mapping}


def _project_identity(raw: Any) -> dict[str, Any]:
    identity = _only_keys(raw, _IDENTITY_KEYS)
    if "actor_step_id" in identity:
        actor = identity["actor_step_id"]
        if isinstance(actor, dict):
            items = _only_keys(actor, ("rollout_id", "step_id"))
            identity["actor_step_id"] = {
                key: value for key, value in items.items() if isinstance(value, int) and not isinstance(value, bool)
            }
            if not identity["actor_step_id"]:
                identity.pop("actor_step_id")
        elif actor is not None:
            identity.pop("actor_step_id")
    if "rollout_id" in identity:
        rollout_id = identity["rollout_id"]
        if rollout_id is not None and not (isinstance(rollout_id, int) and not isinstance(rollout_id, bool)):
            identity.pop("rollout_id")
    if "weight_lineage" in identity:
        lineage = identity["weight_lineage"]
        if isinstance(lineage, dict):
            items = _only_keys(lineage, ("rollout_weight", "actor_weight"))
            identity["weight_lineage"] = {
                key: value for key, value in items.items() if value is None or isinstance(value, str)
            }
        else:
            identity.pop("weight_lineage")
    if "rank" in identity:
        rank = identity["rank"]
        if isinstance(rank, dict):
            identity["rank"] = {
                key: value
                for key, value in _only_keys(rank, _RANK_KEYS).items()
                if isinstance(value, int) and not isinstance(value, bool)
            }
        else:
            identity.pop("rank")
    for key in ("rollout_partition_ids", "consumer_batch_ids", "micro_batch_ids", "semantic_group_ids"):
        if key not in identity:
            continue
        value = identity[key]
        if isinstance(value, list):
            identity[key] = [item for item in value if isinstance(item, str)]
        else:
            identity.pop(key)
    return identity


def _project_producer(raw: Any) -> dict[str, Any]:
    producer = _only_keys(raw, _PRODUCER_KEYS)
    return {
        key: value for key, value in producer.items() if value is None or isinstance(value, (str, int, float, bool))
    }


def _sample_scope_from_loaded(index: Any) -> dict[str, dict[str, str | None]]:
    samples = [
        {
            "sample_id": record.sample_id,
            "group_index": record.group_index,
            "micro_batch_id": record.micro_batch_id,
        }
        for record in index.samples
    ]
    return _sample_scope({"samples": samples})


def _metadata_from_loaded(loaded: Any) -> dict[str, Any]:
    manifest = loaded.manifest
    index = loaded.index
    return {
        "bundle_id": index.bundle_id,
        "identity": _project_identity(asdict(index.identity)),
        "sample_scope": _sample_scope_from_loaded(index),
        "producer": _project_producer(asdict(manifest.producer)),
        "format_version": manifest.format_version,
        "sample_count": len(index.samples),
        "stage_contracts": {
            stage.value: contract.capability.value
            for stage, contract in sorted(manifest.stage_contracts.items(), key=lambda item: item[0].value)
        },
        "payload_count": len(manifest.payloads),
    }


def _read_bundle_metadata(path: Path) -> dict[str, Any]:
    manifest = _read_json_dict(path / "manifest.json")
    index = _read_json_dict(path / "index.json")
    contracts = manifest.get("stage_contracts", {})
    payloads = manifest.get("payloads", {})
    samples = index.get("samples", [])
    bundle_id = index.get("bundle_id") if isinstance(index.get("bundle_id"), str) else manifest.get("bundle_id")
    identity = _project_identity(index.get("identity", {}))
    return {
        "bundle_id": bundle_id if isinstance(bundle_id, str) else None,
        "identity": identity,
        "sample_scope": _sample_scope(index),
        "producer": _project_producer(manifest.get("producer", {})),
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
    try:
        validation, loaded = validate_bundle_with_loaded(bundle_path)
    except Exception as exc:  # noqa: BLE001 — diagnosis must surface read failures as data
        validation = ValidationResult(valid=False, errors=[f"bundle read failed: {exc}"])
        loaded = None
    metadata = _metadata_from_loaded(loaded) if loaded is not None else _read_bundle_metadata(bundle_path)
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

    assert loaded is not None
    try:
        replay_report = replay_bundle(loaded, record_stage_errors=True)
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


def _parse_rank_list(value: Any) -> list[int] | None:
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(rank, int) and not isinstance(rank, bool) for rank in value):
        return None
    ranks = [int(rank) for rank in value]
    if len(set(ranks)) != len(ranks):
        return None
    return ranks


def _read_json_value(path: Path) -> tuple[Any | None, bool]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), True
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None, False


def _cohort_anchor(actor_step_id: Any, rollout_id: Any) -> tuple[str, Any] | None:
    if actor_step_id is None and rollout_id is None:
        return None
    if isinstance(actor_step_id, dict):
        actor = _only_keys(actor_step_id, ("rollout_id", "step_id"))
        actor_step_id = {
            key: value for key, value in actor.items() if isinstance(value, int) and not isinstance(value, bool)
        }
    try:
        actor_key = json.dumps(actor_step_id, sort_keys=True)
        rollout_key = (
            rollout_id
            if rollout_id is None or (isinstance(rollout_id, int) and not isinstance(rollout_id, bool))
            else json.dumps(rollout_id, sort_keys=True)
        )
        return actor_key, rollout_key
    except (TypeError, ValueError):
        return None


def _scan_parent_shards(
    cohort_dir: Path,
) -> tuple[dict[int, tuple[str, Any] | None], set[tuple[int, ...]], bool]:
    anchors: dict[int, tuple[str, Any] | None] = {}
    expected_sets: set[tuple[int, ...]] = set()
    malformed = False
    for path in sorted(cohort_dir.iterdir()):
        if not path.is_file() or not path.name.startswith("COMPLETE."):
            continue
        suffix = path.name[len("COMPLETE.") :]
        if not suffix.isdigit():
            continue
        rank = int(suffix)
        data, ok = _read_json_value(path)
        if not ok or not isinstance(data, dict):
            malformed = True
            continue
        if "expected_ranks" in data:
            ranks = _parse_rank_list(data.get("expected_ranks"))
            if ranks is None:
                malformed = True
            else:
                expected_sets.add(tuple(ranks))
        anchors[rank] = _cohort_anchor(data.get("actor_step_id"), data.get("rollout_id"))
    return anchors, expected_sets, malformed


def _rank_bundle_info(rank_dir: Path, rank: int) -> tuple[list[int] | None, tuple[str, Any] | None, bool]:
    malformed = False
    expected: list[int] | None = None
    complete_path = rank_dir / "COMPLETE"
    complete_raw, ok = _read_json_value(complete_path)
    if not ok or not isinstance(complete_raw, dict):
        malformed = True
    else:
        if _parse_rank_list(complete_raw.get("ranks")) != [rank]:
            malformed = True
        if "expected_ranks" in complete_raw:
            expected = _parse_rank_list(complete_raw.get("expected_ranks"))
            if expected is None:
                malformed = True

    shard_raw, shard_ok = _read_json_value(rank_dir / f"COMPLETE.{rank}")
    if not shard_ok or not isinstance(shard_raw, dict):
        malformed = True
        shard_raw = None
    if expected is None and isinstance(shard_raw, dict) and "expected_ranks" in shard_raw:
        expected = _parse_rank_list(shard_raw.get("expected_ranks"))
        if expected is None:
            malformed = True

    index_raw, index_ok = _read_json_value(rank_dir / "index.json")
    anchor: tuple[str, Any] | None = None
    if index_ok and isinstance(index_raw, dict) and isinstance(index_raw.get("identity"), dict):
        identity = index_raw["identity"]
        anchor = _cohort_anchor(identity.get("actor_step_id"), identity.get("rollout_id"))
    if anchor is None and isinstance(shard_raw, dict):
        anchor = _cohort_anchor(shard_raw.get("actor_step_id"), shard_raw.get("rollout_id"))
    if anchor is None:
        malformed = True
    return expected, anchor, malformed


def _parent_complete_info(
    cohort_dir: Path,
) -> tuple[bool, list[int] | None, bool, dict[int, tuple[str, Any] | None], bool]:
    path = cohort_dir / "COMPLETE"
    if not path.is_file():
        return False, None, False, {}, False
    data, ok = _read_json_value(path)
    if not ok or not isinstance(data, dict):
        return True, None, True, {}, False
    ranks = _parse_rank_list(data.get("ranks")) if "ranks" in data else None
    malformed = ranks is None
    shards_declared = False
    anchors: dict[int, tuple[str, Any] | None] = {}
    shards_raw = data.get("shards")
    if "shards" in data:
        if not isinstance(shards_raw, dict):
            malformed = True
        elif shards_raw:
            shards_declared = True
            for key, shard in shards_raw.items():
                if not isinstance(key, str) or not key.isdigit() or not isinstance(shard, dict):
                    malformed = True
                    continue
                anchors[int(key)] = _cohort_anchor(shard.get("actor_step_id"), shard.get("rollout_id"))
    return True, ranks, malformed, anchors, shards_declared


def _cohort_info(cohort_dir: Path, root: Path) -> tuple[CohortInfo | None, list[Path]]:
    if not cohort_dir.is_dir():
        return None, []
    rank_dirs = sorted(
        (path for path in cohort_dir.iterdir() if path.is_dir() and _rank_from_dir_name(path.name) is not None),
        key=lambda path: _rank_from_dir_name(path.name) or 0,
    )
    raw_present = [rank for rank in (_rank_from_dir_name(path.name) for path in rank_dirs) if rank is not None]
    present = sorted(set(raw_present))
    duplicate_ranks = len(raw_present) != len(present)
    parent_exists, parent_ranks, parent_malformed, parent_shard_anchors, shards_declared = _parent_complete_info(
        cohort_dir
    )
    parent_shards, parent_expected_sets, parent_shards_malformed = _scan_parent_shards(cohort_dir)
    has_shard_sentinel = any(path.is_file() and path.name.startswith("COMPLETE.") for path in cohort_dir.iterdir())
    path = cohort_dir.name if cohort_dir == root else _relative_key(cohort_dir, root)
    if not rank_dirs:
        if not parent_exists and not has_shard_sentinel:
            return None, []
        if parent_ranks is not None:
            expected = list(parent_ranks)
        elif len(parent_expected_sets) == 1:
            expected = list(next(iter(parent_expected_sets)))
        else:
            expected = []
        info = CohortInfo(
            path=path,
            expected_ranks=expected,
            present_ranks=[],
            missing_ranks=sorted(set(expected)),
            complete=False,
        )
        return info, []

    malformed = parent_malformed or parent_shards_malformed or duplicate_ranks
    anchors: dict[int, tuple[str, Any] | None] = {}
    rank_expected_sets: set[tuple[int, ...]] = set()
    for rank_dir, rank in zip(rank_dirs, raw_present, strict=False):
        expected_ranks, anchor, bad = _rank_bundle_info(rank_dir, rank)
        malformed = malformed or bad
        anchors[rank] = anchor
        if expected_ranks is not None:
            rank_expected_sets.add(tuple(expected_ranks))

    candidates = parent_expected_sets | rank_expected_sets
    if parent_ranks is not None:
        candidates.add(tuple(parent_ranks))
    if len(candidates) > 1:
        malformed = True
    if len(parent_expected_sets) == 1:
        expected = list(next(iter(parent_expected_sets)))
    elif len(rank_expected_sets) == 1:
        expected = list(next(iter(rank_expected_sets)))
    elif parent_ranks is not None:
        expected = list(parent_ranks)
    else:
        expected = list(present)

    missing = sorted(set(expected) - set(present))
    extra = set(present) - set(expected)
    rank_anchors = [anchors[rank] for rank in present]
    anchors_consistent = bool(rank_anchors) and all(anchor is not None for anchor in rank_anchors)
    anchors_consistent = anchors_consistent and len(set(rank_anchors)) == 1
    for rank, anchor in parent_shard_anchors.items():
        if anchor is None or rank not in anchors or anchors[rank] != anchor:
            anchors_consistent = False
    for rank, anchor in parent_shards.items():
        if anchor is None or rank not in expected or anchors.get(rank) != anchor:
            anchors_consistent = False

    complete = not malformed and not missing and not extra and anchors_consistent
    if len(expected) > 1:
        complete = (
            complete
            and parent_exists
            and parent_ranks == expected
            and (not shards_declared or set(parent_shard_anchors) == set(expected))
        )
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
    if summary.get(DiagnosisStatus.INVALID.value):
        return DiagnosisStatus.INVALID.value
    if summary.get(DiagnosisStatus.UNSUPPORTED.value):
        return DiagnosisStatus.UNSUPPORTED.value
    if any(not cohort.complete or cohort.missing_ranks for cohort in cohorts):
        return DiagnosisStatus.PARTIAL.value
    if summary.get(DiagnosisStatus.PARTIAL.value):
        return DiagnosisStatus.PARTIAL.value
    if not bundles:
        return DiagnosisStatus.INVALID.value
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


def _normalized_metric(value: float | None) -> float | str | None:
    if value is None:
        return None
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def _metrics_signature(diagnosis: Diagnosis) -> list[tuple[str, str, int, int, float | str | None, list[str]]]:
    return [
        (
            stage.stage,
            stage.status,
            stage.mismatch_count,
            stage.non_finite_count,
            _normalized_metric(stage.max_abs_error),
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
