# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Iterable
from typing import TYPE_CHECKING

from relax.utils.speculative import SpeculativeCounts, SpeculativeGeneration


if TYPE_CHECKING:
    from relax.utils.types import Sample


def _counter_metrics(
    counts: list[SpeculativeCounts],
    total: int,
    prefix: str,
    *,
    coverage_known: bool = True,
) -> dict[str, int | float]:
    metrics: dict[str, int | float] = {}
    for numerator, denominator, ratio_name, cohort in (
        ("accepted", "proposed", "accept_rate", "accept"),
        ("completion", "verify", "tokens_per_verify", "verify"),
    ):
        pairs = [(getattr(item, numerator), getattr(item, denominator)) for item in counts]
        pairs = [(top, bottom) for top, bottom in pairs if top is not None and bottom is not None]
        top_sum = sum(top for top, _ in pairs)
        bottom_sum = sum(bottom for _, bottom in pairs)
        metrics[f"{prefix}{numerator}_total"] = top_sum
        metrics[f"{prefix}{denominator}_total"] = bottom_sum
        metrics[f"{prefix}{cohort}_covered_count"] = len(pairs)
        metrics[f"{prefix}{cohort}_uncovered_count"] = total - len(pairs)
        if total and coverage_known:
            metrics[f"{prefix}{cohort}_count_coverage"] = len(pairs) / total
        if bottom_sum > 0:
            metrics[f"{prefix}{ratio_name}"] = top_sum / bottom_sum
    return metrics


def _reduce_speculative_batch(
    samples: Iterable["Sample"],
) -> tuple[dict[str, int | float], dict[tuple[str, str], SpeculativeGeneration]]:
    generations: dict[tuple[str, str], SpeculativeGeneration] = {}
    conflicts: set[tuple[str, str]] = set()
    ordinary_counts: list[SpeculativeCounts] = []
    agentic_samples = legacy_samples = invalid_records = record_occurrences = 0
    for sample in samples:
        records = sample.spec_generations
        if records is None:
            counts = sample.spec_info.counts
            # Agentic trace without records is old data, not an ordinary sample.
            if counts is not None and "agentic_trace" not in (sample.metadata or {}):
                ordinary_counts.append(counts)
            else:
                legacy_samples += 1
            continue
        agentic_samples += 1
        if not isinstance(records, list):
            invalid_records += 1
            continue
        sample_session = sample.session_id
        record_occurrences += len(records)
        for raw_record in records:
            record = SpeculativeGeneration.from_dict(raw_record)
            if record is None or (sample_session is not None and sample_session != record.session_id):
                invalid_records += 1
                continue
            key = (record.session_id, record.generation_id)
            existing = generations.get(key)
            if existing is not None and existing != record:
                conflicts.add(key)
            generations[key] = record

    metrics: dict[str, int | float] = {
        "spec/agentic_sample_count": agentic_samples,
        "spec/ordinary_sample_count": len(ordinary_counts),
        "spec/legacy_sample_count": legacy_samples,
        "spec/record_occurrence_count": record_occurrences,
        "spec/unique_generation_count": len(generations),
        "spec/conflicting_generation_count": len(conflicts),
        "spec/invalid_record_count": invalid_records,
    }
    metrics.update(
        _counter_metrics(
            [record.counts for key, record in generations.items() if key not in conflicts],
            len(generations),
            "spec/",
            coverage_known=invalid_records == 0,
        )
    )
    if ordinary_counts:
        metrics.update(_counter_metrics(ordinary_counts, len(ordinary_counts), "spec/sample/"))
    return metrics, generations


def compute_speculative_metrics(samples: Iterable["Sample"]) -> dict[str, int | float]:
    """Compute speculative metrics for one exported batch."""
    metrics, _ = _reduce_speculative_batch(samples)
    return metrics


def _sample_counts(
    sample: "Sample", generations: dict[tuple[str, str], SpeculativeGeneration]
) -> SpeculativeCounts | None:
    """Sum validated records within a sample for the legacy averages."""
    records = sample.spec_generations
    if records is None:
        return sample.spec_info.counts

    total = SpeculativeCounts(0, 0, 0, 0)
    identities = {(record["session_id"], record["generation_id"]) for record in records}
    for identity in identities:
        total = total.plus(generations[identity].counts)
    return total


def compute_speculative_log_metrics(
    samples: list["Sample"],
    *,
    enabled: bool = False,
) -> dict[str, int | float]:
    """Return existing-log keys without requiring a configured global
    engine."""
    if not enabled:
        for sample in samples:
            info = sample.spec_info
            counts = info.counts
            if (
                sample.spec_generations is not None
                or "agentic_trace" in (sample.metadata or {})
                or (
                    counts is not None
                    and any(value is not None for value in (counts.accepted, counts.proposed, counts.verify))
                )
                or info.spec_draft_token_num > 0
                or info.spec_verify_ct > 0
            ):
                break
        else:
            return {}

    metrics, generations = _reduce_speculative_batch(samples)

    if (
        not samples
        or metrics["spec/legacy_sample_count"]
        or metrics["spec/conflicting_generation_count"]
        or metrics["spec/invalid_record_count"]
        or (metrics["spec/agentic_sample_count"] and metrics["spec/ordinary_sample_count"])
    ):
        return metrics

    sample_counts = [_sample_counts(sample, generations) for sample in samples]
    for numerator, denominator, key in (
        ("accepted", "proposed", "spec_accept_rate"),
        ("completion", "verify", "spec_accept_length"),
    ):
        pairs = [
            (getattr(counts, numerator), getattr(counts, denominator))
            for counts in sample_counts
            if counts is not None
        ]

        if len(pairs) == len(samples) and all(
            top is not None and bottom is not None and bottom > 0 for top, bottom in pairs
        ):
            metrics[key] = sum(top / bottom for top, bottom in pairs) / len(pairs)

    return metrics
