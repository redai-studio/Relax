# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Offline weight version staleness audit for agentic asynchronous training.

Joins the trajectory stream (per-span weight versions captured during
generation, ``lineage[].weight_version_spans``) with the train stream
(``consumed_weight_version`` and ``loss_mask`` stamped on consumed samples) by
``sample_export_id``, and reports the staleness metrics defined in
``docs/en/guide/weight-version-audit.md``.

The reported population is what training actually consumed: an exported
trajectory with no train record (filtered out, evaluation-only, or the run
crashed before the update was written) is reported separately as unconfirmed
and never enters the lag means or missing rates.

Fail-closed throughout: a span whose version is null or non-numeric is
explicitly unknown — it never enters a lag mean and is never treated as 0 or
as the newest version; missing versions are reported through dedicated
missing-rate metrics instead. Token-weighted metrics count only tokens the
train loss mask keeps, so masked-out samples cannot dilute the average.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from relax.utils.agentic_obs.merge import merge_train_updates
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _version_or_none(version: str | None) -> int | None:
    """Numeric version strings parse to ints; anything else is unknown.

    ``"7"`` is the actor publication ordinal carried in the JSONL streams.
    ``None`` means the engine did not report a version; a non-numeric string
    (or any non-string) is equally unknown — this audit never guesses.
    """

    if not isinstance(version, str):
        return None
    try:
        return int(version)
    except ValueError:
        return None


class VersionOrdinals:
    """Map raw publication ``version_id``s to consecutive-success ordinals.

    Managed LoRA publication allocates ``version_id`` from the sync-attempt
    counter, so a ``capacity_skipped`` attempt leaves a hole: published 0,
    skipped 1, published 2 is two *successful* publications, not three. Ages
    must difference the successful-publication ordinal, not the raw id.

    The trainer records the mapping in the shared artifact directory. Three
    states follow from how the artifact dir was given:

    - ``raw`` (no artifact dir): ids are used as-is, correct for the
      traditional NCCL path, which only advances on a real publish.
    - ``mapped`` (dir given, mapping read): a version the mapping does not
      know leaves the age unknown rather than reporting a gap as a release.
    - ``unavailable`` (dir given, mapping missing/empty/corrupt/unreadable):
      every ordinal is unknown. Falling back to raw ids here would count the
      holes as releases and inflate every age, so the audit must not guess.
    """

    def __init__(self, mapping: dict[str, int] | None, *, mapping_required: bool = False) -> None:
        self._mapping = mapping or {}
        self._mapping_required = mapping_required

    @classmethod
    def load(cls, artifact_dir: Path | None) -> "VersionOrdinals":
        if artifact_dir is None:
            return cls(None)
        path = artifact_dir / "published-ordinals.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls(None, mapping_required=True)
        if not isinstance(payload, dict):
            return cls(None, mapping_required=True)
        mapping: dict[str, int] = {}
        for key, value in payload.items():
            if isinstance(key, str) and isinstance(value, int):
                mapping[key] = value
        if not mapping:
            # A mapping with no usable entries is as good as no mapping: this
            # run is managed LoRA (the dir was given), so no ordinal is known
            # and the raw ids must not be differenced through their holes.
            return cls(None, mapping_required=True)
        return cls(mapping)

    @property
    def mapping_required(self) -> bool:
        """A managed-LoRA run whose ordinal mapping could not be read."""

        return self._mapping_required

    def ordinal(self, version: str | None) -> int | None:
        """Consecutive-success ordinal, or ``None`` when it cannot be known."""

        raw = _version_or_none(version)
        if raw is None:
            return None
        if self._mapping_required:
            # The ids carry attempt-counter holes; differencing them would age
            # the sample by releases that never happened.
            return None
        if not self._mapping:
            return raw
        return self._mapping.get(str(raw))


def _effective_token_count(span: dict[str, Any], effective_ranges: list[tuple[int, int]]) -> int:
    """Tokens of one span the train loss mask actually keeps.

    ``effective_ranges`` are half-open response-coordinate intervals with a
    nonzero mask value. A masked-out sample still occupies response
    coordinates, so counting its span length would credit tokens training never
    used to the lag average.
    """

    start, end = span.get("token_start", 0), span.get("token_end", 0)
    total = 0
    for range_start, range_end in effective_ranges:
        low, high = max(start, range_start), min(end, range_end)
        if high > low:
            total += high - low
    return total


def compute_sample_stats(
    spans: list[dict[str, Any]],
    consumed_weight_version: str | None,
    effective_ranges: list[tuple[int, int]] | None = None,
    ordinals: VersionOrdinals | None = None,
    completion_weight_version: str | None = None,
    engine_default_weight_version: str | None = None,
    final_ranges: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Per-sample staleness stats over that sample's weight version spans.

    ``spans`` are the ``weight_version_spans`` dicts of one trajectory
    (``version``/``token_start``/``token_end``) in the same coordinates as
    ``effective_ranges``. ``consumed_weight_version`` is the train-side stamp;
    when it is missing every lag is ``None`` rather than 0. Known spans are
    those whose version parses as an int; unknown spans (null or non-numeric
    version) are excluded from lags and counted in the missing rates.

    ``completion_weight_version`` is the confirmed publication of the same
    policy read where the completion marker reaches the ledger (trajectory
    trace field of the same name; managed LoRA reads the publication ledger's
    ``default_version`` at the very start of finalize — the read is ordered
    against every commit on the same actor event loop, and the boundary sits
    one RPC transit after the Session's completion event, so every release
    committing between the Session's completion and the status read is folded
    into the stamp). With it,
    ``post_generation_lag`` is the wait after generation completed rather than
    an upper bound derived from the newest segment; when it is missing — the
    ordinary paths expose no ledger at that event, the read failed or timed
    out, or observability was off — that lag is ``None``.

    ``engine_default_weight_version`` is the separate late observation the
    finalizer probes after the completion boundary (one engine's default
    version, ordinary paths only — the managed path's boundary already comes
    from the ledger, so it writes no second observation). It is kept as its
    own ``engine_default_lag`` column, never as the wait: the probe runs after
    the boundary, so releases that landed in between would otherwise disappear
    from the wait. Absent (``None``) when observability was off or the probe
    failed or timed out.

    ``ordinals`` converts raw publication ids to consecutive-success ordinals,
    so a ``capacity_skipped`` hole is not counted as a release. Without a
    mapping the raw ids are used; a version the mapping does not know leaves
    that span's age unknown rather than reporting a gap as a release.

    Token metrics count only tokens inside ``effective_ranges`` — the loss mask
    training applied to its input — so ``effective_token_count == 0`` marks a
    sample that trained on none of its generation, and ``token_weighted_lag``
    is ``None`` rather than 0 for it. ``effective_ranges is None`` means the
    train record carries no mask: that is missing evidence, not an all-token
    mask, so every token metric is ``None`` and ``mask_known`` is False.
    Span-level counts stay structural: a masked-out span is still reported by
    :func:`_span_rows`.

    ``final_ranges`` is the loss-side final objective mask (the pg-loss term's
    own target after every loss-side zeroing downstream of the training-input
    snapshot — OPSM's whole-sequence zeroing, a rejection-sampling
    ``tis_func``; entropy and KL keep the input-mask reducer and are not covered
    by this scope). When present, the ``final_*`` token metrics restate the
    token-weighted measures over exactly those tokens; when absent — older
    schema, score-centering, or a capture that degraded to unknown — every
    ``final_*`` metric is ``None`` and ``final_mask_known`` is False. The
    input-mask metrics stay computed either way, so the two scopes can be
    compared instead of the final one silently replacing the input one.
    """

    ordinals = ordinals or VersionOrdinals(None)
    mask_known = effective_ranges is not None
    known: list[tuple[int, str, int]] = []  # (ordinal, original string, effective tokens)
    known_tokens = 0
    unknown_tokens = 0
    unknown_spans = 0
    for span in spans:
        tokens = _effective_token_count(span, effective_ranges or [])
        ordinal = ordinals.ordinal(span.get("version"))
        if ordinal is None:
            unknown_tokens += tokens
            unknown_spans += 1
        else:
            known_tokens += tokens
            known.append((ordinal, span.get("version"), tokens))
    total_spans = len(spans)
    effective_tokens = known_tokens + unknown_tokens

    stats: dict[str, Any] = {
        "mask_known": mask_known,
        # Without a mask these counts are unknown, not zero: reporting 0 would
        # claim the sample trained on nothing when the evidence is simply absent.
        "known_token_count": known_tokens if mask_known else None,
        "unknown_token_count": unknown_tokens if mask_known else None,
        "effective_token_count": effective_tokens if mask_known else None,
        "spans_count": total_spans,
        "unknown_spans": unknown_spans,
    }
    if known:
        min_version = min(item[0] for item in known)
        max_version = max(item[0] for item in known)
        stats["oldest_version"] = next(item[1] for item in known if item[0] == min_version)
        stats["newest_version"] = next(item[1] for item in known if item[0] == max_version)
        stats["generation_span"] = max_version - min_version
    else:
        stats["oldest_version"] = None
        stats["newest_version"] = None
        stats["generation_span"] = None
    stats["span_missing_rate"] = unknown_spans / total_spans if total_spans else None
    # Without a mask the token denominators are unknown, not zero: a missing
    # mask must not read as "this sample trained on nothing".
    stats["token_missing_rate"] = unknown_tokens / effective_tokens if mask_known and effective_tokens else None

    current = ordinals.ordinal(consumed_weight_version)
    if known and current is not None:
        stats["oldest_lag"] = current - min_version
        stats["newest_lag"] = current - max_version
        # Age of the newest generation segment, not of the moment generation
        # finished: a release that landed after the last segment was produced
        # (e.g. while the final tool call returned) is counted here.
        stats["newest_segment_lag"] = current - max_version
        # The wait after generation completed, measured from the confirmed
        # publication read at the completion event rather than from the newest
        # segment. Unknown when that stamp was not captured - never silently
        # replaced by ``newest_segment_lag``, which counts releases that landed
        # while the last tool call was still returning, nor by the late engine
        # probe below, which counts releases that landed after generation
        # finished.
        completion = ordinals.ordinal(completion_weight_version)
        stats["post_generation_lag"] = current - completion if completion is not None else None
        # Zero-effective known spans (fully masked out, or token_start ==
        # token_end) leave nothing to weight: undefined, reported as None
        # rather than a division crash.
        lag_token_sum = sum((current - version) * tokens for version, _, tokens in known) if mask_known else None
        stats["lag_token_sum"] = lag_token_sum
        stats["lag_token_count"] = known_tokens if mask_known else 0
        stats["token_weighted_lag"] = (
            lag_token_sum / known_tokens if lag_token_sum is not None and known_tokens else None
        )
    else:
        stats["oldest_lag"] = None
        stats["newest_lag"] = None
        stats["newest_segment_lag"] = None
        stats["post_generation_lag"] = None
        # The numerator and its denominator travel with the lag so a run-level
        # mean can weight by tokens instead of by sample.
        stats["lag_token_sum"] = None
        stats["lag_token_count"] = 0
        stats["token_weighted_lag"] = None
    # The final-objective scope: the same span/lag arithmetic restricted to the
    # tokens the pg-loss term actually kept after loss-side zeroing. Absent
    # mask evidence stays unknown, exactly like the input mask above.
    final_known = final_ranges is not None
    final_known_tokens = 0
    final_unknown_tokens = 0
    final_known_versions: list[tuple[int, int]] = []  # (ordinal, final tokens)
    if final_known:
        for span in spans:
            tokens = _effective_token_count(span, final_ranges)
            ordinal = ordinals.ordinal(span.get("version"))
            if ordinal is None:
                final_unknown_tokens += tokens
            else:
                final_known_tokens += tokens
                final_known_versions.append((ordinal, tokens))
    stats["final_mask_known"] = final_known
    stats["final_known_token_count"] = final_known_tokens if final_known else None
    stats["final_unknown_token_count"] = final_unknown_tokens if final_known else None
    stats["final_effective_token_count"] = (final_known_tokens + final_unknown_tokens) if final_known else None
    stats["final_token_missing_rate"] = (
        final_unknown_tokens / (final_known_tokens + final_unknown_tokens)
        if final_known and (final_known_tokens + final_unknown_tokens)
        else None
    )
    if current is not None and final_known_versions and final_known_tokens:
        stats["final_lag_token_sum"] = sum((current - version) * tokens for version, tokens in final_known_versions)
        stats["final_lag_token_count"] = final_known_tokens
        stats["final_token_weighted_lag"] = stats["final_lag_token_sum"] / final_known_tokens
    else:
        stats["final_lag_token_sum"] = None
        stats["final_lag_token_count"] = 0
        stats["final_token_weighted_lag"] = None
    # The separately-probed engine default at finalize time: an approximation
    # of the boundary when the exact one is unknown, kept apart because it also
    # swallows every release that landed between completion and the probe. It
    # is decided by the consumption and probe observations alone — a sample
    # whose spans are all unlabelled still yields this column.
    engine_default = ordinals.ordinal(engine_default_weight_version)
    stats["engine_default_lag"] = (
        current - engine_default if current is not None and engine_default is not None else None
    )
    return stats


def _mean(values: list[float]) -> float | None:
    """Arithmetic mean; ``None`` for an empty list so absence stays absence."""

    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    """Median via :mod:`statistics`; ``None`` for an empty list."""

    return statistics.median(values) if values else None


def compute_run_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run-level aggregation over per-sample stat rows.

    Each row carries :func:`compute_sample_stats` output — including the
    ``spans_count`` / ``unknown_spans`` span counts — so detail rows from
    :func:`_detail_row` feed this directly. ``None`` values never enter a
    mean, median, or max: lag distributions cover only samples with a known
    consumed version, the generation-span mean covers only samples with known
    spans, and missing data is quantified by the three missing rates instead.

    ``sample_count`` counts the rows handed in, which the CLI restricts to
    samples training actually consumed. Samples that carry spans but whose loss
    mask keeps no token are counted separately in
    ``zero_effective_sample_count`` and contribute no lag tokens. A row with no
    spans at all (an export predating span capture) is not zero-effective — it
    is simply unmeasured. A row whose train record carries no mask at all is
    counted in ``mask_missing_sample_count`` and contributes nothing to any
    token metric.

    ``token_weighted_lag_mean`` aggregates the per-sample numerators and
    denominators (``lag_token_sum`` / ``lag_token_count``) rather than averaging
    the per-sample ratios, so it is a token-level mean over the whole run: a
    1-token sample cannot weigh as much as a 99-token one.

    The ``final_*`` block restates the same token-weighted aggregation over the
    loss-side final objective mask (the pg-loss term's own target after
    loss-side zeroing; entropy and KL keep the input-mask reducer, so the final
    scope never covers them). Samples whose train record carries no final mask
    — older schema, score-centering, or a capture that degraded to unknown —
    are counted in ``final_mask_missing_sample_count`` and contribute nothing
    to any ``final_*`` metric: missing evidence stays unknown, never an
    input-mask fallback.
    """

    def values(key: str) -> list[Any]:
        return [row[key] for row in rows if row.get(key) is not None]

    oldest_lags = values("oldest_lag")
    newest_lags = values("newest_lag")
    spans_total = sum(row.get("spans_count", 0) for row in rows)
    unknown_spans = sum(row.get("unknown_spans", 0) for row in rows)
    masked = [row for row in rows if row.get("mask_known", True)]
    unmasked_count = len(rows) - len(masked)
    known_tokens = sum(row.get("known_token_count", 0) for row in masked)
    unknown_tokens = sum(row.get("unknown_token_count", 0) for row in masked)
    lag_token_sum = sum(row.get("lag_token_sum") or 0 for row in masked)
    lag_token_count = sum(row.get("lag_token_count", 0) for row in masked)
    all_unknown = [
        row for row in rows if row.get("spans_count", 0) > 0 and row.get("unknown_spans", 0) == row.get("spans_count")
    ]
    zero_effective = [
        row for row in masked if row.get("spans_count", 0) > 0 and row.get("effective_token_count", 0) == 0
    ]
    final_masked = [row for row in rows if row.get("final_mask_known", False)]
    final_missing_count = len(rows) - len(final_masked)
    final_known_tokens = sum(row.get("final_known_token_count", 0) for row in final_masked)
    final_unknown_tokens = sum(row.get("final_unknown_token_count", 0) for row in final_masked)
    final_lag_token_sum = sum(row.get("final_lag_token_sum") or 0 for row in final_masked)
    final_lag_token_count = sum(row.get("final_lag_token_count", 0) for row in final_masked)
    final_zero_effective = [
        row for row in final_masked if row.get("spans_count", 0) > 0 and row.get("final_effective_token_count", 0) == 0
    ]
    final_tokens_total = final_known_tokens + final_unknown_tokens
    tokens_total = known_tokens + unknown_tokens
    return {
        "sample_count": len(rows),
        "lag_sample_count": len(oldest_lags),
        "oldest_lag_mean": _mean(oldest_lags),
        "oldest_lag_median": _median(oldest_lags),
        "oldest_lag_max": max(oldest_lags) if oldest_lags else None,
        "newest_lag_mean": _mean(newest_lags),
        "newest_lag_median": _median(newest_lags),
        "newest_lag_max": max(newest_lags) if newest_lags else None,
        "token_weighted_lag_mean": lag_token_sum / lag_token_count if lag_token_count else None,
        "generation_span_mean": _mean(values("generation_span")),
        "effective_token_count": tokens_total if masked else None,
        "mask_missing_sample_count": unmasked_count,
        "zero_effective_sample_count": len(zero_effective),
        "span_missing_rate": unknown_spans / spans_total if spans_total else None,
        "token_missing_rate": unknown_tokens / tokens_total if tokens_total else None,
        "sample_missing_rate": len(all_unknown) / len(rows) if rows else None,
        # Token metrics describe the mask the train stream snapshotted when the
        # inputs were captured, not the final loss target: OPSM and TIS can zero
        # more tokens downstream of that point. Named in the output so a
        # consumer cannot read the scope off the field names alone.
        "mask_space": "training_input",
        # The final-objective scope, where the train record could prove it.
        # Its token metrics weight by the mask the pg-loss term actually
        # trained on; the samples without that evidence stay in
        # final_mask_missing_sample_count rather than falling back to the
        # input mask, and the input-scope block above remains computed in full.
        "final_token_weighted_lag_mean": final_lag_token_sum / final_lag_token_count
        if final_lag_token_count
        else None,
        "final_effective_token_count": final_tokens_total if final_masked else None,
        "final_mask_missing_sample_count": final_missing_count,
        "final_zero_effective_sample_count": len(final_zero_effective),
        "final_token_missing_rate": final_unknown_tokens / final_tokens_total if final_tokens_total else None,
        # The final scope covers the pg-loss term only: entropy, KL, and the
        # OPD losses keep the input-mask reducer, so "final" never means
        # "every loss component".
        "final_mask_space": "final_pg_loss",
    }


class CorruptStreamError(RuntimeError):
    """A malformed line that cannot be a torn tail.

    A crash can only leave the *final* line of a stream half-written. A bad
    record anywhere else means the audit input itself is damaged, and skipping
    it would silently turn lost consumption evidence into "no train record" —
    the report would understate the training population while looking complete.
    """

    def __init__(self, path: Path, line_number: int, reason: str) -> None:
        super().__init__(
            f"{path}:{line_number}: malformed JSONL record ({reason}); "
            "only a torn final line may be skipped, the rest of the stream is unreadable"
        )
        self.path = path
        self.line_number = line_number


def _non_blank_lines(handle: Any) -> Iterator[tuple[int, bytes]]:
    """Yield ``(1-based line number, raw bytes)`` for every non-blank line."""

    for line_number, raw in enumerate(handle, start=1):
        if raw.strip():
            yield line_number, raw


def _parse_line(path: Path, line_number: int, raw: bytes, *, is_last: bool) -> dict[str, Any] | None:
    """Parse one line, tolerating a torn tail and rejecting corrupt interiors.

    Lines are read as raw bytes and decoded inside the guard: writers emit
    ``ensure_ascii=False`` and trajectories are dominated by CJK text, so a
    random byte cut lands inside a multibyte character for many torn tails.
    Text-mode iteration would raise UnicodeDecodeError from the line iterator
    itself, before any json guard; ``json.loads`` on bytes performs the decode
    and raises the same error inside this try block.

    A line that parses but is not a JSON object is corrupt, not a torn tail:
    ``json.loads(b"null")`` succeeds with ``None``, which would otherwise be
    indistinguishable from the skipped tail and silently drop a whole record.
    """

    try:
        row = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        if not is_last:
            raise CorruptStreamError(path, line_number, type(error).__name__) from error
        # Writer contract (see relax.utils.agentic_obs.writers): a crashed
        # process may leave a partial final line, and a staleness post-mortem
        # on a crashed run is exactly this audit's use case.
        logger.warning("version_audit: skipping torn tail line %s:%d", path, line_number)
        return None
    if not isinstance(row, dict):
        # Not a torn tail: the bytes are complete but the record is the wrong
        # shape, so skipping it would lose consumption evidence.
        raise CorruptStreamError(path, line_number, f"non-object JSON {type(row).__name__}")
    return row


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield one parsed JSON object per non-blank line of a JSONL file.

    Only the file's final line may be malformed; see :func:`_parse_line`. One
    line of lookahead establishes whether the current record is that tail.
    """

    with path.open("rb") as handle:
        pending: tuple[int, bytes] | None = None
        for line_number, raw in _non_blank_lines(handle):
            if pending is not None:
                row = _parse_line(path, *pending, is_last=False)
                if row is not None:
                    yield row
            pending = (line_number, raw)
        if pending is not None:
            row = _parse_line(path, *pending, is_last=True)
            if row is not None:
                yield row


def load_trajectories(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Index trajectory rows by integer ``sample_export_id``.

    Reads every ``trajectories/shard_*.jsonl`` file. ``sample_export_id`` is a
    decimal string since schema v2 and a JSON number before it; ``int()``
    accepts both, so legacy rows join fine — they simply predate span capture
    and show up as empty spans.
    """

    trajectories: dict[int, dict[str, Any]] = {}
    for path in sorted((run_dir / "trajectories").glob("shard_*.jsonl")):
        for row in _iter_jsonl(path):
            export_id = row.get("sample_export_id")
            if export_id is None:
                continue
            trajectories[int(export_id)] = row
    return trajectories


_TRAIN_SHARD_RE = re.compile(r"^(?:overflow_)?step_(\d+)_dp_(\d+)\.jsonl$")


def _train_shard_order(path: Path) -> tuple[int, int, int]:
    """Sort key ``(rollout_id, dp_rank, is_overflow)`` for one train shard.

    ``overflow_`` shards are separate backpressured updates for that
    ``(rollout_id, dp_rank)``, written to a differently-named file rather than
    a rewrite; ordering them last within a step is a tie-break heuristic.
    Lexicographic order is wrong here — ``overflow_...`` precedes ``step_...``
    and would let a stale stamp clobber a newer one — hence the numeric key
    parsed from the filename.
    """

    match = _TRAIN_SHARD_RE.match(path.name)
    assert match is not None, f"not a train shard name: {path.name}"
    return (int(match.group(1)), int(match.group(2)), 1 if path.name.startswith("overflow_") else 0)


@dataclass(frozen=True)
class ConsumedSample:
    """One train-stream sample: what training really consumed.

    ``weight_version`` is the actor's consumed stamp (``None`` = consumed, but
    the version was not captured — still a confirmed training sample).
    ``effective_ranges`` is the loss mask as half-open response-coordinate
    intervals, or ``None`` when the record carries no mask (older schema).
    ``final_ranges`` is the loss-side final objective mask — the pg-loss term's
    own target after every loss-side zeroing downstream of the training-input
    snapshot (OPSM, a rejection-sampling ``tis_func``) — or ``None`` when the
    run could not prove it (older schema, score-centering, or a capture that
    degraded to unknown), which is missing evidence, not an all-token mask.
    ``update_id`` and ``update_status`` tie the sample to the optimizer attempt
    that consumed it; ``update_status`` is ``"committed"`` only when every DP
    rank finished the optimizer step successfully.
    """

    weight_version: str | None
    effective_ranges: list[tuple[int, int]] | None
    update_id: str | None = None
    update_status: str | None = None
    final_ranges: list[tuple[int, int]] | None = None


def _mask_ranges(loss_mask: Any) -> list[tuple[int, int]] | None:
    """Decode a train record's loss mask into nonzero half-open intervals.

    The train stream encodes the mask as ``{"ranges": [[start, end, value]]}``
    over response coordinates; ``value`` is kept as-is (a rescaled mask) so the
    interval set only matters for whether a token trains at all. Used for both
    the training-input mask (``loss_mask``) and the loss-side final objective
    mask (``final_loss_mask``). A missing or malformed mask is unknown
    evidence, not an all-zero mask.
    """

    if not isinstance(loss_mask, dict):
        return None
    ranges = loss_mask.get("ranges")
    if not isinstance(ranges, list):
        return None
    decoded = []
    for item in ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return None
        start, end, value = item
        if value:
            decoded.append((int(start), int(end)))
    return decoded


def load_committed_updates(run_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]] | None:
    """Optimizer outcome per full train update identity.

    A train record is written whenever an update captured its inputs, including
    a step whose optimizer was skipped or failed (see
    :func:`relax.utils.agentic_obs.train_hooks.observe_train_step`, which
    submits in a ``finally``). Presence in ``train/*.jsonl`` therefore means
    "training touched this sample", not "training learned from it".

    :func:`relax.utils.agentic_obs.merge.merge_train_updates` is the existing
    reader for these boundaries and already decides ``committed`` /
    ``failed`` / ``unknown`` from the per-DP outcomes. Reuse it so this audit
    and the rest of the observability tooling agree on what a trained sample is.

    The key is the record contract's full identity —
    ``(run_id, train_generation_id, update_id)`` — not ``update_id`` alone:
    ``update_id`` is derived from ``(rollout_id, step_id)`` and repeats across
    actor-group generations, so keying on it would let one generation's outcome
    overwrite another's. Each value carries the committed ``stage_id``s per DP
    rank, so a train record written by a stale attempt — or stamped with
    another rank's stage — cannot borrow the outcome of a later retry.

    ``None`` means the run has no stage stream at all (an older run, or one
    whose stage writes were never enabled), so the optimizer outcome cannot be
    judged either way. The caller must say so rather than silently reporting an
    empty training population.
    """

    stages_paths = sorted((run_dir / "stages").glob("actor_*.jsonl"))
    if not stages_paths:
        return None
    shards = [path for path in (run_dir / "train").glob("*step_*_dp_*.jsonl") if _TRAIN_SHARD_RE.match(path.name)]
    fragment_rows = [
        row for path in stages_paths for row in _iter_jsonl(path) if row.get("scope") == "update_fragment"
    ]
    inputs = [row for path in shards for row in _iter_jsonl(path)]
    # The merged summary drops per-DP detail, so the stage_id of each DP rank's
    # boundary is collected from the raw fragments. A rank's start and outcome
    # share a stage_id, so one value per rank suffices even when a conflicted
    # update keeps the verdict from ever reaching "committed".
    stage_ids: dict[tuple[str, str, str], dict[int | None, str]] = {}
    for row in fragment_rows:
        if row.get("status") == "start":
            continue
        key = (row.get("run_id"), row.get("train_generation_id"), row.get("update_id"))
        rank_stage = stage_ids.setdefault(key, {})
        rank_stage[row.get("dp_rank")] = row.get("stage_id")
    outcomes: dict[tuple[str, str, str], dict[str, Any]] = {}
    for update in merge_train_updates(fragment_rows, inputs):
        key = (update.get("run_id"), update.get("train_generation_id"), update.get("update_id"))
        outcomes[key] = {"status": update.get("status"), "stage_ids": stage_ids.get(key, {})}
    return outcomes


def load_consumed_samples(
    run_dir: Path, update_outcomes: dict[tuple[str, str, str], dict[str, Any]] | None = None
) -> dict[int, ConsumedSample]:
    """Latest train-stream evidence per sample across train DP shards.

    Presence in the returned mapping *is* the training evidence: a trajectory
    whose export id is absent was exported but never consumed (filtered,
    evaluation-only, or the update never reached disk), so it must not enter
    the training population.

    ``update_outcomes`` (from :func:`load_committed_updates`) rides along so the
    CLI can keep only samples whose optimizer step actually committed. The
    lookup uses the record's full identity and requires a present
    ``stage_id``/``dp_rank`` pair matching the committed boundary of its
    **own** rank — stage ids are per-rank, so a record stamped with another
    rank's stage, or one missing its stage identity, must not inherit any
    verdict, exactly as :func:`relax.utils.agentic_obs.merge.merge_train_updates`
    pairs inputs with attempts. A train record whose attempt was superseded
    therefore does not inherit the retry's verdict either. Passing ``None``
    means the run has no stage stream, so the outcome is unjudged and
    ``update_status`` stays ``None`` on every row.

    Covers both regular ``step_*_dp_*.jsonl`` shards and the
    ``overflow_step_*_dp_*.jsonl`` shards train_hooks writes under backpressure
    — the regime where staleness is most interesting. Shards are ordered by
    ``(rollout_id, dp_rank, is_overflow)``, so a sample consumed by a later
    step always overwrites the earlier stamp.
    """

    consumed: dict[int, ConsumedSample] = {}
    shards = [path for path in (run_dir / "train").glob("*step_*_dp_*.jsonl") if _TRAIN_SHARD_RE.match(path.name)]
    for path in sorted(shards, key=_train_shard_order):
        for row in _iter_jsonl(path):
            update_id = row.get("update_id")
            if update_outcomes is None:
                # No stage stream to judge against.
                status = None
            else:
                key = (row.get("run_id"), row.get("train_generation_id"), update_id)
                outcome = update_outcomes.get(key)
                # A missing stage identity cannot match anything: without the
                # guard, the lookup's ``None`` for an absent rank would equal a
                # record's missing stage_id and borrow the update's verdict —
                # merge_train_updates requires a valid stage and rank first.
                if (
                    outcome is None
                    or not row.get("stage_id")
                    or row.get("stage_id") != outcome["stage_ids"].get(row.get("dp_rank"))
                ):
                    # Unknown: no record for this identity, an unidentifiable
                    # attempt, or a boundary that is not the one its own DP
                    # rank committed.
                    status = "unknown"
                else:
                    status = outcome["status"]
            for sample in row.get("samples", []):
                export_id = sample.get("sample_export_id")
                if export_id is None:
                    continue
                # A later step may re-record a sample after an earlier one did
                # not commit; only a committed re-record replaces the stamp.
                previous = consumed.get(int(export_id))
                if previous is not None and previous.update_status == "committed" and status != "committed":
                    continue
                consumed[int(export_id)] = ConsumedSample(
                    weight_version=sample.get("consumed_weight_version"),
                    effective_ranges=_mask_ranges(sample.get("loss_mask")),
                    update_id=update_id,
                    update_status=status,
                    final_ranges=_mask_ranges(sample.get("final_loss_mask")),
                )
    return consumed


def _span_rows(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten lineage spans into one row per span, in response coordinates.

    Each resp node stores its spans relative to its own tokens, but the train
    loss mask indexes the whole response — resp tokens plus the interleaved
    observations ``build_sample`` keeps. Shift every span by the tokens that
    precede its node inside the response (nodes before the first resp node are
    prompt and outside it), so a span and the mask cover the same tokens.

    Only ``resp`` nodes generate tokens, so the turn counter increments on
    ``resp`` nodes; the row keeps the node's ``state_hash`` for traceback and
    its node-relative interval for reading against the lineage.
    """

    spans: list[dict[str, Any]] = []
    turn = 0
    response_offset = 0
    started = False
    for node in trajectory.get("lineage", []):
        if node.get("kind") != "resp":
            if started:
                response_offset += int(node.get("token_count", 0) or 0)
            continue
        started = True
        turn += 1
        for span in node.get("weight_version_spans", []):
            spans.append(
                {
                    "turn": turn,
                    "state_hash": node.get("state_hash"),
                    "token_start": response_offset + int(span.get("token_start", 0) or 0),
                    "token_end": response_offset + int(span.get("token_end", 0) or 0),
                    "node_token_start": span.get("token_start", 0),
                    "node_token_end": span.get("token_end", 0),
                    "version": span.get("version"),
                    "attempt_seq": span.get("attempt_seq"),
                }
            )
        response_offset += int(node.get("token_count", 0) or 0)
    return spans


def _completion_version(trajectory: dict[str, Any]) -> str | None:
    """Confirmed publication read where the completion marker reaches the
    ledger, if captured.

    Written by ``SessionShard._build_sample`` into the trajectory trace's
    ``events`` mapping, the same place the finalize timestamps live. Absent for
    the ordinary paths (no publication ledger at that event), failed or bounded
    reads, and older exports — in all of which the post-generation wait stays
    unknown.
    """

    trace = trajectory.get("agentic_trace")
    if not isinstance(trace, dict):
        return None
    events = trace.get("events")
    if not isinstance(events, dict):
        return None
    value = events.get("generation_complete_weight_version")
    return value if isinstance(value, str) else None


def _engine_default_version(trajectory: dict[str, Any]) -> str | None:
    """Engine default version the finalizer probed after the boundary.

    A separate late observation (one engine's default version, ordinary paths
    only), not the completion boundary: the probe happens after generation
    finished, so it also reflects releases that landed in between. Absent when
    observability was off or the probe failed or timed out, and on the managed
    path, whose boundary already comes from the publication ledger.
    """

    trace = trajectory.get("agentic_trace")
    if not isinstance(trace, dict):
        return None
    events = trace.get("events")
    if not isinstance(events, dict):
        return None
    value = events.get("engine_default_weight_version")
    return value if isinstance(value, str) else None


def _detail_row(
    trajectory: dict[str, Any], consumed: ConsumedSample, *, ordinals: VersionOrdinals | None = None
) -> dict[str, Any]:
    """Join one trajectory with its train record into an audit detail row.

    ``spans`` stays the full detail list (the ``--jsonl`` payload), while
    ``spans_count`` / ``unknown_spans`` come straight from
    :func:`compute_sample_stats` so downstream aggregation needs no re-parse.
    Token metrics use only the tokens ``consumed.effective_ranges`` keeps, and
    the final-objective block uses ``consumed.final_ranges`` when the train
    record could prove the loss-side mask.
    """

    spans = _span_rows(trajectory)
    stats = compute_sample_stats(
        spans,
        consumed.weight_version,
        consumed.effective_ranges,
        ordinals,
        completion_weight_version=_completion_version(trajectory),
        engine_default_weight_version=_engine_default_version(trajectory),
        final_ranges=consumed.final_ranges,
    )
    return {
        "sample_export_id": trajectory.get("sample_export_id"),
        "session_id": trajectory.get("session_id"),
        "run_id": trajectory.get("run_id"),
        "consumed_weight_version": consumed.weight_version,
        "update_id": consumed.update_id,
        "spans": spans,
        **stats,
    }


def _unconfirmed_row(trajectory: dict[str, Any], kind: str) -> dict[str, Any]:
    """Summary of an exported trajectory outside the training population.

    ``kind`` says why: ``no-train-record`` (filtered, evaluation-only, or the
    update never reached disk) or ``optimizer-not-committed`` (a train record
    exists, but its step's optimizer did not commit). Reported apart from the
    training population either way: their lag is not a training fact. Span
    counts still come from :func:`compute_sample_stats` so readers can see how
    much generation they carry.
    """

    spans = _span_rows(trajectory)
    stats = compute_sample_stats(spans, None)
    return {
        "sample_export_id": trajectory.get("sample_export_id"),
        "session_id": trajectory.get("session_id"),
        "run_id": trajectory.get("run_id"),
        "reason": kind,
        "spans_count": stats["spans_count"],
        "unknown_spans": stats["unknown_spans"],
    }


def _age(span_version: str | None, consumed: str | None, ordinals: VersionOrdinals) -> int | None:
    """Version age at consumption; ``None`` when either side is unknown."""

    version = ordinals.ordinal(span_version)
    current = ordinals.ordinal(consumed)
    return current - version if version is not None and current is not None else None


def main(argv: list[str] | None = None) -> int:
    """CLI entry: audit one run directory and print the staleness report."""

    parser = argparse.ArgumentParser(
        prog="version_audit", description="Audit weight version staleness for one agentic observation run."
    )
    parser.add_argument("run_dir", help="Run directory (<dump_dir>/<run_id>) holding trajectories/ and train/")
    parser.add_argument("--session", help="Only audit samples of this session_id")
    parser.add_argument("--group", help="Only audit samples of this group_id")
    parser.add_argument(
        "--missing-only", action="store_true", help="Only report samples with unknown spans or unknown tokens"
    )
    parser.add_argument(
        "--jsonl", action="store_true", help="Emit one JSON detail row per sample instead of the report"
    )
    parser.add_argument(
        "--lora-artifact-dir",
        help=(
            "Managed LoRA publication artifact directory; its published-ordinals.json maps "
            "version ids to consecutive successes so capacity-skipped attempts are not aged"
        ),
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        parser.error(f"run directory not found: {run_dir}")
    ordinals = VersionOrdinals.load(Path(args.lora_artifact_dir) if args.lora_artifact_dir else None)
    if ordinals.mapping_required:
        # The ids of a managed-LoRA run carry attempt-counter holes, so without
        # the mapping every age is unknown — never differenced as raw ids.
        logger.warning(
            "version_audit: %s/published-ordinals.json is missing, empty or unreadable; "
            "every version age will be reported as unknown",
            args.lora_artifact_dir,
        )
    try:
        trajectories = load_trajectories(run_dir)
        update_outcomes = load_committed_updates(run_dir)
        consumed = load_consumed_samples(run_dir, update_outcomes)
    except CorruptStreamError as error:
        # Refuse to print a report built on a stream that lost records: the
        # missing evidence would read as "this export was never trained on".
        print(f"version_audit: {error}", file=sys.stderr)
        return 1
    rows: list[dict[str, Any]] = []
    unconfirmed: list[dict[str, Any]] = []
    train_status: dict[str, str] = {}
    for export_id, trajectory in sorted(trajectories.items()):
        if args.session and trajectory.get("session_id") != args.session:
            continue
        if args.group and trajectory.get("group_id") != args.group:
            continue
        train_record = consumed.get(export_id)
        if train_record is None:
            unconfirmed.append(_unconfirmed_row(trajectory, "no-train-record"))
            continue
        # Both populations carry the verdict the join reached, so an
        # unconfirmed row keeps a known "failed" instead of collapsing into
        # "unknown" alongside the unidentifiable attempts.
        train_status[str(export_id)] = train_record.update_status or "unknown"
        # A train record only proves the sample was fed to a step. When the
        # stage stream is available it says whether that step's optimizer
        # committed; if it did not, the policy never learned from the sample.
        # With no stage stream the outcome cannot be judged, so the recorded
        # sample is kept and the summary says the filter was not applied.
        if update_outcomes is not None and train_record.update_status != "committed":
            unconfirmed.append(_unconfirmed_row(trajectory, "optimizer-not-committed"))
            continue
        rows.append(_detail_row(trajectory, train_record, ordinals=ordinals))
    if args.missing_only:
        # A sample with no mask evidence is missing token information too, so it
        # belongs in the "needs a closer look" set alongside unknown versions.
        rows = [
            row
            for row in rows
            if row["unknown_spans"] > 0 or (row["unknown_token_count"] or 0) > 0 or not row["mask_known"]
        ]
        unconfirmed = [row for row in unconfirmed if row["unknown_spans"] > 0]

    if args.jsonl:
        # ``confirmed`` answers "is this in the training population?"; the
        # optimizer verdict and whether the filter could run at all ride
        # alongside, so a run without a stage stream cannot look the same as
        # one where every step committed.
        filter_applied = update_outcomes is not None
        for row in unconfirmed:
            # The verdict the join reached travels with the row: a known
            # "failed" stays visible instead of collapsing into "unknown".
            status = train_status.get(str(row["sample_export_id"]), "unknown")
            print(
                json.dumps(
                    {
                        "confirmed": False,
                        "optimizer_status": status,
                        "optimizer_filter_applied": filter_applied,
                        **row,
                    },
                    ensure_ascii=False,
                )
            )
        for row in rows:
            status = train_status.get(str(row["sample_export_id"]), "unknown")
            print(
                json.dumps(
                    {
                        "confirmed": True,
                        "optimizer_status": status,
                        "optimizer_filter_applied": filter_applied,
                        **row,
                    },
                    ensure_ascii=False,
                )
            )
        return 0

    summary = compute_run_summary(rows)
    summary["unconfirmed_sample_count"] = len(unconfirmed)
    summary["optimizer_filter_applied"] = update_outcomes is not None
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for row in unconfirmed:
        print(
            f"sample={row['sample_export_id']} session={row['session_id']} unconfirmed=true "
            f"reason={row['reason']} spans={row['spans_count']}"
        )
    for row in rows:
        for span in row["spans"]:
            age = _age(span.get("version"), row["consumed_weight_version"], ordinals)
            print(
                f"sample={row['sample_export_id']} session={row['session_id']} turn={span['turn']} "
                f"attempt={span['attempt_seq']} tokens=[{span['token_start']},{span['token_end']}) "
                f"version={span['version']} age={age}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ConsumedSample",
    "CorruptStreamError",
    "VersionOrdinals",
    "compute_run_summary",
    "compute_sample_stats",
    "load_consumed_samples",
    "load_trajectories",
    "main",
]
