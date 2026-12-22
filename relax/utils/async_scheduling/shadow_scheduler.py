# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Policy-aware shadow scheduling and partition-wait causal breakdown.

This module implements the CPU-verifiable shadow control loop for Relax's
asynchronous RL pipeline (V4 P1-E):
1. Separates rollout-vs-train engine mismatch (e_t = log T_b - log R_b) from
   true policy drift (s_t = log T_u - log T_b) using clipped robust drift scores
   and auxiliary normalized ESS.
2. Breaks down Actor partition wait into mutually exclusive causes so request
   tail latency, partition closing/backfill debt, and DCS weight-sync pauses are
   never double-counted.
3. Simulates admission-window adjustments (effective_max_staleness) strictly
   within user max_staleness bounds, with hysteresis streaks, cooldown windows,
   and hard static fallback during backfill debt, recovery, missing same-version
   evidence, or strict on-policy regimes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence


class PartitionWaitBottleneck(str, Enum):
    """Primary attributed cause for Actor waiting on a target partition."""

    NONE = "none"
    REQUEST_TAIL = "request_tail"
    PARTITION_CLOSING = "partition_closing"
    BACKFILL_DEBT = "backfill_debt"
    WEIGHT_SYNC = "weight_sync"
    ADMISSION_THROTTLE = "admission_throttle"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PartitionDelayBreakdown:
    """Causal latency decomposition of the last group delaying a target
    partition.

    All durations are in seconds and represent non-overlapping segments along
    the critical path of the partition waited on by the Actor.
    """

    partition_id: str
    actor_wait_s: float
    queue_s: float = 0.0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    reward_s: float = 0.0
    transfer_s: float = 0.0
    closing_s: float = 0.0
    backfill_s: float = 0.0
    weight_sync_s: float = 0.0
    admission_wait_s: float = 0.0
    unknown_s: float = 0.0

    def __post_init__(self) -> None:
        fields = (
            self.actor_wait_s,
            self.queue_s,
            self.prefill_s,
            self.decode_s,
            self.reward_s,
            self.transfer_s,
            self.closing_s,
            self.backfill_s,
            self.weight_sync_s,
            self.admission_wait_s,
            self.unknown_s,
        )
        if any(not math.isfinite(v) or v < 0.0 for v in fields):
            raise ValueError("PartitionDelayBreakdown durations must be finite and non-negative")

    @property
    def request_tail_s(self) -> float:
        return self.queue_s + self.prefill_s + self.decode_s + self.reward_s

    @property
    def partition_management_s(self) -> float:
        return self.transfer_s + self.closing_s

    @property
    def accounted_s(self) -> float:
        return (
            self.request_tail_s
            + self.partition_management_s
            + self.backfill_s
            + self.weight_sync_s
            + self.admission_wait_s
            + self.unknown_s
        )

    def dominant_bottleneck(self, *, min_wait_s: float = 1e-6) -> PartitionWaitBottleneck:
        """Identify the dominant cause of Actor wait without double-
        counting."""
        if self.actor_wait_s <= min_wait_s:
            return PartitionWaitBottleneck.NONE
        buckets = (
            (self.request_tail_s, PartitionWaitBottleneck.REQUEST_TAIL),
            (self.backfill_s, PartitionWaitBottleneck.BACKFILL_DEBT),
            (self.partition_management_s, PartitionWaitBottleneck.PARTITION_CLOSING),
            (self.weight_sync_s, PartitionWaitBottleneck.WEIGHT_SYNC),
            (self.admission_wait_s, PartitionWaitBottleneck.ADMISSION_THROTTLE),
            (self.unknown_s, PartitionWaitBottleneck.UNKNOWN),
        )
        max_val, label = max(buckets, key=lambda item: item[0])
        if max_val <= 0.0:
            return PartitionWaitBottleneck.UNKNOWN
        return label

    def actionable_by_admission_window(self) -> bool:
        """Return True only when partition wait is NOT dominated by request
        tail or weight-sync pauses (which belong to separate projects)."""
        dom = self.dominant_bottleneck()
        return dom in (
            PartitionWaitBottleneck.ADMISSION_THROTTLE,
            PartitionWaitBottleneck.PARTITION_CLOSING,
        )


@dataclass(frozen=True)
class TrajectoryDriftSample:
    """Per-trajectory logprob comparison on matched action tokens.

    - ``train_curr_logprobs``: log T_u(a_t | h_t) at consumer version u
    - ``rollout_logprobs``:    log R_b(a_t | h_t) at behavior version b
    - ``train_behavior_logprobs``: optional log T_b(a_t | h_t) recomputed on
      training backend with exact behavior version b. When None, same-version
      decomposition is unavailable and automatic scheduling must stay static.
    """

    trajectory_id: str
    behavior_version: int | None
    consumer_version: int | None
    train_curr_logprobs: Sequence[float]
    rollout_logprobs: Sequence[float]
    loss_mask: Sequence[int | float | bool]
    train_behavior_logprobs: Sequence[float] | None = None
    length_bucket: str = "default"
    domain: str = "default"


@dataclass(frozen=True)
class RobustDriftStats:
    """Single-trajectory clipped absolute logprob difference stats."""

    score: float | None
    valid_tokens: int
    clipped_tokens: int
    nonfinite_tokens: int
    mean_signed_clipped: float | None

    @property
    def clip_fraction(self) -> float:
        return self.clipped_tokens / self.valid_tokens if self.valid_tokens > 0 else 0.0


def compute_robust_drift_score(
    lhs_logprobs: Sequence[float],
    rhs_logprobs: Sequence[float],
    loss_mask: Sequence[int | float | bool],
    *,
    clip_nats: float = 2.0,
) -> RobustDriftStats:
    """Compute D(x) = mean_{t in A} min(|lhs_t - rhs_t|, c) over valid tokens."""
    if clip_nats <= 0.0 or not math.isfinite(clip_nats):
        raise ValueError("clip_nats must be finite and positive")
    if not (len(lhs_logprobs) == len(rhs_logprobs) == len(loss_mask)):
        raise ValueError("logprobs and loss_mask lengths must match")

    valid_tokens = 0
    clipped_tokens = 0
    nonfinite_tokens = 0
    abs_sum = 0.0
    signed_sum = 0.0

    for a, b, mask in zip(lhs_logprobs, rhs_logprobs, loss_mask, strict=True):
        if not mask:
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            nonfinite_tokens += 1
            continue
        diff = float(a) - float(b)
        abs_diff = abs(diff)
        valid_tokens += 1
        if abs_diff > clip_nats:
            clipped_tokens += 1
            abs_sum += clip_nats
            signed_sum += math.copysign(clip_nats, diff)
        else:
            abs_sum += abs_diff
            signed_sum += diff

    if valid_tokens == 0:
        return RobustDriftStats(
            score=None,
            valid_tokens=0,
            clipped_tokens=0,
            nonfinite_tokens=nonfinite_tokens,
            mean_signed_clipped=None,
        )

    return RobustDriftStats(
        score=abs_sum / valid_tokens,
        valid_tokens=valid_tokens,
        clipped_tokens=clipped_tokens,
        nonfinite_tokens=nonfinite_tokens,
        mean_signed_clipped=signed_sum / valid_tokens,
    )


def compute_normalized_ess(signed_log_ratios: Sequence[float], *, clip_nats: float = 2.0) -> float | None:
    """Auxiliary diagnostic nESS = (sum w_i)^2 / (N * sum w_i^2), w_i = exp(clip(s_i, -c, c))."""
    if clip_nats <= 0.0 or not math.isfinite(clip_nats):
        raise ValueError("clip_nats must be finite and positive")
    finite = [float(x) for x in signed_log_ratios if math.isfinite(x)]
    if not finite:
        return None
    weights = [math.exp(max(-clip_nats, min(clip_nats, x))) for x in finite]
    sum_w = math.fsum(weights)
    sum_w2 = math.fsum(w * w for w in weights)
    if sum_w2 <= 0.0:
        return None
    return (sum_w * sum_w) / (len(weights) * sum_w2)


def _quantile(sorted_values: Sequence[float], q: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


@dataclass(frozen=True)
class DriftBatchSummary:
    """Trajectory-equal-weight summary separating engine mismatch vs policy
    drift."""

    total_trajectories: int
    total_valid_trajectories: int
    same_version_trajectories: int
    total_drift_p50: float | None
    total_drift_p90: float | None
    engine_mismatch_p50: float | None
    engine_mismatch_p90: float | None
    policy_drift_p50: float | None
    policy_drift_p90: float | None
    policy_clip_fraction: float
    nonfinite_token_count: int
    normalized_ess: float | None
    version_lag_max: int | None
    zero_lag_baseline_delta: float | None = None

    @property
    def has_same_version_evidence(self) -> bool:
        return (
            self.same_version_trajectories > 0
            and self.engine_mismatch_p90 is not None
            and self.policy_drift_p90 is not None
        )

    @property
    def same_version_coverage(self) -> float:
        return self.same_version_trajectories / self.total_trajectories if self.total_trajectories > 0 else 0.0


def summarize_drift_batch(
    samples: Sequence[TrajectoryDriftSample],
    *,
    clip_nats: float = 2.0,
    zero_lag_total_baseline: float | None = None,
) -> DriftBatchSummary:
    """Aggregate equal-weight trajectory drift scores for one observation
    window."""
    total_scores: list[float] = []
    engine_scores: list[float] = []
    policy_scores: list[float] = []
    policy_signed_means: list[float] = []
    policy_valid_tokens = 0
    policy_clipped_tokens = 0
    nonfinite_tokens = 0
    lags: list[int] = []

    for item in samples:
        total_stat = compute_robust_drift_score(
            item.train_curr_logprobs, item.rollout_logprobs, item.loss_mask, clip_nats=clip_nats
        )
        nonfinite_tokens += total_stat.nonfinite_tokens
        if total_stat.score is not None:
            total_scores.append(total_stat.score)

        if item.behavior_version is not None and item.consumer_version is not None:
            lags.append(max(0, item.consumer_version - item.behavior_version))

        if item.train_behavior_logprobs is not None and item.behavior_version is not None:
            eng_stat = compute_robust_drift_score(
                item.train_behavior_logprobs, item.rollout_logprobs, item.loss_mask, clip_nats=clip_nats
            )
            pol_stat = compute_robust_drift_score(
                item.train_curr_logprobs, item.train_behavior_logprobs, item.loss_mask, clip_nats=clip_nats
            )
            nonfinite_tokens += eng_stat.nonfinite_tokens + pol_stat.nonfinite_tokens
            if eng_stat.score is not None and pol_stat.score is not None:
                engine_scores.append(eng_stat.score)
                policy_scores.append(pol_stat.score)
                if pol_stat.mean_signed_clipped is not None:
                    policy_signed_means.append(pol_stat.mean_signed_clipped)
                policy_valid_tokens += pol_stat.valid_tokens
                policy_clipped_tokens += pol_stat.clipped_tokens

    total_scores.sort()
    engine_scores.sort()
    policy_scores.sort()

    total_p50 = _quantile(total_scores, 0.5)
    total_p90 = _quantile(total_scores, 0.9)
    baseline_delta = None
    if not policy_scores and zero_lag_total_baseline is not None and total_p90 is not None:
        baseline_delta = total_p90 - zero_lag_total_baseline

    return DriftBatchSummary(
        total_trajectories=len(samples),
        total_valid_trajectories=len(total_scores),
        same_version_trajectories=len(policy_scores),
        total_drift_p50=total_p50,
        total_drift_p90=total_p90,
        engine_mismatch_p50=_quantile(engine_scores, 0.5),
        engine_mismatch_p90=_quantile(engine_scores, 0.9),
        policy_drift_p50=_quantile(policy_scores, 0.5),
        policy_drift_p90=_quantile(policy_scores, 0.9),
        policy_clip_fraction=(policy_clipped_tokens / policy_valid_tokens) if policy_valid_tokens > 0 else 0.0,
        nonfinite_token_count=nonfinite_tokens,
        normalized_ess=compute_normalized_ess(policy_signed_means, clip_nats=clip_nats),
        version_lag_max=max(lags) if lags else None,
        zero_lag_baseline_delta=baseline_delta,
    )


class ShadowAction(str, Enum):
    """Recommended admission-window adjustment emitted by shadow scheduling."""

    HOLD = "hold"
    TIGHTEN = "tighten"
    RELAX = "relax"
    STATIC_FALLBACK = "static_fallback"


@dataclass(frozen=True)
class ShadowSchedulerConfig:
    """Configuration for bounded hysteresis shadow scheduling."""

    user_max_staleness: int
    min_staleness: int = 1
    drift_high_threshold: float = 0.25
    drift_low_threshold: float = 0.08
    engine_mismatch_threshold: float = 0.15
    min_same_version_samples: int = 4
    min_actor_wait_s_for_relax: float = 0.5
    tighten_streak: int = 3
    relax_streak: int = 3
    cooldown_windows: int = 5
    strict_on_policy: bool = False

    def __post_init__(self) -> None:
        if self.user_max_staleness < 0:
            raise ValueError("user_max_staleness must be >= 0")
        if self.min_staleness < 1:
            raise ValueError("min_staleness must be >= 1")
        if self.drift_low_threshold < 0.0 or self.drift_high_threshold <= self.drift_low_threshold:
            raise ValueError("drift thresholds must satisfy 0 <= low < high")
        if self.engine_mismatch_threshold <= 0.0:
            raise ValueError("engine_mismatch_threshold must be > 0")
        if self.tighten_streak < 1 or self.relax_streak < 1 or self.cooldown_windows < 0:
            raise ValueError("streaks must be >= 1 and cooldown >= 0")

    @classmethod
    def from_args(cls, args: Any) -> "ShadowSchedulerConfig":
        """Build and validate shadow scheduler config from parsed Relax CLI
        args."""
        streak = int(getattr(args, "async_shadow_streak", 3))
        return cls(
            user_max_staleness=int(getattr(args, "max_staleness", 0)),
            drift_high_threshold=float(getattr(args, "async_shadow_drift_high", 0.25)),
            drift_low_threshold=float(getattr(args, "async_shadow_drift_low", 0.08)),
            engine_mismatch_threshold=float(getattr(args, "async_shadow_engine_mismatch_threshold", 0.15)),
            tighten_streak=streak,
            relax_streak=streak,
            cooldown_windows=int(getattr(args, "async_shadow_cooldown", 5)),
            strict_on_policy=False,
        )


@dataclass(frozen=True)
class ShadowWindowObservation:
    """One observation window fed into the shadow scheduler or offline
    replay."""

    window_id: int
    current_rollout_id: int
    active_partition_steps: Sequence[int]
    drift: DriftBatchSummary | None
    wait_breakdown: PartitionDelayBreakdown | None = None
    pending_backfill_deficit: int = 0
    is_recovering: bool = False
    version_tracking_healthy: bool = True
    is_final_backfill: bool = False


@dataclass(frozen=True)
class ShadowDecision:
    """Single-step output of shadow scheduling (never mutates live rollout)."""

    window_id: int
    action: ShadowAction
    previous_effective_staleness: int
    recommended_effective_staleness: int
    reason: str
    live_admitted: bool
    shadow_admitted: bool
    dominant_bottleneck: PartitionWaitBottleneck
    estimated_wait_saved_s: float = 0.0


def _satisfy_staleness_steps(active_partition_steps: Sequence[int], current_rollout_id: int, limit: int) -> bool:
    if not active_partition_steps:
        return True
    return current_rollout_id + 1 - min(active_partition_steps) <= limit


class ShadowSchedulingController:
    """Stateful hysteresis controller for shadow staleness-window simulation.

    Safety invariants (V4 Section 4):
    - Never exceeds ``user_max_staleness`` or drops below ``min_staleness``.
    - Adjusts by at most 1 step per trigger.
    - Requires ``tighten_streak`` / ``relax_streak`` consecutive windows and
      respects ``cooldown_windows`` after every adjustment.
    - Stays strictly static on engine mismatch spikes, missing same-version
      evidence, recovery, backfill debt, or strict on-policy regimes.
    """

    def __init__(self, config: ShadowSchedulerConfig) -> None:
        self.config = config
        self.effective_staleness = config.user_max_staleness
        self._tighten_streak = 0
        self._relax_streak = 0
        self._cooldown_remaining = 0

    def reset_streaks(self) -> None:
        self._tighten_streak = 0
        self._relax_streak = 0

    def observe(self, obs: ShadowWindowObservation) -> ShadowDecision:
        cfg = self.config
        prev = self.effective_staleness
        live_admitted = (
            True
            if obs.is_final_backfill
            else _satisfy_staleness_steps(obs.active_partition_steps, obs.current_rollout_id, cfg.user_max_staleness)
        )
        bottleneck = (
            obs.wait_breakdown.dominant_bottleneck()
            if obs.wait_breakdown is not None
            else PartitionWaitBottleneck.UNKNOWN
        )

        # Hard static guards: never tighten/relax under unsafe or ambiguous state.
        guard_reason = self._check_static_guards(obs)
        if guard_reason is not None:
            self.reset_streaks()
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1
            # When backfill debt or recovery is active, admission itself must
            # fall back to the user's original staleness limit so old partitions
            # can close and emit is_last without deadlock.
            use_user_fallback = obs.pending_backfill_deficit > 0 or obs.is_final_backfill or obs.is_recovering
            shadow_limit = cfg.user_max_staleness if use_user_fallback else self.effective_staleness
            shadow_admitted = (
                True
                if obs.is_final_backfill
                else _satisfy_staleness_steps(obs.active_partition_steps, obs.current_rollout_id, shadow_limit)
            )
            return ShadowDecision(
                window_id=obs.window_id,
                action=ShadowAction.STATIC_FALLBACK,
                previous_effective_staleness=prev,
                recommended_effective_staleness=shadow_limit,
                reason=guard_reason,
                live_admitted=live_admitted,
                shadow_admitted=shadow_admitted,
                dominant_bottleneck=bottleneck,
            )

        drift = obs.drift
        if drift is None or drift.policy_drift_p90 is None:
            raise RuntimeError("ShadowSchedulingController static guard failed to reject missing drift summary")

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self.reset_streaks()
            shadow_admitted = _satisfy_staleness_steps(
                obs.active_partition_steps, obs.current_rollout_id, self.effective_staleness
            )
            return ShadowDecision(
                window_id=obs.window_id,
                action=ShadowAction.HOLD,
                previous_effective_staleness=prev,
                recommended_effective_staleness=self.effective_staleness,
                reason=f"cooldown ({self._cooldown_remaining} remaining)",
                live_admitted=live_admitted,
                shadow_admitted=shadow_admitted,
                dominant_bottleneck=bottleneck,
            )

        policy_p90 = drift.policy_drift_p90
        actor_waiting = (
            obs.wait_breakdown is not None
            and obs.wait_breakdown.actor_wait_s >= cfg.min_actor_wait_s_for_relax
            and obs.wait_breakdown.actionable_by_admission_window()
        )

        if policy_p90 > cfg.drift_high_threshold:
            self._tighten_streak += 1
            self._relax_streak = 0
        elif policy_p90 < cfg.drift_low_threshold and actor_waiting:
            self._relax_streak += 1
            self._tighten_streak = 0
        else:
            self.reset_streaks()

        action = ShadowAction.HOLD
        reason = f"within_band (policy_p90={policy_p90:.4f})"
        wait_saved_s = 0.0

        if self._tighten_streak >= cfg.tighten_streak and self.effective_staleness > cfg.min_staleness:
            self.effective_staleness -= 1
            self._cooldown_remaining = cfg.cooldown_windows
            self.reset_streaks()
            action = ShadowAction.TIGHTEN
            reason = (
                f"policy_drift_p90={policy_p90:.4f} > {cfg.drift_high_threshold:.4f} for {cfg.tighten_streak} windows"
            )
        elif self._relax_streak >= cfg.relax_streak and self.effective_staleness < cfg.user_max_staleness:
            self.effective_staleness += 1
            self._cooldown_remaining = cfg.cooldown_windows
            self.reset_streaks()
            action = ShadowAction.RELAX
            reason = (
                f"policy_drift_p90={policy_p90:.4f} < {cfg.drift_low_threshold:.4f} "
                f"with actor wait for {cfg.relax_streak} windows"
            )
            if obs.wait_breakdown is not None:
                wait_saved_s = obs.wait_breakdown.admission_wait_s

        shadow_admitted = _satisfy_staleness_steps(
            obs.active_partition_steps, obs.current_rollout_id, self.effective_staleness
        )
        return ShadowDecision(
            window_id=obs.window_id,
            action=action,
            previous_effective_staleness=prev,
            recommended_effective_staleness=self.effective_staleness,
            reason=reason,
            live_admitted=live_admitted,
            shadow_admitted=shadow_admitted,
            dominant_bottleneck=bottleneck,
            estimated_wait_saved_s=wait_saved_s,
        )

    def _check_static_guards(self, obs: ShadowWindowObservation) -> str | None:
        cfg = self.config
        if cfg.strict_on_policy or cfg.user_max_staleness == 0:
            return "strict_on_policy_or_zero_max_staleness"
        if obs.is_recovering:
            return "recovery_in_progress"
        if not obs.version_tracking_healthy:
            return "version_tracking_unhealthy"
        if obs.pending_backfill_deficit > 0 or obs.is_final_backfill:
            return "backfill_debt_present_preserve_original_admission"
        if obs.drift is None or not obs.drift.has_same_version_evidence:
            return "missing_same_version_drift_evidence"
        if obs.drift.same_version_trajectories < cfg.min_same_version_samples:
            return (
                f"insufficient_same_version_samples "
                f"({obs.drift.same_version_trajectories} < {cfg.min_same_version_samples})"
            )
        if obs.drift.nonfinite_token_count > 0:
            return f"nonfinite_logprobs_detected ({obs.drift.nonfinite_token_count})"
        if obs.drift.engine_mismatch_p90 is None:
            return "missing_same_version_drift_evidence"
        if obs.drift.engine_mismatch_p90 > cfg.engine_mismatch_threshold:
            return f"engine_mismatch_spike ({obs.drift.engine_mismatch_p90:.4f} > {cfg.engine_mismatch_threshold:.4f})"
        return None


@dataclass(frozen=True)
class ReplayResult:
    """Verification summary of an offline shadow replay over historical
    windows."""

    decisions: tuple[ShadowDecision, ...]
    tighten_count: int
    relax_count: int
    static_fallback_count: int
    bounds_violations: int
    backfill_block_violations: int
    engine_mismatch_false_triggers: int
    deadlock_detected: bool
    total_estimated_wait_saved_s: float
    bottleneck_counts: dict[str, int] = field(default_factory=dict)

    @property
    def passed_safety_invariants(self) -> bool:
        return (
            self.bounds_violations == 0
            and self.backfill_block_violations == 0
            and self.engine_mismatch_false_triggers == 0
            and not self.deadlock_detected
        )


def replay_async_trace(
    windows: Iterable[ShadowWindowObservation],
    config: ShadowSchedulerConfig,
    *,
    deadlock_stall_windows: int = 5,
) -> ReplayResult:
    """Replay historical async windows through ShadowSchedulingController and
    check all V4 safety invariants (no deadlock, no bound violation, no
    backfill blocking, no false trigger on engine mismatch)."""
    if deadlock_stall_windows < 1:
        raise ValueError("deadlock_stall_windows must be >= 1")
    controller = ShadowSchedulingController(config)
    decisions: list[ShadowDecision] = []
    tighten_count = 0
    relax_count = 0
    static_fallback_count = 0
    bounds_violations = 0
    backfill_block_violations = 0
    engine_mismatch_false_triggers = 0
    stalled_blocked_streak = 0
    max_stalled_blocked = 0
    prev_blocked_min_step: int | None = None
    total_wait_saved = 0.0
    bottleneck_counts: dict[str, int] = {}

    for obs in windows:
        decision = controller.observe(obs)
        decisions.append(decision)
        total_wait_saved += decision.estimated_wait_saved_s
        key = decision.dominant_bottleneck.value
        bottleneck_counts[key] = bottleneck_counts.get(key, 0) + 1

        if decision.action == ShadowAction.TIGHTEN:
            tighten_count += 1
        elif decision.action == ShadowAction.RELAX:
            relax_count += 1
        elif decision.action == ShadowAction.STATIC_FALLBACK:
            static_fallback_count += 1

        min_bound = 0 if config.user_max_staleness == 0 else min(config.min_staleness, config.user_max_staleness)
        if not (min_bound <= decision.recommended_effective_staleness <= config.user_max_staleness):
            bounds_violations += 1
        if decision.action == ShadowAction.STATIC_FALLBACK:
            if decision.recommended_effective_staleness not in (
                decision.previous_effective_staleness,
                config.user_max_staleness,
            ):
                bounds_violations += 1
        elif abs(decision.recommended_effective_staleness - decision.previous_effective_staleness) > 1:
            bounds_violations += 1

        if (
            (obs.pending_backfill_deficit > 0 or obs.is_final_backfill)
            and decision.live_admitted
            and not decision.shadow_admitted
        ):
            backfill_block_violations += 1

        if (
            obs.drift is not None
            and obs.drift.engine_mismatch_p90 is not None
            and obs.drift.engine_mismatch_p90 > config.engine_mismatch_threshold
            and decision.action in (ShadowAction.TIGHTEN, ShadowAction.RELAX)
        ):
            engine_mismatch_false_triggers += 1

        # Detect deadlock: shadow blocks an otherwise live-admitted window
        # repeatedly while the oldest active partition fails to advance, or
        # emits a non-positive staleness limit under a positive user limit.
        if (
            not decision.shadow_admitted
            and decision.recommended_effective_staleness <= 0
            and config.user_max_staleness > 0
        ):
            stalled_blocked_streak = max(stalled_blocked_streak + 1, deadlock_stall_windows)
            prev_blocked_min_step = min(obs.active_partition_steps) if obs.active_partition_steps else None
        elif decision.live_admitted and not decision.shadow_admitted:
            cur_min_step = min(obs.active_partition_steps) if obs.active_partition_steps else None
            if cur_min_step is None or (prev_blocked_min_step is not None and cur_min_step <= prev_blocked_min_step):
                stalled_blocked_streak += 1
            else:
                stalled_blocked_streak = 1
            prev_blocked_min_step = cur_min_step
        else:
            stalled_blocked_streak = 0
            prev_blocked_min_step = None
        max_stalled_blocked = max(max_stalled_blocked, stalled_blocked_streak)

    return ReplayResult(
        decisions=tuple(decisions),
        tighten_count=tighten_count,
        relax_count=relax_count,
        static_fallback_count=static_fallback_count,
        bounds_violations=bounds_violations,
        backfill_block_violations=backfill_block_violations,
        engine_mismatch_false_triggers=engine_mismatch_false_triggers,
        deadlock_detected=max_stalled_blocked >= deadlock_stall_windows,
        total_estimated_wait_saved_s=total_wait_saved,
        bottleneck_counts=bottleneck_counts,
    )
