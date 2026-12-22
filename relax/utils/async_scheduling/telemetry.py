# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Online CPU-only telemetry extraction for async shadow scheduling.

Extracts matched rollout-vs-train drift summaries and measured Actor wait
breakdowns without performing GPU-to-CPU synchronization on the training hot
path or spawning detached Ray actors. Lifecycle ownership stays strictly on
``Actor`` and ``Rollout`` services wired by ``Controller``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from relax.utils.logging_utils import get_logger

from .shadow_scheduler import (
    DriftBatchSummary,
    PartitionDelayBreakdown,
    TrajectoryDriftSample,
    summarize_drift_batch,
)


logger = get_logger(__name__)


@dataclass(frozen=True)
class ShadowTelemetrySnapshot:
    """Latest actor-side shadow telemetry captured for one training step."""

    step: int
    partition_id: str
    drift: DriftBatchSummary | None = None
    wait_breakdown: PartitionDelayBreakdown | None = None


def _to_cpu_float_list(value: Any) -> list[float] | None:
    """Convert an already-CPU tensor or Python sequence to floats without
    triggering a CUDA-to-host synchronization."""
    if value is None:
        return None
    if getattr(value, "is_cuda", False):
        return None
    device = getattr(value, "device", None)
    if device is not None and getattr(device, "type", "cpu") != "cpu":
        return None
    if hasattr(value, "detach") and hasattr(value, "tolist"):
        raw = value.detach().tolist()
    elif isinstance(value, (list, tuple)):
        raw = value
    else:
        return None
    if not isinstance(raw, list):
        return None
    try:
        return [float(x) for x in raw]
    except (TypeError, ValueError):
        return None


def _to_int_version(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if hasattr(value, "item") and not getattr(value, "is_cuda", False):
        try:
            value = value.item()
        except (TypeError, ValueError, RuntimeError):
            return None
    if isinstance(value, int):
        return value if value >= 0 else None
    try:
        parsed = int(str(value).strip())
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def extract_sample_behavior_version(sample: Any) -> int:
    """Extract the latest integer behavior weight version from a rollout
    ``Sample``, returning ``-1`` when unavailable."""
    versions = getattr(sample, "weight_versions", None)
    if not versions:
        return -1
    for entry in reversed(versions):
        parsed = _to_int_version(entry)
        if parsed is not None:
            return parsed
    return -1


def build_drift_summary_from_rollout_data(
    rollout_data: dict[str, Any],
    *,
    consumer_version: int | str | None = None,
    clip_nats: float = 2.0,
    max_samples: int = 64,
) -> DriftBatchSummary | None:
    """Build a ``DriftBatchSummary`` from already-CPU actor ``rollout_data``.

    Strictly skips any CUDA/NPU tensor so this helper never triggers a
    device-to-host synchronization on the training hot path. Same-version
    engine-mismatch decomposition is populated only when explicit
    ``train_behavior_log_probs`` (or ``behavior_log_probs``) are present or
    when a trajectory's ``behavior_version`` equals ``consumer_version``
    (exact zero-lag identity).
    """
    if not isinstance(rollout_data, dict):
        return None
    train_lps = rollout_data.get("log_probs")
    rollout_lps = rollout_data.get("rollout_log_probs")
    loss_masks = rollout_data.get("loss_masks")
    if not (
        isinstance(train_lps, Sequence) and isinstance(rollout_lps, Sequence) and isinstance(loss_masks, Sequence)
    ):
        return None

    behavior_lps = rollout_data.get("train_behavior_log_probs")
    if behavior_lps is None:
        behavior_lps = rollout_data.get("behavior_log_probs")
    behavior_versions = rollout_data.get("behavior_versions")
    if behavior_versions is None:
        behavior_versions = rollout_data.get("weight_versions")

    consumer_ver = _to_int_version(consumer_version)
    count = min(len(train_lps), len(rollout_lps), len(loss_masks), max(1, int(max_samples)))
    samples: list[TrajectoryDriftSample] = []

    for idx in range(count):
        t_lp = _to_cpu_float_list(train_lps[idx])
        r_lp = _to_cpu_float_list(rollout_lps[idx])
        mask = _to_cpu_float_list(loss_masks[idx])
        if t_lp is None or r_lp is None or mask is None:
            continue
        if not (len(t_lp) == len(r_lp) == len(mask)) or len(t_lp) == 0:
            continue

        beh_ver = (
            _to_int_version(behavior_versions[idx])
            if isinstance(behavior_versions, Sequence) and idx < len(behavior_versions)
            else None
        )
        beh_lp: list[float] | None = None
        if isinstance(behavior_lps, Sequence) and idx < len(behavior_lps):
            candidate = _to_cpu_float_list(behavior_lps[idx])
            if candidate is not None and len(candidate) == len(t_lp):
                beh_lp = candidate
        elif beh_ver is not None and consumer_ver is not None and beh_ver == consumer_ver:
            beh_lp = t_lp

        samples.append(
            TrajectoryDriftSample(
                trajectory_id=f"sample_{idx}",
                behavior_version=beh_ver,
                consumer_version=consumer_ver,
                train_curr_logprobs=t_lp,
                rollout_logprobs=r_lp,
                loss_mask=[1 if m > 0.0 else 0 for m in mask],
                train_behavior_logprobs=beh_lp,
            )
        )

    if not samples:
        return None
    return summarize_drift_batch(samples, clip_nats=clip_nats)


def build_shadow_telemetry_snapshot(
    step: int,
    rollout_data: dict[str, Any],
    *,
    consumer_version: int | str | None = None,
    measured_actor_wait_s: float | None = None,
    measured_weight_sync_s: float | None = None,
    clip_nats: float = 2.0,
) -> ShadowTelemetrySnapshot:
    """Build an immutable ``ShadowTelemetrySnapshot`` for one training step.

    ``wait_breakdown`` is populated ONLY when at least one real Actor-side wait
    or weight-sync measurement is provided; unmeasured paths leave
    ``wait_breakdown=None`` rather than fabricating ``actor_wait_s=0.0``.
    """
    partition_id = f"train_{int(step)}"
    drift = build_drift_summary_from_rollout_data(
        rollout_data,
        consumer_version=consumer_version,
        clip_nats=clip_nats,
    )
    wait_breakdown: PartitionDelayBreakdown | None = None
    if measured_actor_wait_s is not None or measured_weight_sync_s is not None:
        raw_wait = (
            max(0.0, float(measured_actor_wait_s))
            if measured_actor_wait_s is not None and math.isfinite(float(measured_actor_wait_s))
            else 0.0
        )
        raw_sync = (
            max(0.0, float(measured_weight_sync_s))
            if measured_weight_sync_s is not None and math.isfinite(float(measured_weight_sync_s))
            else 0.0
        )
        wait_breakdown = PartitionDelayBreakdown(
            partition_id=partition_id,
            actor_wait_s=raw_wait + raw_sync,
            weight_sync_s=raw_sync,
            unknown_s=raw_wait,
        )
    return ShadowTelemetrySnapshot(
        step=int(step),
        partition_id=partition_id,
        drift=drift,
        wait_breakdown=wait_breakdown,
    )


def attach_weight_sync_delay(
    snapshot: ShadowTelemetrySnapshot | None,
    *,
    step: int,
    weight_sync_s: float | None,
) -> ShadowTelemetrySnapshot | None:
    """Attach a measured Actor-side weight-sync duration to a step snapshot."""
    if weight_sync_s is None or not math.isfinite(float(weight_sync_s)):
        return snapshot
    sync_s = max(0.0, float(weight_sync_s))
    if snapshot is None:
        return ShadowTelemetrySnapshot(
            step=int(step),
            partition_id=f"train_{int(step)}",
            drift=None,
            wait_breakdown=PartitionDelayBreakdown(
                partition_id=f"train_{int(step)}",
                actor_wait_s=sync_s,
                weight_sync_s=sync_s,
            ),
        )
    prev = snapshot.wait_breakdown
    if prev is None:
        breakdown = PartitionDelayBreakdown(
            partition_id=snapshot.partition_id,
            actor_wait_s=sync_s,
            weight_sync_s=sync_s,
        )
    else:
        breakdown = PartitionDelayBreakdown(
            partition_id=prev.partition_id,
            actor_wait_s=prev.actor_wait_s + sync_s,
            queue_s=prev.queue_s,
            prefill_s=prev.prefill_s,
            decode_s=prev.decode_s,
            reward_s=prev.reward_s,
            transfer_s=prev.transfer_s,
            closing_s=prev.closing_s,
            backfill_s=prev.backfill_s,
            weight_sync_s=prev.weight_sync_s + sync_s,
            admission_wait_s=prev.admission_wait_s,
            unknown_s=prev.unknown_s,
        )
    return ShadowTelemetrySnapshot(
        step=snapshot.step,
        partition_id=snapshot.partition_id,
        drift=snapshot.drift,
        wait_breakdown=breakdown,
    )


def validate_async_shadow_scheduling_args(args: Any) -> None:
    """Validate online async shadow scheduling CLI arguments at startup."""
    from .shadow_scheduler import ShadowSchedulerConfig

    if not (getattr(args, "fully_async", False) or getattr(args, "hybrid", False)):
        raise ValueError("--enable-async-shadow-scheduling requires --fully-async or --hybrid")
    ShadowSchedulerConfig.from_args(args)


def _parse_training_partition_steps(partition_list: Sequence[str] | None) -> list[int]:
    steps: list[int] = []
    for name in partition_list or ():
        if isinstance(name, str) and name.startswith("train_"):
            suffix = name[len("train_") :]
            if suffix.isdigit():
                steps.append(int(suffix))
    return steps


async def observe_shadow_window_async(
    controller: Any,
    *,
    telemetry_source: Any,
    local_step: int,
    partition_list: Sequence[str] | None,
    partition_complete: Any = None,
    is_recovering: bool = False,
    is_final_backfill: bool = False,
    timeout_s: float = 1.0,
) -> Any:
    """Fetch the latest Actor shadow snapshot without blocking the event loop
    and evaluate one read-only shadow scheduling decision."""
    import asyncio

    from .shadow_scheduler import ShadowWindowObservation

    snapshot = None
    if telemetry_source is not None:
        try:
            remote_call = telemetry_source.get_latest_shadow_telemetry.remote()
            snapshot = await asyncio.wait_for(remote_call, timeout=timeout_s)
        except Exception as exc:
            logger.debug("Shadow telemetry fetch skipped at step %s: %s", local_step, exc)

    obs = ShadowWindowObservation(
        window_id=local_step,
        current_rollout_id=local_step,
        active_partition_steps=_parse_training_partition_steps(partition_list),
        drift=snapshot.drift if snapshot is not None else None,
        wait_breakdown=snapshot.wait_breakdown if snapshot is not None else None,
        pending_backfill_deficit=1 if partition_complete is False else 0,
        is_recovering=is_recovering,
        is_final_backfill=is_final_backfill,
    )
    return controller.observe(obs)
