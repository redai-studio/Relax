# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Cross-component telemetry bridge for async shadow scheduling.

Publishes actor-side drift summaries and starvation wait breakdowns to the
rollout controller without coupling training hot paths to shadow logging. Uses
a lightweight named Ray actor when a Ray cluster is active and falls back to an
in-process thread-safe store in CPU-only or single-process runs.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Any, Sequence

from .shadow_scheduler import (
    DriftBatchSummary,
    PartitionDelayBreakdown,
    TrajectoryDriftSample,
    summarize_drift_batch,
)


logger = logging.getLogger(__name__)

_LOCAL_LOCK = threading.Lock()
_LOCAL_STORE: dict[str, "ShadowTelemetrySnapshot"] = {}
_RAY_TELEMETRY_NAMESPACE = "relax_shadow_telemetry"
_RAY_ACTOR_CLASS: Any = None


class _ShadowTelemetryStoreImpl:
    """In-memory latest-snapshot store hosted inside a named Ray actor."""

    def __init__(self) -> None:
        self._latest: ShadowTelemetrySnapshot | None = None

    def publish(self, snapshot: ShadowTelemetrySnapshot) -> None:
        self._latest = snapshot

    def fetch_latest(self) -> ShadowTelemetrySnapshot | None:
        return self._latest

    def clear(self) -> None:
        self._latest = None


@dataclass(frozen=True)
class ShadowTelemetrySnapshot:
    """Latest actor-side telemetry observed for one async training step."""

    step: int
    partition_id: str
    drift: DriftBatchSummary | None = None
    wait_breakdown: PartitionDelayBreakdown | None = None


def shadow_telemetry_name(args: Any) -> str:
    """Build a deterministic run-scoped telemetry channel name."""
    raw = (
        getattr(args, "wandb_run_id", None)
        or getattr(args, "exp_name", None)
        or getattr(args, "run_name", None)
        or "default"
    )
    sanitized = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw)).strip("_") or "default"
    return f"relax_shadow_telemetry_{sanitized[:64]}"


def _to_float_list(value: Any) -> list[float] | None:
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "tolist"):
        raw = value.detach().cpu().tolist()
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
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def build_drift_summary_from_rollout_data(
    rollout_data: dict[str, Any],
    *,
    consumer_version: int | str | None = None,
    clip_nats: float = 2.0,
    max_samples: int = 64,
) -> DriftBatchSummary | None:
    """Build a ``DriftBatchSummary`` from actor ``rollout_data`` tensors/lists.

    Requires training-side ``log_probs``, rollout-side ``rollout_log_probs``,
    and ``loss_masks``. Same-version decomposition is populated only when
    explicit ``train_behavior_log_probs`` (or ``behavior_log_probs``) are
    supplied or when a trajectory's ``behavior_version`` equals
    ``consumer_version`` (exact zero-lag identity).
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
        t_lp = _to_float_list(train_lps[idx])
        r_lp = _to_float_list(rollout_lps[idx])
        mask = _to_float_list(loss_masks[idx])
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
            candidate = _to_float_list(behavior_lps[idx])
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


def _get_or_create_ray_telemetry_actor(name: str, *, create: bool = True) -> Any | None:
    global _RAY_ACTOR_CLASS
    try:
        import ray
    except ImportError:
        return None
    if not ray.is_initialized():
        return None
    try:
        return ray.get_actor(name, namespace=_RAY_TELEMETRY_NAMESPACE)
    except ValueError:
        if not create:
            return None
    except Exception:
        return None

    try:
        if _RAY_ACTOR_CLASS is None:
            _RAY_ACTOR_CLASS = ray.remote(num_cpus=0)(_ShadowTelemetryStoreImpl)
        return _RAY_ACTOR_CLASS.options(
            name=name,
            namespace=_RAY_TELEMETRY_NAMESPACE,
            lifetime="detached",
            get_if_exists=True,
        ).remote()
    except Exception as exc:
        logger.debug("Shadow telemetry Ray actor unavailable for %s: %s", name, exc)
        return None


class ShadowTelemetryBridge:
    """Best-effort bridge carrying actor telemetry to rollout shadow checks."""

    @staticmethod
    def publish(name: str, snapshot: ShadowTelemetrySnapshot, *, timeout_s: float = 1.0) -> None:
        with _LOCAL_LOCK:
            _LOCAL_STORE[name] = snapshot
        actor = _get_or_create_ray_telemetry_actor(name, create=True)
        if actor is not None:
            try:
                import ray

                ray.get(actor.publish.remote(snapshot), timeout=timeout_s)
            except Exception as exc:
                logger.debug("Shadow telemetry publish failed for %s: %s", name, exc)

    @staticmethod
    def fetch_latest(name: str, *, timeout_s: float = 1.0) -> ShadowTelemetrySnapshot | None:
        actor = _get_or_create_ray_telemetry_actor(name, create=False)
        if actor is not None:
            try:
                import ray

                remote_snapshot = ray.get(actor.fetch_latest.remote(), timeout=timeout_s)
                if remote_snapshot is not None:
                    return remote_snapshot
            except Exception as exc:
                logger.debug("Shadow telemetry fetch failed for %s: %s", name, exc)
        with _LOCAL_LOCK:
            return _LOCAL_STORE.get(name)

    @staticmethod
    def clear(name: str) -> None:
        with _LOCAL_LOCK:
            _LOCAL_STORE.pop(name, None)
        actor = _get_or_create_ray_telemetry_actor(name, create=False)
        if actor is not None:
            try:
                import ray

                ray.get(actor.clear.remote(), timeout=1.0)
                ray.kill(actor)
            except Exception as exc:
                logger.debug("Shadow telemetry clear failed for %s: %s", name, exc)
