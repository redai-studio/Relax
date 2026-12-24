# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Choose the next recipient of one interchangeable rollout/GenRM replica."""

import time
from dataclasses import dataclass, field

from relax.utils.autoscaler.config import AutoscalerConfig
from relax.utils.autoscaler.metrics_collector import AggregatedMetrics
from relax.utils.autoscaler.scaling_decision import ScalingDecision


@dataclass
class Demand:
    allocated: int
    pressure: float
    latency_threshold: float
    decision: ScalingDecision
    timeout: float | None = None
    since: float = field(default_factory=time.time)
    capacity_changed_at: float = 0.0


def demand(
    allocated: int, metrics: AggregatedMetrics, decision: ScalingDecision, config: AutoscalerConfig
) -> Demand | None:
    if not metrics.num_engines or not (metrics.total_queue_reqs or metrics.total_running_reqs):
        return None
    policy = config.scale_out_policy
    pressure = 0.0
    if "queue_backlog" in decision.triggered_conditions:
        pressure = metrics.total_queue_reqs / (metrics.num_engines * max(1, policy.queue_depth_per_engine))
    return Demand(
        allocated, pressure, policy.queue_time_p95_threshold, decision, config.scale_out_request_timeout_secs
    )


def _step_hint(metrics: dict, bids: dict[str, Demand]) -> str | None:
    # PartialGenRM records both finish times relative to the same step start.
    if not metrics.get("perf/rollout_generated_samples") or not metrics.get("perf/genrm_completed_samples"):
        return None
    queued = {}
    for role, bid in bids.items():
        key = f"perf/{role}"
        if (
            metrics.get(f"{key}_replicas/min") != bid.allocated
            or metrics.get(f"{key}_replicas/max") != bid.allocated
            or metrics.get(f"{key}_queue_time/coverage", 0) < 0.9
            or f"{key}_queue_time/p95" not in metrics
        ):
            return None
        queued[role] = metrics[f"{key}_queue_time/p95"] >= bid.latency_threshold
    if not metrics.get("perf/rollout_finish_time") or not metrics.get("perf/genrm_finish_time"):
        return None
    duration = max(metrics["perf/rollout_finish_time"], metrics["perf/genrm_finish_time"])
    tail = metrics.get("perf/genrm_tail_time")
    if tail is not None and duration > 0:
        if tail >= 0.10 * duration and queued["genrm"]:
            return "genrm"
        if tail <= 0.05 * duration and queued["rollout"] and not queued["genrm"]:
            return "rollout"
    return None


def comparable_queues(bids: dict[str, Demand]) -> bool:
    if len(bids) != 2:
        return False
    a, b = (bid.pressure for bid in bids.values())
    return min(a, b) > 0 and abs(a - b) <= 0.2 * max(a, b)


def choose(bids: dict[str, Demand], last: str | None, steps: list[tuple[int, dict]]) -> tuple[str, str]:
    if len(bids) == 1:
        return next(iter(bids)), "only applicant"
    rollout, genrm = bids["rollout"], bids["genrm"]
    if rollout.pressure != genrm.pressure and not comparable_queues(bids):
        return ("rollout" if rollout.pressure > genrm.pressure else "genrm"), "live queue"
    if rollout.pressure and len(steps) == 2 and steps[0][0] + 1 == steps[1][0]:
        first = _step_hint(steps[0][1], bids)
        if first and first == _step_hint(steps[1][1], bids):
            return first, "two consecutive steps"
    if rollout.since != genrm.since:
        return ("rollout" if rollout.since < genrm.since else "genrm"), "longest wait"
    return ("rollout" if last == "genrm" else "genrm"), "round robin"
