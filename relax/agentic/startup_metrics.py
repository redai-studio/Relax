# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded first-IR observations, independent of trajectory persistence."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from typing import Any


class FirstRequestMetrics:
    """Keep live startup ages and a bounded arrival window per rollout mode.

    A timeout is a censored observation, not a successful 1800-second arrival.
    Resetting the completed window never resets the age of a pending Session.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, capacity: int = 4096) -> None:
        self._clock = clock
        self._pending: dict[str, tuple[str, float]] = {}
        self._latencies: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=capacity))
        self._ready: dict[str, int] = defaultdict(int)
        self._timeouts: dict[str, int] = defaultdict(int)

    def start(self, session_id: str, mode: str) -> None:
        self._pending.setdefault(session_id, (mode, self._clock()))

    def arrive(self, session_id: str) -> None:
        pending = self._pending.pop(session_id, None)
        if pending is not None:
            mode, started = pending
            self._latencies[mode].append(max(0.0, self._clock() - started))
            self._ready[mode] += 1

    def timeout(self, session_id: str) -> None:
        pending = self._pending.pop(session_id, None)
        if pending is not None:
            self._timeouts[pending[0]] += 1

    def discard(self, session_id: str) -> None:
        self._pending.pop(session_id, None)

    def snapshot(self, mode: str, *, reset: bool = False) -> dict[str, Any]:
        now = self._clock()
        ages = [max(0.0, now - started) for pending_mode, started in self._pending.values() if pending_mode == mode]
        latencies = list(self._latencies[mode])
        result = {
            "latencies_s": latencies,
            "ready_count": self._ready[mode],
            "timeout_count": self._timeouts[mode],
            "sample_dropped_count": self._ready[mode] - len(latencies),
            "waiting_count": len(ages),
            "waiting_max_s": max(ages, default=0.0),
        }
        if reset:
            self._latencies[mode].clear()
            self._ready[mode] = 0
            self._timeouts[mode] = 0
        return result


def aggregate_first_request_metrics(snapshots: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Merge observations across all Shards before computing quantiles."""
    snapshots = list(snapshots)
    prefix = "agentic/startup"
    result = {
        f"{prefix}/first_ir_{key}": float(sum(snapshot[key] for snapshot in snapshots))
        for key in ("ready_count", "timeout_count", "sample_dropped_count", "waiting_count")
    }
    result[f"{prefix}/first_ir_waiting_max_s"] = max(
        (float(snapshot["waiting_max_s"]) for snapshot in snapshots), default=0.0
    )
    latencies = sorted(value for snapshot in snapshots for value in snapshot["latencies_s"])
    if latencies:
        result[f"{prefix}/first_ir_latency_s_mean"] = math.fsum(latencies) / len(latencies)
        result[f"{prefix}/first_ir_latency_s_max"] = latencies[-1]
        for name, quantile in (("p50", 0.5), ("p95", 0.95)):
            position = (len(latencies) - 1) * quantile
            low, high = math.floor(position), math.ceil(position)
            value = latencies[low] + (latencies[high] - latencies[low]) * (position - low)
            result[f"{prefix}/first_ir_latency_s_{name}"] = value
    return result
