# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded first-IR observations, independent of trajectory persistence."""

from __future__ import annotations

import math
import time
import uuid
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


class FirstRequestMetrics:
    """Keep bounded observations with loss-safe cumulative read cursors."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, capacity: int = 4096) -> None:
        self._clock = clock
        self._epoch = uuid.uuid4().hex
        self._pending: dict[str, tuple[str, float]] = {}
        self._latencies: dict[str, deque[tuple[int, float]]] = defaultdict(lambda: deque(maxlen=capacity))
        self._ready: dict[str, int] = defaultdict(int)
        self._timeouts: dict[str, int] = defaultdict(int)
        self._legacy_cursors: dict[str, dict[str, Any]] = {}
        self._retired: set[str] = set()
        self._retired_order: deque[str] = deque(maxlen=max(1, capacity))

    def start(self, session_id: str, mode: str) -> None:
        if mode not in self._retired:
            self._pending.setdefault(session_id, (mode, self._clock()))

    def arrive(self, session_id: str) -> None:
        pending = self._pending.pop(session_id, None)
        if pending is not None:
            mode, started = pending
            self._ready[mode] += 1
            self._latencies[mode].append((self._ready[mode], max(0.0, self._clock() - started)))

    def timeout(self, session_id: str) -> None:
        pending = self._pending.pop(session_id, None)
        if pending is not None:
            self._timeouts[pending[0]] += 1

    def discard(self, session_id: str) -> None:
        self._pending.pop(session_id, None)

    def read(self, mode: str, after: dict[str, Any] | None = None) -> dict[str, Any]:
        """Read without mutation; the consumer advances only after delivery."""
        after = after if after is not None and after.get("epoch") == self._epoch else {}
        ready = self._ready.get(mode, 0)
        timeouts = self._timeouts.get(mode, 0)
        ready_after = min(ready, max(0, int(after.get("ready_count", 0))))
        timeout_after = min(timeouts, max(0, int(after.get("timeout_count", 0))))
        now = self._clock()
        ages = [max(0.0, now - started) for scope, started in self._pending.values() if scope == mode]
        latencies = [latency for sequence, latency in self._latencies.get(mode, ()) if sequence > ready_after]
        return {
            "latencies_s": latencies,
            "ready_count": ready - ready_after,
            "timeout_count": timeouts - timeout_after,
            "sample_dropped_count": ready - ready_after - len(latencies),
            "waiting_count": len(ages),
            "waiting_max_s": max(ages, default=0.0),
            "cursor": {"epoch": self._epoch, "ready_count": ready, "timeout_count": timeouts},
        }

    def snapshot(self, mode: str, *, reset: bool = False) -> dict[str, Any]:
        """Preserve the local snapshot contract for non-RPC callers."""
        result = self.read(mode, self._legacy_cursors.get(mode))
        cursor = result.pop("cursor")
        if reset:
            self._legacy_cursors[mode] = cursor
        return result

    def retire(self, mode: str) -> None:
        for session_id, (scope, _) in tuple(self._pending.items()):
            if scope == mode:
                self._pending.pop(session_id, None)
        for windows in (self._latencies, self._ready, self._timeouts, self._legacy_cursors):
            windows.pop(mode, None)
        if mode not in self._retired:
            if len(self._retired_order) == self._retired_order.maxlen:
                self._retired.discard(self._retired_order.popleft())
            self._retired_order.append(mode)
            self._retired.add(mode)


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
