# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Plan optional local results from measured checkpoint windows, independently
per rank."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


Key = tuple[int, str, int]


@dataclass
class Cost:
    group: int
    size: int
    compute_ms: float
    forward_ms: float
    backward_ms: float
    benefit: float = 1.0

    def observe(self, size: int, compute_ms: float, forward_ms: float, backward_ms: float) -> None:
        # Plan for the largest observed result and the tighter windows in this bucket.
        self.size = max(self.size, size)
        self.compute_ms = min(self.compute_ms, compute_ms)
        self.forward_ms = min(self.forward_ms, forward_ms)
        self.backward_ms = min(self.backward_ms, backward_ms)


def choose(
    costs: dict[Key, Cost],
    host_bytes: int,
    device_bytes: int,
    download_bytes_ms: float,
    upload_bytes_ms: float,
) -> dict[Key, int]:
    """Greedy saved compute per transfer byte under both directional deadlines.

    Each group gets the next group's forward and backward windows. Charge
    competing operations to the same windows, including adjacent lookahead. The
    online allocator independently checks actual outstanding transfers.
    """
    if min(download_bytes_ms, upload_bytes_ms, host_bytes, device_bytes) <= 0:
        return {}
    result = {}
    used: dict[int, int] = defaultdict(int)
    capacity: dict[int, int] = {}
    for c in costs.values():
        window = min(c.forward_ms * download_bytes_ms, c.backward_ms * upload_bytes_ms)
        capacity[c.group] = min(capacity.get(c.group, device_bytes), int(0.75 * window))
    for key, cost in sorted(
        costs.items(), key=lambda kv: kv[1].compute_ms * kv[1].benefit / max(1, kv[1].size), reverse=True
    ):
        n = cost.size
        if n <= 0 or cost.compute_ms * cost.benefit <= 0 or n > host_bytes:
            continue
        group = cost.group
        if used[group] + n > capacity[group]:
            continue
        if n + used[group] + max(used[group - 1], used[group + 1]) > device_bytes:
            continue
        result[key] = n
        used[group] += n
        host_bytes -= n
    return result
