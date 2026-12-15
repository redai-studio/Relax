# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Client-side GenRM request metrics scoped to one training rollout."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from time import monotonic


class GenRMMetrics:
    """Aggregate elapsed seconds for completed client-side invocations.

    Successes, failures and cancellations count once when a request was
    attempted. Latency includes retries and backoff visible to this client.
    Concurrent latency sums represent work, not elapsed rollout wall time.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._reset()

    def _reset(self) -> None:
        self._calls = 0
        self._attempts = 0
        self._elapsed = 0.0
        self._longest = 0.0

    def _record(self, elapsed: float, attempts: int) -> None:
        with self._lock:
            self._calls += 1
            self._attempts += attempts
            self._elapsed += elapsed
            self._longest = max(self._longest, elapsed)

    def metrics(self, *, reset: bool = False) -> dict[str, float | int]:
        """Read completed calls and optionally reset the window atomically."""
        with self._lock:
            if not self._calls:
                return {}
            result = {
                "perf/genrm_calls/sum": self._calls,
                "perf/genrm_attempts/sum": self._attempts,
                "perf/genrm_time/sum": self._elapsed,
                "perf/genrm_time/mean": self._elapsed / self._calls,
                "perf/genrm_time/max": self._longest,
            }
            if reset:
                self._reset()
            return result


_metrics: ContextVar[GenRMMetrics | None] = ContextVar("genrm_metrics", default=None)


@contextmanager
def collect_genrm_metrics(metrics: GenRMMetrics | None = None) -> Iterator[GenRMMetrics]:
    if metrics is None:
        metrics = GenRMMetrics()
    token = _metrics.set(metrics)
    try:
        yield metrics
    finally:
        _metrics.reset(token)


@dataclass
class GenRMInvocation:
    attempts: int = 0


@contextmanager
def observe_genrm_invocation() -> Iterator[GenRMInvocation | None]:
    metrics = _metrics.get()
    if metrics is None:
        yield None
        return

    invocation = GenRMInvocation()
    start = monotonic()
    try:
        yield invocation
    finally:
        if invocation.attempts:
            metrics._record(monotonic() - start, invocation.attempts)
