# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Client-side GenRM request metrics scoped to one training rollout."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Iterator

    from relax.utils.types import Sample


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


def _p95(values: list[float]) -> float:
    return float(np.percentile(values, 95))


def _queue_time(meta: dict) -> float | None:
    if not isinstance(meta, dict):
        return None
    value = meta.get("queue_time")
    if value is None:
        reason = meta.get("finish_reason")
        if isinstance(reason, dict) and reason.get("type") == "abort":
            micros = reason.get("relax_queue_us")
            if type(micros) is int and 0 <= micros < 2**63:
                return micros / 1_000_000
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < float("inf")
        else None
    )


def _key(sample: Sample) -> int | str:
    return sample.response_key if sample.response_key is not None else id(sample)


@dataclass
class JudgeRequest:
    url: str
    start: float
    elapsed: float = 0.0
    queue: float | None = None
    no_response: bool = True
    rank: int | None = None

    def finish(self, output: dict | None) -> None:
        self.elapsed = monotonic() - self.start
        if isinstance(output, dict):
            self.no_response = False
            self.queue = _queue_time(output.get("meta_info") or {})


@dataclass
class Reward:
    start: float
    resumed: bool
    stop: float = 0.0
    completed: bool = False
    wait: float | None = None
    requests: list[JudgeRequest] = field(default_factory=list)

    def queue_time(self) -> float | None:
        # A single business reward can make several sequential judge calls.
        values = [r.queue for r in self.requests if r.queue is not None]
        return sum(values) if len(values) == len(self.requests) else None


class StepMetrics:
    def __init__(self) -> None:
        self.start = monotonic()
        self.cutoff: float | None = None
        self.rewards: dict[int | str, Reward] = {}
        self.policy_waits: list[float] = []
        self.policy_queues: list[float | None] = []
        self.submitted = self.groups = self.reused = self.aborted = 0

    def record_policy(self, meta: dict) -> None:
        self.policy_queues.append(_queue_time(meta))

    def generated_here(self, sample: Sample) -> bool:
        reward = self.rewards.get(_key(sample))
        return reward is not None and not reward.resumed

    def request_counts(self) -> Counter[tuple[str, int | None]]:
        return Counter((req.url, req.rank) for reward in self.rewards.values() for req in reward.requests)

    def metrics(self, delivered: list[Sample]) -> dict[str, float]:
        # Only rows actually committed to training define the exposed tail.
        keys = {_key(s) for s in delivered}
        accepted = [r for key, r in self.rewards.items() if key in keys and r.completed]
        policy = max((r.start for r in accepted if not r.resumed), default=self.start)
        judge = max((r.stop for r in accepted if r.requests), default=self.start)
        scored = [r for r in self.rewards.values() if r.requests]
        requests = [req for r in scored for req in r.requests]
        result = {
            "rollout/groups_submitted": self.groups,
            "rollout/samples_submitted": self.submitted,
            "rollout/samples_reused": self.reused,
            "rollout/samples_aborted": self.aborted,
            "rollout/samples_judge_resumed": sum(r.resumed for r in self.rewards.values()),
            "perf/rollout_finish_time": policy - self.start,
            "perf/genrm_finish_time": judge - self.start,
            "perf/genrm_tail_time": max(0.0, judge - policy),
            "perf/rollout_generated_samples": sum(not r.resumed for r in self.rewards.values()),
            "perf/genrm_completed_samples": sum(
                r.completed and not any(q.no_response for q in r.requests) for r in scored
            ),
            "perf/genrm_aborted_samples": sum(not r.completed for r in self.rewards.values()),
            "perf/genrm_calls/sum": len(requests),
            # PartialGenRM issues one HTTP attempt per live invocation.
            "perf/genrm_attempts/sum": len(requests),
            "perf/genrm_no_response/sum": sum(r.no_response for r in requests),
        }
        times = [r.elapsed for r in requests]
        if times:
            result["perf/genrm_time/sum"] = sum(times)
            result["perf/genrm_time/mean"] = sum(times) / len(times)
            result["perf/genrm_time/max"] = max(times)
            result["perf/genrm_time/p95"] = _p95(times)
        waits = [r.wait for r in scored if r.wait is not None]
        for role, queues, clients in (
            ("rollout", self.policy_queues, self.policy_waits),
            ("genrm", [r.queue_time() for r in scored], waits),
        ):
            known = [q for q in queues if q is not None]
            if queues:
                result[f"perf/{role}_queue_time/coverage"] = len(known) / len(queues)
            if known:
                result[f"perf/{role}_queue_time/p95"] = _p95(known)
            if clients:
                result[f"perf/{role}_client_wait/p95"] = _p95(clients)

        # Include interrupted waiters that never acquired a permit. Exclude
        # local format checks and checkpoint replay with no judge work.
        events = []
        for r in self.rewards.values():
            if r.completed and not r.requests:
                continue
            stop = min(r.stop, self.cutoff) if self.cutoff is not None else r.stop
            if stop > r.start:
                events.extend(((r.start, 1), (stop, -1)))
        pending = peak = 0
        busy = 0.0
        previous = self.start
        for timestamp, delta in sorted(events):
            if pending:
                busy += timestamp - previous
            pending += delta
            peak = max(peak, pending)
            previous = timestamp
        result["perf/genrm_pending_samples/max"] = peak
        result["perf/genrm_pending_time"] = busy
        return result


current_step: ContextVar[StepMetrics | None] = ContextVar("genrm_step", default=None)
_reward: ContextVar[Reward | None] = ContextVar("genrm_reward", default=None)


@contextmanager
def collect_step() -> Iterator[StepMetrics]:
    step = StepMetrics()
    token = current_step.set(step)
    try:
        yield step
    finally:
        current_step.reset(token)


@contextmanager
def observe_reward(sample: Sample, resumed: bool) -> Iterator[None]:
    step = current_step.get()
    if step is None:
        yield
        return
    reward = Reward(monotonic(), resumed)
    step.rewards[_key(sample)] = reward
    token = _reward.set(reward)
    try:
        yield
        reward.completed = True
    finally:
        reward.stop = monotonic()
        _reward.reset(token)


def record_client_wait(seconds: float) -> None:
    if (reward := _reward.get()) is not None and reward.wait is None:
        reward.wait = seconds


def begin_request(url: str, rank: int | None = None) -> JudgeRequest | None:
    if (reward := _reward.get()) is None:
        return None
    request = JudgeRequest(url, monotonic(), rank=rank)
    reward.requests.append(request)
    return request
