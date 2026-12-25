# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Runtime-owned global admission queue for agentic backend attempts."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import httpx
import ray
from prometheus_client.parser import text_string_to_metric_families

from relax.agentic.config import AgenticConfig
from relax.agentic.session.admission import AdmissionAction, AdmissionReason, BudgetState, GrantResult, WorkerSnapshot
from relax.agentic.session.task_budget import TaskCpuBudget
from relax.utils.http_utils import router_worker_base_urls


_RECONCILE_INTERVAL_S = 2.0
_LEASE_TTL_S = 600.0
_METRICS_TIMEOUT_S = 5.0
_MAX_CONCURRENCY = 131072
_KV_GAUGE_NAMES = (
    "sglang:max_total_num_tokens",
    "sglang:num_used_tokens",
    "sglang:token_usage",
    "sglang:full_token_usage",
)
_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{|\s)")


@dataclass
class _Waiter:
    ticket_id: str
    tokens: int
    enqueued_at: float
    result: asyncio.Future[dict[str, Any]]


def _parse_engine_kv_gauges(text: str) -> dict[str | None, dict[str, float]]:
    """Deduplicate TP replicas within each independent DP token pool."""
    metric_lines = []
    for line in text.splitlines():
        line = line.strip()
        match = _PROM_LINE_RE.match(line)
        if match is not None and match.group(1) in _KV_GAUGE_NAMES:
            metric_lines.append(line)

    gauges_by_dp: dict[str | None, dict[str, float]] = {}
    for family in text_string_to_metric_families("\n".join(metric_lines)):
        for sample in family.samples:
            # Prefill cache cannot fund leases held throughout decode. This also
            # handles legacy routers whose worker discovery has no role metadata.
            if sample.labels.get("engine_type") == "prefill":
                continue
            gauges = gauges_by_dp.setdefault(sample.labels.get("dp_rank"), {})
            gauges[sample.name] = max(gauges.get(sample.name, sample.value), sample.value)
    return gauges_by_dp


def _decision(
    action: AdmissionAction,
    reason: AdmissionReason,
    *,
    ticket_id: str,
    tokens: int,
    lease_id: str | None = None,
    owner_epoch: int = -1,
    wait_s: float = 0.0,
) -> dict[str, Any]:
    return {
        "action": action.value,
        "reason": reason.value,
        "ticket_id": ticket_id,
        "reservation_tokens": tokens,
        "lease_id": lease_id,
        "owner_epoch": owner_epoch,
        "wait_s": wait_s,
    }


RankHint = tuple[str, int]


class RankAwarePermits:
    """Prefer a sticky session whose last rank has room.

    Hints never change routing.
    """

    def __init__(self, capacity: int, slots: int):
        self.capacity = capacity
        self.slots = slots
        self.active: dict[str, RankHint | None] = {}
        self.loads: Counter[RankHint] = Counter()
        self.waiters: dict[str, tuple[RankHint | None, int, asyncio.Future]] = {}
        self.grants = 0

    async def acquire(self, permit_id: str, hint: RankHint | None) -> None:
        ready = asyncio.get_running_loop().create_future()
        # Allow at most one extra fleet turnover beyond the original FIFO position.
        self.waiters[permit_id] = (hint, self.grants + len(self.waiters) + self.capacity, ready)
        self._grant()
        try:
            await ready
        except asyncio.CancelledError:
            self.waiters.pop(permit_id, None)
            if permit_id in self.active:
                self.release(permit_id)
            raise

    def release(self, permit_id: str) -> None:
        hint = self.active.pop(permit_id)
        if hint is not None:
            self.loads[hint] -= 1
            if not self.loads[hint]:
                del self.loads[hint]
        self._grant()

    def _grant(self) -> None:
        while self.waiters and len(self.active) < self.capacity:
            # Fall back to the oldest live request when every known rank is full.
            chosen = None
            for key, (hint, deadline, ready) in self.waiters.items():
                if ready.cancelled():
                    continue
                if chosen is None:
                    chosen = key
                    if self.grants >= deadline:
                        break
                if hint is None or self.loads[hint] < self.slots:
                    chosen = key
                    break
            if chosen is None:
                return
            hint, _, ready = self.waiters.pop(chosen)
            self.active[chosen] = hint
            if hint is not None:
                self.loads[hint] += 1
            self.grants += 1
            ready.set_result(None)


@ray.remote(max_concurrency=_MAX_CONCURRENCY)
class AdmissionCoordinator:
    """Single-writer token ledger and FIFO waiter queue shared by all
    Shards."""

    def __init__(self, args: Any) -> None:
        config = AgenticConfig.from_args(args)
        self._task_cpu_budget = TaskCpuBudget(config.task_cpu_budget, config.task_cpu_pools)
        self._task_cpu_changed = asyncio.Event()
        self._program_admission = bool(args.agentic_program_admission)
        self._router_ip = args.sglang_router_ip
        self._router_port = args.sglang_router_port
        self._max_wait_s = float(args.agentic_admission_max_wait_s)
        capacity = args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
        dp = max(getattr(args, "sglang_dp_size", 1) or 1, getattr(args, "sglang_attn_dp_size", 1) or 1)
        slots = (getattr(args, "sglang_max_running_requests", None) or 0) // dp
        policy = getattr(args, "sglang_router_policy", None) or getattr(args, "router_policy", None)
        if (
            slots
            and dp > 1
            and policy == "manual"
            and getattr(args, "router_dp_aware", False)
            and not getattr(args, "_sglang_router_pd_disaggregation", False)
            and getattr(args, "prefill_num_servers", None) is None
        ):
            self._request_permits = RankAwarePermits(capacity, slots)
        else:
            self._request_permits = asyncio.BoundedSemaphore(capacity)
        self._active_request_permits: set[str] = set()
        self._cancelled_request_permits: dict[str, bool] = {}
        self._state = BudgetState(
            headroom=float(args.agentic_admission_headroom),
            pressure_threshold=float(args.agentic_admission_pressure_threshold),
            lease_ttl_s=_LEASE_TTL_S,
            staleness_s=max(3 * _RECONCILE_INTERVAL_S, 5.0),
        )
        self._waiters: dict[str, _Waiter] = {}
        self._waiter_order: deque[str] = deque()
        self._cancelled_tickets: dict[str, float] = {}
        self._counters: dict[str, float] = {}
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(_METRICS_TIMEOUT_S), trust_env=False)
        self._poll_task: asyncio.Task[None] | None = None

    async def acquire_task_cpus(self, group_id: str, costs: dict[str, int], *, mode: str = "train") -> str:
        """One wait per Group, woken by ledger changes."""
        while True:
            changed = self._task_cpu_changed
            status = self._task_cpu_budget.reserve(group_id, costs, mode=mode)
            if status.get("cancelled"):
                # A single acquire RPC owns these unique Session IDs. Even
                # if its reply is lost, it can no longer claim a reservation.
                self._task_cpu_budget.closed.difference_update(costs)
                raise RuntimeError(f"Task CPU admission cancelled for {group_id}")
            if status["granted"]:
                pool = status["pool"]
                self._notify_task_cpu_change()
                return pool
            await changed.wait()

    async def mark_task_cpus_leased(self, session_ids: tuple[str, ...]) -> None:
        self._task_cpu_budget.prelaunched.difference_update(session_ids)

    async def release_task_cpus(self, session_ids: tuple[str, ...], *, cancelled: bool = False) -> bool:
        """Return whether withdrawal still needs the outstanding acquire to settle."""
        for session_id in session_ids:
            self._task_cpu_budget.release(session_id, cancelled=cancelled)
        self._notify_task_cpu_change()
        return cancelled and not self._task_cpu_budget.closed.isdisjoint(session_ids)

    async def confirm_task_cpu_withdrawal(self, session_ids: tuple[str, ...]) -> None:
        self._task_cpu_budget.closed.difference_update(session_ids)

    async def mark_task_cpus_unconfirmed(self, session_ids: tuple[str, ...]) -> None:
        self._task_cpu_budget.mark_unconfirmed(session_ids)
        self._notify_task_cpu_change()

    def _notify_task_cpu_change(self) -> None:
        self._task_cpu_changed.set()
        self._task_cpu_changed = asyncio.Event()

    async def start(self) -> None:
        if not self._program_admission or not self._router_ip or not self._router_port or self._poll_task is not None:
            return
        await self._reconcile_once()
        self._poll_task = asyncio.create_task(self._poll_loop(), name="agentic-admission-reconcile")

    async def set_router_address(self, router_ip: str, router_port: int) -> None:
        """Start admission polling once the managed router is ready."""
        if self._router_ip is not None and (self._router_ip, self._router_port) != (router_ip, router_port):
            raise RuntimeError("Cannot replace an admission router within its lifecycle")
        self._router_ip, self._router_port = router_ip, router_port
        await self.start()

    def _free_permit(self, permit_id: str) -> None:
        if isinstance(self._request_permits, RankAwarePermits):
            self._request_permits.release(permit_id)
        else:
            self._request_permits.release()

    async def acquire_request_permit(self, permit_id: str, hint: RankHint | None = None) -> bool:
        if self._cancelled_request_permits.pop(permit_id, False):
            return False
        if isinstance(self._request_permits, RankAwarePermits):
            await self._request_permits.acquire(permit_id, hint)
        else:
            await self._request_permits.acquire()
        if self._cancelled_request_permits.pop(permit_id, False):
            self._free_permit(permit_id)
            return False
        self._active_request_permits.add(permit_id)
        return True

    @ray.method(max_task_retries=2)
    async def cancel_request_permit(self, permit_id: str) -> None:
        if permit_id in self._active_request_permits:
            self._active_request_permits.remove(permit_id)
            self._free_permit(permit_id)
            return
        self._cancelled_request_permits[permit_id] = True

    @ray.method(max_task_retries=2)
    async def release_request_permit(self, permit_id: str) -> None:
        if permit_id not in self._active_request_permits:
            return
        self._active_request_permits.remove(permit_id)
        self._free_permit(permit_id)

    async def acquire(self, request: dict[str, Any]) -> dict[str, Any]:
        ticket_id = str(request["ticket_id"])
        tokens = max(0, int(request["reservation_tokens"]))
        if self._cancelled_tickets.pop(ticket_id, None) is not None:
            return _decision(AdmissionAction.BYPASS, AdmissionReason.CANCELLED, ticket_id=ticket_id, tokens=tokens)
        if bool(request.get("protected")):
            self._increment("bypass")
            self._increment("bypass_protected")
            return _decision(AdmissionAction.BYPASS, AdmissionReason.PROTECTED, ticket_id=ticket_id, tokens=tokens)

        lease = self._state.lease_for_ticket(ticket_id)
        if lease is not None:
            return _decision(
                AdmissionAction.ADMIT,
                AdmissionReason.CAPACITY_AVAILABLE,
                ticket_id=ticket_id,
                tokens=lease.tokens,
                lease_id=lease.lease_id,
                owner_epoch=lease.owner_epoch,
            )
        waiter = self._waiters.get(ticket_id)
        if waiter is not None and waiter.tokens != tokens:
            raise RuntimeError(f"admission ticket {ticket_id!r} was retried with a different reservation")
        if waiter is None:
            if not self._waiters:
                immediate = self._state.reserve(ticket_id=ticket_id, tokens=tokens, now=time.monotonic())
                if immediate.granted or immediate.reason is AdmissionReason.DEGRADED:
                    return self._finish_grant(ticket_id, immediate)
            waiter = _Waiter(ticket_id, tokens, time.monotonic(), asyncio.get_running_loop().create_future())
            self._waiters[ticket_id] = waiter
            self._waiter_order.append(ticket_id)
            self._increment("wait")
            self._drain_waiters()
        return await waiter.result

    async def cancel(self, ticket_id: str) -> None:
        waiter = self._waiters.pop(ticket_id, None)
        lease = self._state.lease_for_ticket(ticket_id)
        if waiter is not None:
            self._increment("cancelled")
            if not waiter.result.done():
                waiter.result.set_result(
                    _decision(
                        AdmissionAction.BYPASS,
                        AdmissionReason.CANCELLED,
                        ticket_id=ticket_id,
                        tokens=waiter.tokens,
                        wait_s=time.monotonic() - waiter.enqueued_at,
                    )
                )
        elif lease is None:
            self._cancelled_tickets[ticket_id] = time.monotonic()
        self._state.release_ticket(ticket_id)
        self._drain_waiters()

    async def release(self, lease_id: str) -> None:
        self._state.release(lease_id)
        self._drain_waiters()

    async def metrics(self, reset: bool = False) -> dict[str, float]:
        if not self._program_admission:
            return {}
        snapshot = self._state.snapshot(now=time.monotonic(), reset_usage_window=reset)
        counters = self._counters.copy()
        wait_granted = counters.pop("wait_granted", 0)
        wait_seconds_sum = counters.pop("wait_seconds_sum", 0.0)
        lease_expired = counters.pop("lease_expired", 0)
        metrics = {f"admission/{key}": value for key, value in counters.items()}
        # Preserve the legacy decision-event rates after DEFER became a FIFO
        # wait. These are rates over admission decisions, not unique tickets:
        # one ticket may contribute a wait decision and a later admit/bypass.
        admit = counters.get("admit", 0.0)
        defer = counters.get("wait", 0.0)
        bypass = counters.get("bypass", 0.0)
        decision_total = admit + defer + bypass
        if decision_total > 0:
            metrics["admission/defer_rate"] = defer / decision_total
            metrics["admission/degraded_rate"] = counters.get("bypass_degraded", 0.0) / decision_total
        metrics["admission/waiting"] = float(len(self._waiters))
        if wait_granted:
            metrics["admission/wait_seconds_mean"] = wait_seconds_sum / wait_granted
        ceiling = float(snapshot["capacity"])
        reserved = float(snapshot["reserved_tokens"])
        metrics.update(
            {
                "budget/ceiling": ceiling,
                "budget/reserved": reserved,
                "budget/available_tokens": float(snapshot["available_tokens"]),
                "budget/lease_count": float(snapshot["lease_count"]),
                "budget/kv_token_usage_mean": float(snapshot["kv_usage_mean"]),
                "budget/kv_token_usage_max": float(snapshot["kv_usage_max"]),
                "budget/epoch": float(snapshot["epoch"]),
                "budget/degraded": float(snapshot["degraded"]),
            }
        )
        if ceiling > 0:
            metrics["budget/reserved_utilization"] = reserved / ceiling
        if lease_expired:
            metrics["budget/lease_expired"] = lease_expired
        if reset:
            self._counters.clear()
        return metrics

    async def shutdown(self) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            await asyncio.gather(self._poll_task, return_exceptions=True)
            self._poll_task = None
        for waiter in self._waiters.values():
            if not waiter.result.done():
                waiter.result.set_result(
                    _decision(
                        AdmissionAction.BYPASS,
                        AdmissionReason.DEGRADED,
                        ticket_id=waiter.ticket_id,
                        tokens=waiter.tokens,
                    )
                )
        self._waiters.clear()
        self._waiter_order.clear()
        self._cancelled_tickets.clear()
        await self._client.aclose()

    def _finish_grant(self, ticket_id: str, grant: GrantResult, *, wait_s: float = 0.0) -> dict[str, Any]:
        if grant.granted:
            assert grant.lease_id is not None
            self._increment("admit")
            if wait_s:
                self._increment("wait_granted")
                self._increment("wait_seconds_sum", wait_s)
            return _decision(
                AdmissionAction.ADMIT,
                grant.reason,
                ticket_id=ticket_id,
                tokens=grant.reservation_tokens,
                lease_id=grant.lease_id,
                owner_epoch=grant.owner_epoch,
                wait_s=wait_s,
            )
        assert grant.reason is AdmissionReason.DEGRADED
        self._increment("bypass")
        self._increment("bypass_degraded")
        return _decision(
            AdmissionAction.BYPASS,
            grant.reason,
            ticket_id=ticket_id,
            tokens=grant.reservation_tokens,
            wait_s=wait_s,
        )

    def _drain_waiters(self) -> None:
        now = time.monotonic()
        while self._waiter_order:
            ticket_id = self._waiter_order[0]
            waiter = self._waiters.get(ticket_id)
            if waiter is None:
                self._waiter_order.popleft()
                continue
            waited = now - waiter.enqueued_at
            if waited >= self._max_wait_s:
                self._waiter_order.popleft()
                self._waiters.pop(ticket_id)
                self._increment("bypass")
                self._increment("bypass_aged")
                waiter.result.set_result(
                    _decision(
                        AdmissionAction.BYPASS,
                        AdmissionReason.AGED,
                        ticket_id=ticket_id,
                        tokens=waiter.tokens,
                        wait_s=waited,
                    )
                )
                continue
            grant = self._state.reserve(ticket_id=ticket_id, tokens=waiter.tokens, now=now)
            if not grant.granted and grant.reason is not AdmissionReason.DEGRADED:
                break
            self._waiter_order.popleft()
            self._waiters.pop(ticket_id)
            waiter.result.set_result(self._finish_grant(ticket_id, grant, wait_s=waited))

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(_RECONCILE_INTERVAL_S)
            await self._reconcile_once()

    async def _reconcile_once(self) -> None:
        try:
            snapshots = await self._fetch_worker_snapshots()
        except Exception:
            snapshots = []
        now = time.monotonic()
        self._state.reconcile(snapshots, now=now)
        expired = set(self._state.expire_ttl(now))
        if expired:
            self._increment("lease_expired", len(expired))
        self._cancelled_tickets = {
            ticket_id: cancelled_at
            for ticket_id, cancelled_at in self._cancelled_tickets.items()
            if now - cancelled_at <= _LEASE_TTL_S
        }
        self._drain_waiters()

    async def _fetch_worker_snapshots(self) -> list[WorkerSnapshot]:
        base_url = f"http://{self._router_ip}:{self._router_port}"
        raw_urls: list[str]
        try:
            response = await self._client.get(f"{base_url}/workers")
            response.raise_for_status()
            raw_urls = [
                worker["url"]
                for worker in response.json()["workers"]
                if worker["url"] and worker["is_healthy"] and worker.get("worker_type") != "prefill"
            ]
        except Exception:
            response = await self._client.get(f"{base_url}/list_workers")
            response.raise_for_status()
            raw_urls = list(response.json()["urls"])
        urls = router_worker_base_urls(raw_urls)
        responses = await asyncio.gather(*(self._client.get(f"{url}/metrics") for url in urls))
        snapshots = []
        worker_urls = set(raw_urls)
        for url, response in zip(urls, responses, strict=True):
            response.raise_for_status()
            for dp_rank, gauges in _parse_engine_kv_gauges(response.text).items():
                engine_id = url if dp_rank is None else f"{url}@{dp_rank}"
                # A base URL advertises the whole engine; a DP-qualified URL
                # advertises only that healthy pool, even if /metrics exposes more.
                if dp_rank is not None and url not in worker_urls and engine_id not in worker_urls:
                    continue
                capacity = int(gauges.get("sglang:max_total_num_tokens", 0))
                used = int(gauges.get("sglang:num_used_tokens", 0))
                usage = gauges.get("sglang:token_usage", gauges.get("sglang:full_token_usage", 0.0))
                if usage == 0.0 and capacity:
                    usage = used / capacity
                snapshots.append(WorkerSnapshot(engine_id, capacity, usage, used))
        return snapshots

    def _increment(self, key: str, value: float = 1.0) -> None:
        self._counters[key] = self._counters.get(key, 0.0) + value


class RayAdmissionClient:
    """Cancellation-safe client for one runtime-owned Coordinator."""

    def __init__(self, handle: Any) -> None:
        self.handle = handle

    async def acquire(self, request: dict[str, Any]) -> dict[str, Any]:
        ticket_id = str(request["ticket_id"])
        acquire_ref = self.handle.acquire.remote(request)
        try:
            return await asyncio.shield(acquire_ref)
        except asyncio.CancelledError:
            cleanup = asyncio.gather(self.handle.cancel.remote(ticket_id), acquire_ref, return_exceptions=True)
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            raise
        except Exception:
            await asyncio.gather(self.handle.cancel.remote(ticket_id), return_exceptions=True)
            return _decision(
                AdmissionAction.BYPASS,
                AdmissionReason.DEGRADED,
                ticket_id=ticket_id,
                tokens=int(request["reservation_tokens"]),
            )

    async def release(self, lease_id: str) -> None:
        try:
            await asyncio.shield(self.handle.release.remote(lease_id))
        except Exception:
            return
