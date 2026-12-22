# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-writer CPU reservations for external tasks."""

from typing import Any


class TaskCpuBudget:
    """Reserve whole groups to preserve the first-model-request barrier.

    Release individual Sessions only after the caller confirms cleanup. There
    is no TTL or fail-open path: an unknown cleanup keeps its reservation.
    """

    def __init__(self, capacity: int = 0, pools: dict[str, int] | None = None) -> None:
        if type(capacity) is not int or capacity < 0:
            raise ValueError("agentic.task_cpu_budget must be a nonnegative integer")
        if pools is not None and (
            not isinstance(pools, dict)
            or not pools
            or any(
                not isinstance(name, str) or not name.strip() or type(size) is not int or size <= 0
                for name, size in pools.items()
            )
            or sum(pools.values()) != capacity
        ):
            raise ValueError("agentic.task_cpu_pools must map pool names to positive integers summing to the budget")
        self.pools = dict(pools or {"default": capacity})
        self.pool_used = dict.fromkeys(self.pools, 0)
        self.session_pools: dict[str, str] = {}
        self.capacity = capacity
        self.used = 0
        self.peak = 0
        self.reserved: dict[str, int] = {}
        self.waiting: dict[str, dict[str, int]] = {}
        self.closed: set[str] = set()
        self.unconfirmed: set[str] = set()

    def reserve(self, group_id: str, costs: dict[str, int]) -> dict[str, Any]:
        if not self.capacity:
            return self.snapshot() | {"granted": True}
        if not costs or any(type(cpu) is not int or cpu <= 0 for cpu in costs.values()):
            raise ValueError("Each task must request a positive integer CPU count")
        if sum(costs.values()) > max(self.pools.values()):
            raise ValueError("The whole group's CPU request exceeds every task CPU pool")
        if self.closed.intersection(costs):
            return self.snapshot() | {"granted": False, "cancelled": True}
        if any(sid in self.reserved and self.reserved[sid] != cpu for sid, cpu in costs.items()):
            raise ValueError("A Session cannot change its CPU reservation")
        if all(sid in self.reserved for sid in costs):
            return self.snapshot() | {"granted": True, "pool": self.session_pools[next(iter(costs))]}
        if any(sid in self.reserved for sid in costs):
            raise ValueError("Session reservations cannot overlap between groups")
        if group_id in self.waiting and self.waiting[group_id] != costs:
            raise ValueError("A group cannot change its pending CPU request")
        self.waiting[group_id] = dict(costs)
        available = {name: size - self.pool_used[name] for name, size in self.pools.items()}
        pool = max(available, key=available.get)
        # Other reservations may belong to paused training groups that
        # cannot finish until this evaluation returns.
        if self.unconfirmed and sum(costs.values()) > available[pool]:
            self.waiting.pop(group_id, None)
            raise RuntimeError(f"Unconfirmed task CPU releases prevent admission of {group_id}")
        # A paused training group may not release its CPUs until evaluation
        # finishes. Preserve arrival order among groups that actually fit.
        first_fit = next(
            (gid for gid, pending in self.waiting.items() if sum(pending.values()) <= available[pool]), None
        )
        granted = first_fit == group_id
        if granted:
            del self.waiting[group_id]
            self.reserved.update(costs)
            self.session_pools.update(dict.fromkeys(costs, pool))
            self.pool_used[pool] += sum(costs.values())
            self.used += sum(costs.values())
            self.peak = max(self.peak, self.used)
        return self.snapshot() | {"granted": granted, "pool": pool if granted else None}

    def mark_unconfirmed(self, session_ids: tuple[str, ...]) -> None:
        self.unconfirmed.update(sid for sid in session_ids if sid in self.reserved)

    def release(self, session_id: str, *, cancelled: bool = False) -> dict[str, Any]:
        # Only a cancelled submit can race a delayed acquire RPC. Do not
        # retain the identities of completed sessions for the entire run.
        if cancelled:
            self.closed.add(session_id)
        self.unconfirmed.discard(session_id)
        cpus = self.reserved.pop(session_id, 0)
        self.used -= cpus
        if pool := self.session_pools.pop(session_id, None):
            self.pool_used[pool] -= cpus
        for group_id, costs in list(self.waiting.items()):
            if session_id in costs:
                self.closed.add(session_id)
                del self.waiting[group_id]
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "pools": {
                name: {"capacity": size, "reserved_cpus": self.pool_used[name]} for name, size in self.pools.items()
            },
            "reserved_cpus": self.used,
            "peak_cpus": self.peak,
            "reserved_sessions": len(self.reserved),
            "waiting_groups": len(self.waiting),
        }
