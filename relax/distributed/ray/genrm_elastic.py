# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Placement, admission and lifecycle for the extra replicas of one GenRM."""

import time
from dataclasses import dataclass, field
from threading import Condition
from typing import Any, Callable
from uuid import uuid4

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from relax.distributed.ray.rollout_scale_types import ScaleInStatus, ScaleOutStatus
from relax.utils import device as device_utils
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_ray_accelerator_kwargs


logger = get_logger(__name__)
_HISTORY_SIZE = 128


def remaining(deadline: float) -> float:
    budget = deadline - time.monotonic()
    if budget <= 0:
        raise TimeoutError("GenRM operation timed out")
    return budget


@dataclass
class ElasticReplica:
    rank: int
    pg: Any = None
    pool: Any = None
    endpoint: tuple[str, int] | None = None
    nodes: tuple[str, ...] = ()
    needs_fence: bool = False


@dataclass
class ScaleOperation:
    direction: str
    target: int
    timeout: float
    started_at: float = field(default_factory=time.monotonic)
    request_id: str = field(default_factory=lambda: uuid4().hex)
    status: str = "PENDING"
    error_message: str | None = None


def allocate_replica(
    replica: ElasticReplica,
    width: int,
    gpus_per_node: int,
    node_group: str | None,
    deadline: float,
    stopping: Callable[[], bool],
) -> tuple:
    from relax.distributed.ray.placement_group import InfoActor, sort_key

    bundle = {device_utils.get_ray_accelerator_name(): 1, "CPU": 1}
    if node_group:
        # Keep the resource demand even when the extra worker group has zero nodes.
        bundle[f"{node_group}_gpu"] = 1
    per_node = min(width, gpus_per_node)
    replica.pg = ray.util.placement_group(
        [dict(bundle) for _ in range(width)], strategy="STRICT_PACK" if per_node == width else "PACK"
    )
    ready = replica.pg.ready()
    while not stopping():
        try:
            ray.get(ready, timeout=min(1, remaining(deadline)))
        except ray.exceptions.GetTimeoutError:
            continue
        break
    if stopping():
        raise RuntimeError("GenRM is shutting down")
    probes = []
    try:
        for index in range(width):
            probes.append(
                InfoActor.options(
                    scheduling_strategy=PlacementGroupSchedulingStrategy(
                        placement_group=replica.pg, placement_group_bundle_index=index
                    ),
                    **get_ray_accelerator_kwargs(1),
                ).remote()
            )
        records = ray.get([probe.get_gpu_placement.remote() for probe in probes], timeout=remaining(deadline))
    finally:
        for probe in probes:
            ray.kill(probe)
    ordered = sorted(
        ((index, host, gpu, node_id) for index, (host, gpu, node_id) in enumerate(records)),
        key=lambda entry: sort_key(entry[:3]),
    )
    hosts = set()
    for start in range(0, width, per_node):
        group = ordered[start : start + per_node]
        node_id = group[0][3]
        ids = [int(gpu) for _, _, gpu, _ in group]
        if (
            node_id in hosts
            or len(group) != per_node
            or any(item[3] != node_id for item in group)
            or ids != list(range(ids[0], ids[0] + per_node))
        ):
            raise RuntimeError("Elastic GenRM requires a contiguous GPU range on every replica node")
        hosts.add(node_id)
    replica.nodes = tuple(entry[3] for entry in ordered[::per_node])
    return replica.pg, [index for index, _, _, _ in ordered], [gpu for _, _, gpu, _ in ordered]


class GenRMElasticPool:
    def __init__(self, baseline_count: int, baseline: dict[int, tuple[str, int]]) -> None:
        self._condition = Condition()
        self._baseline_count = baseline_count
        self._baseline = baseline
        self._offloaded_baseline = False
        self._extra: dict[int, ElasticReplica] = {}
        self._retiring: dict[int, ElasticReplica] = {}
        self._leases: dict[str, int] = {}
        self._cursor = 0
        self._next_rank = baseline_count
        self._operations: dict[str, ScaleOperation] = {}
        self._active: ScaleOperation | None = None
        self._closed = False

    def publish_baseline(self, endpoints: dict[int, tuple[str, int]], *, offloaded: bool = False) -> None:
        with self._condition:
            self._baseline = endpoints
            self._offloaded_baseline = offloaded

    def _published(self) -> dict[int, tuple[str, int]]:
        return self._baseline | {rank: replica.endpoint for rank, replica in self._extra.items()}

    def admit(self, request_id: str) -> tuple[str, int] | None:
        with self._condition:
            endpoints = self._published()
            if self._closed or not endpoints:
                return None
            if request_id in self._leases:
                raise ValueError("GenRM request id is already in use")
            ranks = sorted(endpoints)
            rank = ranks[self._cursor % len(ranks)]
            self._cursor += 1
            self._leases[request_id] = rank
            return endpoints[rank]

    def finish(self, request_id: str, *, uncertain: bool = False) -> None:
        with self._condition:
            rank = self._leases.pop(request_id, None)
            if uncertain and rank is not None:
                replica = self._extra.pop(rank, None) or self._retiring.get(rank)
                if replica is not None:
                    # A POST may still be in transit. Close engine admission
                    # before accepting an idle sample as proof of drain.
                    replica.needs_fence = True
                    self._retiring[rank] = replica
            self._condition.notify_all()

    def stopping(self) -> bool:
        with self._condition:
            return self._closed

    def stop_admission(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def describe(self) -> dict:
        with self._condition:
            endpoints = self._published()
            return {
                "engines": [
                    {"rank": rank, "url": f"http://{host}:{port}", "status": "active", "elastic": rank in self._extra}
                    for rank, (host, port) in endpoints.items()
                ],
                "current_replicas": self._baseline_count + len(self._extra),
                "min_replicas": self._baseline_count,
                "offloaded_replicas": self._baseline_count if self._offloaded_baseline else 0,
                "active_requests": len(self._leases),
                "draining_replicas": len(self._retiring),
            }

    def _receipt(self, operation: ScaleOperation) -> dict:
        return {
            "request_id": operation.request_id,
            "direction": operation.direction,
            "status": operation.status,
            "target_replicas": operation.target,
            "current_replicas": self._baseline_count + len(self._extra),
            "min_replicas": self._baseline_count,
            "error_message": operation.error_message,
        }

    def reserve(self, direction: str, target: int, timeout: float) -> tuple[dict, str | None]:
        with self._condition:
            if self._closed or self._baseline_count == 0:
                return {"status": "INVALID", "error_message": "GenRM scaling requires a local baseline"}, None
            if self._active is not None:
                if (direction, target) == (self._active.direction, self._active.target):
                    return self._receipt(self._active), None
                return {
                    "status": "CONFLICT",
                    "error_message": f"Scale request {self._active.request_id} is in progress",
                }, None
            count = self._baseline_count + len(self._extra)
            if (
                target < self._baseline_count
                or (direction == "out" and target < count)
                or (direction == "in" and target > count)
            ):
                return {
                    "status": "INVALID",
                    "error_message": f"Cannot scale {direction} from {count} to {target}; minimum is {self._baseline_count}",
                }, None
            if count == target:
                return {
                    "status": "NOOP",
                    "request_id": None,
                    "current_replicas": count,
                    "target_replicas": target,
                }, None
            operation = ScaleOperation(direction, target, timeout)
            self._active = self._operations[operation.request_id] = operation
            if len(self._operations) > _HISTORY_SIZE:
                del self._operations[next(iter(self._operations))]
            return self._receipt(operation), operation.request_id

    def status(self, direction: str, request_id: str) -> dict | None:
        with self._condition:
            operation = self._operations.get(request_id)
            if operation is None or operation.direction != direction:
                return None
            return self._receipt(operation)

    def execute(self, request_id: str, bring_up: Callable[[ElasticReplica, float], None]) -> None:
        with self._condition:
            operation = self._active
            if operation is None or operation.request_id != request_id or operation.status != "PENDING":
                return
        deadline = operation.started_at + operation.timeout
        try:
            if operation.direction == "out":
                self._expand(operation, deadline, bring_up)
                final = ScaleOutStatus.ACTIVE
            else:
                self._shrink(operation, deadline)
                final = ScaleInStatus.COMPLETED
        except Exception as exc:
            logger.exception("GenRM scale %s failed for %s", operation.direction, operation.request_id)
            with self._condition:
                operation.error_message = str(exc) if isinstance(exc, TimeoutError) else type(exc).__name__
                operation.status = "FAILED"
                self._active = None
            return
        with self._condition:
            if operation.direction == "out" and self._baseline_count + len(self._extra) != operation.target:
                final = ScaleOutStatus.PARTIAL
                operation.error_message = "A GenRM replica was evicted during the operation"
            operation.status = final.value
            self._active = None

    def _expand(
        self, operation: ScaleOperation, deadline: float, bring_up: Callable[[ElasticReplica, float], None]
    ) -> None:
        with self._condition:
            operation.status = ScaleOutStatus.CREATING.value
            count = operation.target - self._baseline_count - len(self._extra)
            ranks = range(self._next_rank, self._next_rank + count)
            self._next_rank += count
        candidates = []
        try:
            for rank in ranks:
                replica = ElasticReplica(rank)
                candidates.append(replica)
                bring_up(replica, deadline)
            with self._condition:
                if self._closed:
                    raise RuntimeError("GenRM is shutting down")
                self._extra.update((replica.rank, replica) for replica in candidates)
        except Exception:
            with self._condition:
                self._retiring.update((replica.rank, replica) for replica in candidates)
            self.retry_cleanup()
            raise

    def _shrink(self, operation: ScaleOperation, deadline: float) -> None:
        with self._condition:
            operation.status = ScaleInStatus.DRAINING.value
            count = max(0, self._baseline_count + len(self._extra) - operation.target)
            selected = {rank: self._extra.pop(rank) for rank in sorted(self._extra, reverse=True)[:count]}
            self._retiring.update(selected)
            if not self._condition.wait_for(
                lambda: selected.keys().isdisjoint(self._leases.values()), timeout=max(0, deadline - time.monotonic())
            ):
                for rank, replica in selected.items():
                    if not replica.needs_fence:
                        self._extra[rank] = self._retiring.pop(rank)
                raise TimeoutError("GenRM requests did not drain before timeout")
            operation.status = ScaleInStatus.REMOVING.value
        for replica in selected.values():
            self._retire(replica, deadline)

    def _retire(self, replica: ElasticReplica, deadline: float) -> None:
        if replica.pool is not None:
            replica.pool.retire_elastic(deadline, drain=replica.endpoint is not None, fence=replica.needs_fence)
            replica.pool = None
        if replica.pg is not None:
            ray.util.remove_placement_group(replica.pg)
            while ray.util.placement_group_table(replica.pg).get("state") != "REMOVED":
                time.sleep(min(0.2, remaining(deadline)))
            replica.pg = None
        with self._condition:
            self._retiring.pop(replica.rank, None)

    def needs_cleanup(self) -> bool:
        with self._condition:
            occupied = set(self._leases.values())
            return any(rank not in occupied for rank in self._retiring)

    def retry_cleanup(self) -> None:
        with self._condition:
            occupied = set(self._leases.values())
            replicas = [replica for rank, replica in self._retiring.items() if rank not in occupied]
        for replica in replicas:
            try:
                self._retire(replica, time.monotonic() + 45)
            except Exception:
                logger.warning("GenRM replica %s still owns resources after retirement", replica.rank, exc_info=True)

    def fence_evicted_replicas(self) -> None:
        with self._condition:
            replicas = list(self._extra.values())
        for replica in replicas:
            pool = replica.pool
            if pool is not None and pool.eviction_requested():
                with self._condition:
                    if self._extra.pop(replica.rank, None) is not None:
                        self._retiring[replica.rank] = replica

    def close(self, timeout: float = 60) -> None:
        deadline = time.monotonic() + timeout
        with self._condition:
            self._closed = True
            self._retiring.update(self._extra)
            self._extra.clear()
            if not self._condition.wait_for(
                lambda: self._retiring.keys().isdisjoint(self._leases.values()),
                timeout=max(0, deadline - time.monotonic()),
            ):
                raise TimeoutError("GenRM still has requests in flight during shutdown")
            replicas = list(self._retiring.values())
        for replica in replicas:
            self._retire(replica, deadline)
