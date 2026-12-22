# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Placement, admission and lifecycle for the extra replicas of one GenRM."""

import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from threading import Condition
from typing import Any, Callable
from uuid import uuid4

import ray

from relax.distributed.ray.rollout_scale_types import (
    ScaleInRequest,
    ScaleInStatus,
    ScaleOutRequest,
    ScaleOutStatus,
    normalize_engine_addr,
)
from relax.utils import scale_utils
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_HISTORY_SIZE = 128


class _TargetReached(Exception):
    """A recovered replica filled the last slot during startup."""


def remaining(deadline: float) -> float:
    budget = deadline - time.monotonic()
    if budget <= 0:
        raise TimeoutError("GenRM operation timed out")
    return budget


def wait_for_replica(refs, *, timeout: float, poll: Callable[[], None]):
    deadline = time.monotonic() + timeout
    while True:
        poll()
        try:
            return ray.get(refs, timeout=min(1, remaining(deadline)))
        except ray.exceptions.GetTimeoutError:
            continue


@dataclass
class ElasticReplica:
    rank: int
    pg: Any = None
    pool: Any = None
    endpoint: tuple[str, int] | None = None
    nodes: tuple[str, ...] = ()
    uncertain_ids: set[str] = field(default_factory=set)
    needs_fence: bool = False
    force: bool = False


@dataclass
class ScaleOperation:
    request: ScaleOutRequest | ScaleInRequest
    target: int
    selected: tuple[int, ...] = ()
    started_at: float = field(default_factory=time.monotonic)
    cancel_cleanup: set[int] | None = None
    staged_count: int = 0

    @property
    def direction(self) -> str:
        return "out" if isinstance(self.request, ScaleOutRequest) else "in"


def allocate_replica(
    replica: ElasticReplica,
    width: int,
    gpus_per_node: int,
    node_group: str | None,
    deadline: float,
    wait_for_startup: Callable,
) -> tuple:
    from relax.distributed.ray.placement_group import gpu_bundle, order_gpu_bundles, probe_gpu_bundles

    bundle = gpu_bundle(node_group)
    per_node = min(width, gpus_per_node)
    replica.pg = ray.util.placement_group(
        [dict(bundle) for _ in range(width)], strategy="STRICT_PACK" if per_node == width else "PACK"
    )
    wait_for_startup(replica.pg.ready(), timeout=remaining(deadline))
    with probe_gpu_bundles(replica.pg, width) as refs:
        records = wait_for_startup(refs, timeout=remaining(deadline))
    ordered = order_gpu_bundles(records)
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
    def __init__(
        self, baseline_count: int, baseline: dict[int, tuple[str, int]], *, keep_partial: bool = False
    ) -> None:
        self._condition = Condition()
        self._baseline_count = baseline_count
        self._baseline = baseline
        self._offloaded_baseline = False
        self._extra: dict[int, ElasticReplica] = {}
        self._retiring: dict[int, ElasticReplica] = {}
        self._leases: dict[str, int] = {}
        self._interrupted: set[str] = set()
        self._cursor = 0
        self._next_rank = baseline_count
        self._recovery_limit = baseline_count
        self._operations: dict[str, ScaleOperation] = {}
        self._active: ScaleOperation | None = None
        self._closed = False
        self._keep_partial = keep_partial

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
            logger.debug("GenRM admitted rid=%s rank=%s endpoint=%s", request_id, rank, endpoints[rank])
            return endpoints[rank]

    def finish(self, request_id: str, *, uncertain: bool = False) -> bool:
        with self._condition:
            rank = self._leases.pop(request_id, None)
            interrupted = request_id in self._interrupted
            self._interrupted.discard(request_id)
            if uncertain and not interrupted and rank is not None:
                active = self._extra.pop(rank, None)
                replica = active or self._retiring.get(rank)
                if replica is not None:
                    # Only uncertain delivery can initiate recovery. Never
                    # reverse a concurrent shrink, eviction or shutdown.
                    if active or replica.uncertain_ids:
                        replica.uncertain_ids.add(request_id)
                    logger.warning(
                        "GenRM uncertain rid=%s rank=%s endpoint=%s pending_fences=%s",
                        request_id,
                        rank,
                        replica.endpoint,
                        len(replica.uncertain_ids),
                    )
                    # A POST may still be in transit. Close engine admission
                    # before accepting an idle sample as proof of drain.
                    replica.needs_fence = True
                    self._retiring[rank] = replica
            self._condition.notify_all()
            return interrupted

    def stopping(self) -> bool:
        with self._condition:
            return self._closed or (
                self._active is not None
                and self._active.direction == "out"
                and self._active.request.status == ScaleOutStatus.REMOVING
            )

    def stop_admission(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def describe(self) -> dict:
        with self._condition:
            endpoints = self._published()
            return {
                "engines": [
                    {
                        "rank": rank,
                        "engine_id": f"engine_{rank}",
                        "url": f"http://{host}:{port}",
                        "status": "active",
                        "elastic": rank in self._extra,
                    }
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
            **operation.request.to_dict(),
            "direction": operation.direction,
            "target_replicas": operation.target,
            "current_replicas": self._baseline_count + len(self._extra),
            "min_replicas": self._baseline_count,
        }

    def _remember(self, operation: ScaleOperation) -> None:
        self._operations[operation.request.request_id] = operation
        if len(self._operations) > _HISTORY_SIZE:
            del self._operations[next(iter(self._operations))]

    def _complete(self, operation: ScaleOperation, status: ScaleInStatus | ScaleOutStatus, error: str = "") -> None:
        operation.request.update_status(status, error or None)
        self._active = None

    def _select_scale_in(self, target: int, engine_urls: tuple[str, ...], *, force: bool = False) -> tuple[int, ...]:
        if target:
            count = max(0, self._baseline_count + len(self._extra) - target)
            live = tuple(sorted(self._extra, reverse=True)[:count])
            # Draining replicas already own GPUs but do not count towards the live target.
            return live + tuple(self._retiring) if force else live
        addresses = set(engine_urls)
        replicas = self._retiring | self._extra if force else self._extra
        # Prefer an active replica if its address was reused after shutdown.
        ranks_by_address = {
            f"{replica.endpoint[0]}:{replica.endpoint[1]}": rank
            for rank, replica in replicas.items()
            if replica.endpoint is not None
        }
        return tuple(rank for address, rank in ranks_by_address.items() if address in addresses)

    def reserve(
        self,
        direction: str,
        target: int,
        timeout: float,
        *,
        engine_urls: tuple[str, ...] = (),
        force: bool = False,
        dry_run: bool = False,
    ) -> tuple[dict, str | None]:
        urls = tuple(dict.fromkeys(normalize_engine_addr(url) for url in engine_urls)) if target == 0 else ()
        with self._condition:
            if self._closed or self._baseline_count == 0:
                return {"status": "INVALID", "error_message": "GenRM scaling requires a local baseline"}, None
            if (not target and not urls) or (target and target < self._baseline_count):
                return {
                    "status": "INVALID",
                    "error_message": f"GenRM requires at least {self._baseline_count} baseline replicas",
                }, None
            if self._active is not None:
                pending = self._active.request
                if direction == "out":
                    duplicate = isinstance(pending, ScaleOutRequest) and self._active.target == target
                else:
                    duplicate = (
                        isinstance(pending, ScaleInRequest)
                        and pending.num_replicas == target
                        and set(pending.engine_urls) == set(urls)
                        and pending.force == force
                        and not dry_run
                    )
                if duplicate:
                    return self._receipt(self._active), None
                return {
                    "status": "CONFLICT",
                    "error_message": f"Scale request {pending.request_id} is in progress",
                }, None
            count = self._baseline_count + len(self._extra)
            target_met = target > 0 and (count >= target if direction == "out" else count <= target)
            force_drain = direction == "in" and force and bool(self._retiring)
            if target_met and not dry_run and not force_drain:
                if direction == "in":
                    # Quarantined replicas are invisible to the live count.
                    self._recovery_limit = min(self._recovery_limit, target)
                return {
                    "status": "NOOP",
                    "request_id": None,
                    "current_replicas": count,
                    "target_replicas": target,
                }, None

            selected = () if direction == "out" else self._select_scale_in(target, urls, force=force)
            target_total = target or count - sum(rank in self._extra for rank in selected)
            request_id = uuid4().hex
            if direction == "out":
                request = ScaleOutRequest(
                    request_id, ScaleOutStatus.PENDING, num_replicas=target - count, timeout_secs=timeout
                )
            else:
                request = ScaleInRequest(
                    request_id,
                    ScaleInStatus.COMPLETED if dry_run else ScaleInStatus.PENDING,
                    num_replicas=target,
                    engine_urls=list(urls),
                    timeout_secs=timeout,
                    force=force,
                    dry_run=dry_run,
                    selected_engines=[f"engine_{rank}" for rank in selected],
                )
            operation = ScaleOperation(request, target_total, selected)
            self._remember(operation)
            if isinstance(request, ScaleInRequest) and urls and not selected:
                request.update_status(ScaleInStatus.FAILED, "No elastic GenRM replicas match engine_urls")
                return self._receipt(operation), None
            if dry_run:
                return self._receipt(operation), None
            self._active = operation
            return self._receipt(operation), request_id

    def status(self, direction: str, request_id: str) -> dict | None:
        with self._condition:
            operation = self._operations.get(request_id)
            if operation is None or operation.direction != direction:
                return None
            return self._receipt(operation)

    def list_requests(self, direction: str, status: str | None) -> list[dict]:
        with self._condition:
            return [
                self._receipt(operation)
                for operation in reversed(self._operations.values())
                if operation.direction == direction and (status is None or operation.request.status == status)
            ]

    def _cancel(self, operation: ScaleOperation, *, dry_run: bool) -> dict:
        request = operation.request
        assert isinstance(request, ScaleOutRequest)
        if not request.can_cancel():
            return {
                "request_id": request.request_id,
                "status": request.status.value,
                "error": "Request cannot be cancelled in current state",
            }
        if not dry_run:
            if request.status == ScaleOutStatus.PENDING:
                self._complete(operation, ScaleOutStatus.CANCELLED)
            else:
                request.update_status(ScaleOutStatus.REMOVING)
        return self._receipt(operation)

    def cancel_scale_out(self, request_id: str) -> dict | None:
        with self._condition:
            operation = self._operations.get(request_id)
            if operation is None or operation.direction != "out":
                return None
            return self._cancel(operation, dry_run=False)

    def cancel_scale_out_requests(self, status: str | None, dry_run: bool) -> dict:
        with self._condition:
            succeeded, skipped = [], []
            for operation in self._operations.values():
                if operation.direction != "out" or (status is not None and operation.request.status != status):
                    continue
                result = self._cancel(operation, dry_run=dry_run)
                if "error" in result:
                    skipped.append(
                        {
                            "request_id": result["request_id"],
                            "reason": result["error"],
                            "current_status": result["status"],
                        }
                    )
                else:
                    succeeded.append(result["request_id"])
            return {"succeeded": succeeded, "skipped": skipped}

    def execute(self, request_id: str, bring_up: Callable[[ElasticReplica, float], None]) -> None:
        with self._condition:
            operation = self._active
            if operation is None or operation.request.request_id != request_id:
                return
            request = operation.request
            if request.status.value != "PENDING":
                return
            deadline = operation.started_at + request.timeout_secs
            if isinstance(request, ScaleOutRequest):
                request.update_status(ScaleOutStatus.CREATING)
            else:
                request.update_status(ScaleInStatus.DRAINING)
        if isinstance(request, ScaleOutRequest):
            self._expand(operation, request, deadline, bring_up)
        else:
            self._shrink(operation, request, deadline)

    def _cleanup_during_expansion(self, deadline: float) -> None:
        if self.needs_cleanup():
            self.retry_cleanup(deadline=min(deadline, time.monotonic() + 15))

    def _target_reached(self) -> bool:
        with self._condition:
            operation = self._active
            return operation is not None and (
                self._baseline_count + len(self._extra) + operation.staged_count >= operation.target
            )

    def poll_scale_out(self, deadline: float) -> None:
        if self.stopping():
            raise RuntimeError("GenRM scale-out stopped")
        self._cleanup_during_expansion(deadline)
        if self._target_reached():
            raise _TargetReached

    def _expand(
        self,
        operation: ScaleOperation,
        request: ScaleOutRequest,
        deadline: float,
        bring_up: Callable[[ElasticReplica, float], None],
    ) -> None:
        self._cleanup_during_expansion(deadline)
        with self._condition:
            count = max(0, operation.target - self._baseline_count - len(self._extra))
            request.num_replicas = count
            ranks = range(self._next_rank, self._next_rank + count)
            self._next_rank += count
        ready, rejected, failures = [], [], []
        surplus = None
        for rank in ranks:
            if self.stopping() or self._target_reached():
                break
            replica = ElasticReplica(rank)
            try:
                remaining(deadline)
                bring_up(replica, deadline)
            except _TargetReached:
                # The candidate may already own a placement group. Dispose of it
                # without treating recovery as a startup failure under rollback_all.
                surplus = replica
                break
            except Exception as exc:
                rejected.append(replica)
                if self.stopping():
                    break
                category = scale_utils.ScaleOutFailureCategory.ENGINE_INIT_FAILED
                if replica.pool is None and isinstance(exc, (TimeoutError, ray.exceptions.GetTimeoutError)):
                    category = scale_utils.ScaleOutFailureCategory.PROVISION_TIMEOUT
                failures.append(scale_utils.ScaleOutFailure(category))
                logger.exception("GenRM scale-out %s failed to start engine %s", request.request_id, rank)
                if not self._keep_partial or time.monotonic() >= deadline:
                    break
            else:
                ready.append(replica)
                operation.staged_count = len(ready)

        # Earlier replicas can be reclaimed while a later one waits for GPUs.
        # Recheck privately staged replicas before any of them enter routing.
        if not self.stopping():
            verified = []
            for replica in ready:
                if not replica.pool.eviction_requested(require_response=True):
                    verified.append(replica)
                    continue
                rejected.append(replica)
                failures.append(scale_utils.ScaleOutFailure(scale_utils.ScaleOutFailureCategory.HEALTH_CHECK_FAILED))
            ready = verified

        rollback = False
        with self._condition:
            cancelling = request.status == ScaleOutStatus.REMOVING
            request.failed_engines = [f"engine_{replica.rank}" for replica in rejected]
            if cancelling or self._closed or (rejected and not self._keep_partial):
                rejected.extend(ready)
                ready.clear()
            # A recovery can finish while allocation polls for free GPUs.
            # Prefer the restored replica to a redundant new one.
            capacity = max(0, operation.target - self._baseline_count - len(self._extra))
            if surplus is not None:
                rejected.append(surplus)
            rejected.extend(ready[capacity:])
            ready = ready[:capacity]
            self._retiring.update((replica.rank, replica) for replica in rejected)
            if cancelling:
                operation.cancel_cleanup = {replica.rank for replica in rejected}
            else:
                # Publish and mark terminal while holding the same lock as cancel.
                if ready:
                    self._recovery_limit = operation.target
                self._extra.update((replica.rank, replica) for replica in ready)
                request.engine_ids = [f"engine_{replica.rank}" for replica in ready]
                request.failure_categories = scale_utils._scale_out_failure_categories(failures)
                error = scale_utils._aggregate_scale_out_reasons(failures)
                if self._closed:
                    status, error = ScaleOutStatus.FAILED, "GenRM is shutting down"
                elif self._baseline_count + len(self._extra) >= operation.target:
                    status = ScaleOutStatus.ACTIVE
                elif ready:
                    status = ScaleOutStatus.PARTIAL
                    error = error or "A GenRM replica was evicted during the operation"
                else:
                    status = ScaleOutStatus.FAILED
                rollback = status == ScaleOutStatus.FAILED and bool(rejected)
                if rollback:
                    request.update_status(ScaleOutStatus.REMOVING, error)
                else:
                    self._complete(operation, status, error)
        if rejected or cancelling:
            self.retry_cleanup()
        if rollback:
            with self._condition:
                self._complete(operation, ScaleOutStatus.FAILED)

    def _shrink(self, operation: ScaleOperation, request: ScaleInRequest, deadline: float) -> None:
        timed_out = False
        with self._condition:
            # URL targets stay tied to their original replica IDs even if a port
            # is reused. A numerical target uses the current live count.
            ranks = operation.selected
            if request.num_replicas:
                ranks = self._select_scale_in(operation.target, (), force=request.force)
            selected = {}
            for rank in ranks:
                replica = self._extra.pop(rank, None) or self._retiring.get(rank)
                if replica is not None:
                    replica.uncertain_ids.clear()
                    selected[rank] = self._retiring[rank] = replica
            request.selected_engines = [f"engine_{rank}" for rank in ranks]
            if request.force:
                self._force_retirement(selected)
            else:
                timed_out = not self._condition.wait_for(
                    lambda: self._closed or selected.keys().isdisjoint(self._leases.values()),
                    timeout=max(0, deadline - time.monotonic()),
                )
                if self._closed:
                    # The shutdown operation owns the remaining replicas.
                    request.failed_engines = request.selected_engines.copy()
                    self._complete(operation, ScaleInStatus.FAILED, "GenRM is shutting down")
                    return
            if not timed_out:
                if request.num_replicas:
                    self._recovery_limit = operation.target
                request.update_status(ScaleInStatus.REMOVING)

        if timed_out:
            # An eviction can arrive between monitor polls while the route is withdrawn.
            self._fence_evictions(selected.values(), require_response=True)
            with self._condition:
                for rank, replica in selected.items():
                    if not self._closed and not replica.needs_fence:
                        self._extra[rank] = self._retiring.pop(rank)
                request.failed_engines = request.selected_engines.copy()
                self._complete(operation, ScaleInStatus.FAILED, "GenRM requests did not drain before timeout")
            return

        removed, failed = [], []
        for rank, replica in selected.items():
            try:
                self._retire(replica, deadline)
            except Exception:
                logger.exception("GenRM scale-in %s failed to remove engine %s", request.request_id, rank)
                failed.append(f"engine_{rank}")
            else:
                removed.append(f"engine_{rank}")
        with self._condition:
            request.removed_engines = removed
            request.failed_engines = failed
            status = ScaleInStatus.FAILED if failed else ScaleInStatus.COMPLETED
            self._complete(operation, status, f"{len(failed)} GenRM replicas could not be removed" if failed else "")

    def _force_retirement(self, replicas: dict[int, ElasticReplica]) -> None:
        for replica in replicas.values():
            replica.force = True
        self._interrupted.update(rid for rid, rank in self._leases.items() if rank in replicas)

    def _retire(self, replica: ElasticReplica, deadline: float) -> None:
        if replica.pool is not None:
            replica.pool.retire_elastic(
                deadline, drain=replica.endpoint is not None, fence=replica.needs_fence, force=replica.force
            )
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
            return any(replica.force or rank not in occupied for rank, replica in self._retiring.items())

    def _can_restore(self, replica: ElasticReplica) -> bool:
        # Called under the routing lock, before and after the backend RPC.
        if self._closed or replica.force or self._retiring.get(replica.rank) is not replica:
            return False
        if self._active is not None and self._active.direction == "in" and replica.rank in self._active.selected:
            return False
        return self._baseline_count + len(self._extra) < self._recovery_limit

    def _recover(self, replica: ElasticReplica, deadline: float) -> bool:
        # The scale lane serializes lifecycle work. Routing and shutdown may
        # still run concurrently, so never hold the routing lock across RPCs.
        with self._condition:
            if not replica.uncertain_ids or not self._can_restore(replica):
                return False
            request_ids = sorted(replica.uncertain_ids)
            replica.uncertain_ids.clear()
        recovered = False
        try:
            recovered = replica.pool.recover_elastic(request_ids, min(deadline, time.monotonic() + 15))
        except Exception:
            logger.warning("GenRM recovery failed rank=%s", replica.rank, exc_info=True)
        with self._condition:
            if recovered is True and self._can_restore(replica):
                replica.needs_fence = False
                self._extra[replica.rank] = self._retiring.pop(replica.rank)
                logger.info(
                    "GenRM restored rank=%s endpoint=%s sealed_rids=%s", replica.rank, replica.endpoint, request_ids
                )
                return True
        logger.warning("GenRM retiring rank=%s after unresolved rids=%s", replica.rank, request_ids)
        return False

    def retry_cleanup(self, *, deadline: float | None = None) -> None:
        with self._condition:
            occupied = set(self._leases.values())
            replicas = [replica for rank, replica in self._retiring.items() if replica.force or rank not in occupied]
        for replica in replicas:
            cleanup_deadline = time.monotonic() + 45 if deadline is None else deadline
            if cleanup_deadline <= time.monotonic():
                break
            if self._recover(replica, cleanup_deadline):
                continue
            try:
                self._retire(replica, cleanup_deadline)
            except Exception:
                log = logger.warning if deadline is None else logger.debug
                log("GenRM replica %s still owns resources after retirement", replica.rank, exc_info=True)
        with self._condition:
            operation = self._active
            if (
                operation is not None
                and operation.cancel_cleanup is not None
                and operation.cancel_cleanup.isdisjoint(self._retiring)
            ):
                self._complete(operation, ScaleOutStatus.CANCELLED)

    def fence_evicted_replicas(self) -> None:
        with self._condition:
            replicas = [*self._extra.values(), *self._retiring.values()]
        self._fence_evictions(replicas)

    def _fence_evictions(self, replicas: Iterable[ElasticReplica], *, require_response: bool = False) -> None:
        for replica in replicas:
            pool = replica.pool
            if replica.endpoint is None or replica.needs_fence or pool is None:
                continue
            if not pool.eviction_requested(require_response=require_response):
                continue
            with self._condition:
                if self._extra.get(replica.rank) is replica:
                    del self._extra[replica.rank]
                    self._retiring[replica.rank] = replica
                if self._retiring.get(replica.rank) is replica:
                    replica.needs_fence = True

    def close(self, timeout: float = 60, *, force: bool = False) -> None:
        deadline = time.monotonic() + timeout
        with self._condition:
            self._closed = True
            self._retiring.update(self._extra)
            self._extra.clear()
            if force:
                self._force_retirement(self._retiring)
            elif not self._condition.wait_for(
                lambda: all(
                    replica.force or rank not in self._leases.values() for rank, replica in self._retiring.items()
                ),
                timeout=max(0, deadline - time.monotonic()),
            ):
                raise TimeoutError("GenRM still has requests in flight during shutdown")
            replicas = list(self._retiring.values())
        for replica in replicas:
            self._retire(replica, deadline)
