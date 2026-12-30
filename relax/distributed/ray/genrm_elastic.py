# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Placement, admission and lifecycle for the extra replicas of one GenRM."""

import time
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from threading import Condition, Lock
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
from relax.utils.http_utils import _wrap_ipv6
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
MAX_CONCURRENT_STARTUPS = 2
_HISTORY_SIZE = 128
# Leave 15s of the normal 45s cleanup window for retirement if recovery fails.
_RECOVERY_TIMEOUT_S = 30.0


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
    startup_timeout_secs: float | None = None
    startup_slot: int = 0
    instance_id: str = field(default_factory=lambda: uuid4().hex)


@dataclass
class ScaleOperation:
    request: ScaleOutRequest | ScaleInRequest
    target: int
    selected: tuple[int, ...] = ()
    started_at: float = field(default_factory=time.monotonic)
    cancel_cleanup: set[int] | None = None
    staged_count: int = 0
    published: set[int] = field(default_factory=set)
    abort_startup: bool = False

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
        self._cleanup_lock = Lock()
        self._has_local_baseline = baseline_count > 0
        self._baseline = baseline
        self._baseline_ids: dict[int, str] = {}
        self._offloaded_baseline = False
        self._extra: dict[int, ElasticReplica] = {}
        self._retiring: dict[int, ElasticReplica] = {}
        self._leases: dict[str, int] = {}
        self._inflight: Counter[int] = Counter()
        self._interrupted: set[str] = set()
        self._cursor = 0
        # Rebuilt baselines reclaim their original ranks even after a degraded onload.
        self._next_rank = baseline_count
        self._recovery_limit = baseline_count
        self._operations: dict[str, ScaleOperation] = {}
        self._active: ScaleOperation | None = None
        self._closed = False
        self._keep_partial = keep_partial

    @property
    def _baseline_count(self) -> int:
        return len(self._baseline)

    def publish_baseline(
        self,
        endpoints: dict[int, tuple[str, int]],
        *,
        offloaded: bool = False,
        instance_ids: dict[int, str] | None = None,
    ) -> None:
        with self._condition:
            self._baseline = endpoints
            self._baseline_ids = instance_ids or {}
            self._offloaded_baseline = offloaded

    def _published(self) -> dict[int, tuple[str, int]]:
        baseline = {} if self._offloaded_baseline else self._baseline
        return baseline | {rank: replica.endpoint for rank, replica in self._extra.items()}

    def admit(self, request_id: str, *, with_rank: bool = False) -> tuple[str, int] | tuple[str, int, int] | None:
        with self._condition:
            endpoints = self._published()
            if self._closed or not endpoints:
                return None
            if request_id in self._leases:
                raise ValueError("GenRM request id is already in use")
            # Count admitted requests, including those queued at the backend.
            # Break ties in rank order, wrapping past the last selected rank.
            rank = min(endpoints, key=lambda r: (self._inflight[r], r < self._cursor, r))
            self._cursor = rank + 1
            self._leases[request_id] = rank
            self._inflight[rank] += 1
            logger.debug("GenRM admitted rid=%s rank=%s endpoint=%s", request_id, rank, endpoints[rank])
            return (*endpoints[rank], rank) if with_rank else endpoints[rank]

    def finish(self, request_id: str, *, uncertain: bool = False) -> bool:
        with self._condition:
            rank = self._leases.pop(request_id, None)
            if rank is not None:
                self._inflight[rank] -= 1
                if not self._inflight[rank]:
                    del self._inflight[rank]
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
            current = self._baseline_count + len(self._extra)
            return {
                "engines": [
                    {
                        "rank": rank,
                        "engine_id": f"engine_{rank}",
                        "instance_id": self._extra[rank].instance_id
                        if rank in self._extra
                        else self._baseline_ids.get(rank),
                        "url": f"http://{_wrap_ipv6(host)}:{port}",
                        "status": "active",
                        "elastic": rank in self._extra,
                        "inflight": self._inflight[rank],
                    }
                    for rank, (host, port) in endpoints.items()
                ],
                "current_replicas": current,
                "target_replicas": self._active.target if self._active else current,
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
            address: rank
            for rank, replica in replicas.items()
            if replica.endpoint is not None
            for address in (
                f"{replica.endpoint[0].strip('[]')}:{replica.endpoint[1]}",
                f"{_wrap_ipv6(replica.endpoint[0])}:{replica.endpoint[1]}",
            )
        }
        return tuple(dict.fromkeys(rank for address, rank in ranks_by_address.items() if address in addresses))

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
            if self._closed or not self._has_local_baseline:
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
                self._withdraw_published(operation)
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
        # Startup threads poll independently. Only one may recover or retire
        # a given backend, and the other must keep polling its own deadline.
        if self.needs_cleanup() and self._cleanup_lock.acquire(blocking=False):
            try:
                self.retry_cleanup(deadline=min(deadline, time.monotonic() + _RECOVERY_TIMEOUT_S))
            finally:
                self._cleanup_lock.release()

    def _target_reached(self) -> bool:
        with self._condition:
            operation = self._active
            return operation is not None and (
                operation.abort_startup
                or self._baseline_count + len(self._extra) + operation.staged_count >= operation.target
            )

    def poll_scale_out(self, deadline: float) -> None:
        if self.stopping():
            raise RuntimeError("GenRM scale-out stopped")
        self._cleanup_during_expansion(deadline)
        if self._target_reached():
            raise _TargetReached

    def _withdraw_published(self, operation: ScaleOperation) -> None:
        # Called under the routing lock. Existing leases still protect the GPU.
        for rank in operation.published:
            if rank in self._extra:
                self._retiring[rank] = self._extra.pop(rank)
            if rank in self._retiring:
                self._retiring[rank].uncertain_ids.clear()

    def _start_candidates(
        self,
        ranks: Iterator[int],
        deadline: float,
        timeout: float,
        bring_up: Callable[[ElasticReplica, float], None],
    ) -> Iterator[tuple[ElasticReplica, Future[None]]]:
        # Avoid speculative placements while a quarantined backend can still
        # satisfy the target. Otherwise allow two model loads to overlap.
        with self._condition:
            recovering = any(replica.uncertain_ids for replica in self._retiring.values())
        workers = 1 if recovering else MAX_CONCURRENT_STARTUPS

        def start(replica: ElasticReplica) -> None:
            remaining(deadline)
            bring_up(replica, deadline)

        pending: dict[Future[None], ElasticReplica] = {}
        slots = list(range(workers))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="genrm-start") as executor:
            while True:
                while slots and not self.stopping() and not self._target_reached() and time.monotonic() < deadline:
                    rank = next(ranks, None)
                    if rank is None:
                        break
                    replica = ElasticReplica(rank, startup_timeout_secs=timeout, startup_slot=slots.pop())
                    pending[executor.submit(start, replica)] = replica
                if not pending:
                    return
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    replica = pending.pop(future)
                    slots.append(replica.startup_slot)
                    yield replica, future

    def _release_failed_candidate(self, replica: ElasticReplica) -> None:
        # Unpublished candidates have no leases. Release their placement without
        # blocking publication of a healthy sibling. Join before final accounting.
        with self._cleanup_lock:
            if self._closed:
                return  # _expand hands all outstanding candidates to close().
            try:
                self._retire(replica, time.monotonic() + _RECOVERY_TIMEOUT_S)
            except Exception:
                # A sibling waiting for the same GPUs can retry on its next poll.
                with self._condition:
                    if replica.pool is not None or replica.pg is not None:
                        self._retiring[replica.rank] = replica
                logger.warning("GenRM rank=%s needs a cleanup retry", replica.rank, exc_info=True)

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
            ranks = iter(range(self._next_rank, self._next_rank + count))
            self._next_rank += count
        ready, rejected, failures, surplus = [], [], [], []
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="genrm-release") as cleanup:
            for replica, future in self._start_candidates(ranks, deadline, request.timeout_secs, bring_up):
                try:
                    future.result()
                except _TargetReached:
                    # Recovery or a sibling's rollback superseded this placement.
                    surplus.append(replica)
                    continue
                except Exception as exc:
                    if self.stopping():
                        surplus.append(replica)
                        continue
                    category = scale_utils.ScaleOutFailureCategory.ENGINE_INIT_FAILED
                    if replica.pool is None and isinstance(exc, (TimeoutError, ray.exceptions.GetTimeoutError)):
                        category = scale_utils.ScaleOutFailureCategory.PROVISION_TIMEOUT
                    logger.exception("GenRM scale-out %s failed to start engine %s", request.request_id, replica.rank)
                else:
                    if not self._keep_partial:
                        with self._condition:
                            ready.append(replica)
                            operation.staged_count = len(ready)
                        continue
                    if not replica.pool.eviction_requested(require_response=True):
                        with self._condition:
                            if self.stopping() or self._target_reached():
                                surplus.append(replica)
                            else:
                                operation.published.add(replica.rank)
                                self._extra[replica.rank] = replica
                                self._condition.notify_all()
                        continue
                    category = scale_utils.ScaleOutFailureCategory.HEALTH_CHECK_FAILED
                rejected.append(replica)
                failures.append(scale_utils.ScaleOutFailure(category))
                if self._keep_partial:
                    cleanup.submit(self._release_failed_candidate, replica)
                else:
                    with self._condition:
                        operation.abort_startup = True

        # A sibling can wait for placement long after the first engine starts.
        # Recheck staged engines, but never republish an already fenced rank.
        if self._keep_partial:
            with self._condition:
                ready = [self._extra[r] for r in operation.published if r in self._extra]
        verified = []
        for replica in sorted(ready, key=lambda r: r.rank):
            if self.stopping() or not replica.pool.eviction_requested(require_response=True):
                verified.append(replica)
            else:
                rejected.append(replica)
                failures.append(scale_utils.ScaleOutFailure(scale_utils.ScaleOutFailureCategory.HEALTH_CHECK_FAILED))

        rollback = False
        with self._condition:
            cancelling = request.status == ScaleOutStatus.REMOVING
            # Placed candidates may finish after the placement deadline. Any
            # ranks left over still count as timeouts unless recovery filled
            # their slots, or the batch was explicitly stopped.
            if not self.stopping() and not operation.abort_startup and time.monotonic() >= deadline:
                gap = operation.target - self._baseline_count - len(self._extra) - operation.staged_count
                for rank in ranks:
                    if gap <= 0:
                        break
                    rejected.append(ElasticReplica(rank))
                    failures.append(scale_utils.ScaleOutFailure(scale_utils.ScaleOutFailureCategory.PROVISION_TIMEOUT))
                    gap -= 1
            request.failed_engines = [f"engine_{rank}" for rank in sorted(r.rank for r in rejected)]
            rejected.extend(surplus)
            if self._keep_partial:
                for replica in rejected:
                    # An uncertain sibling can move a published replica into
                    # retirement while its final health check is in progress.
                    if self._extra.pop(replica.rank, None) is replica or self._retiring.get(replica.rank) is replica:
                        self._interrupt_leases({replica.rank})
                    replica.uncertain_ids.clear()
                if cancelling or self._closed:
                    self._withdraw_published(operation)
                ready = [r for r in verified if r.rank in self._extra]
            else:
                capacity = max(0, operation.target - self._baseline_count - len(self._extra))
                if cancelling or self._closed or failures:
                    capacity = 0
                rejected.extend(verified[capacity:])
                ready = verified[:capacity]
                self._extra.update((replica.rank, replica) for replica in ready)
            # Keep early failures in the receipt without retiring them twice.
            self._retiring.update((r.rank, r) for r in rejected if r.pool is not None or r.pg is not None)
            if cancelling:
                operation.cancel_cleanup = operation.published | {replica.rank for replica in rejected}
            else:
                # A published replica with a sibling lease may still be draining.
                # Preserve its recovery budget without listing it as routable.
                recovering = any(
                    replica.uncertain_ids and not replica.force
                    for rank in operation.published
                    if (replica := self._retiring.get(rank)) is not None
                )
                if ready or recovering:
                    self._recovery_limit = operation.target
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
                rollback = status == ScaleOutStatus.FAILED and bool(rejected) and not recovering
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
        graceful_target = request.num_replicas > 0 and not request.force
        for rank, replica in selected.items():
            # A baseline can disappear during drain or while retiring an earlier sibling.
            # Probe outside the routing lock, then recheck the target before restoring.
            if graceful_target and not self._target_reached():
                self._fence_evictions([replica], require_response=True)
                with self._condition:
                    if not self._closed and not replica.needs_fence and not self._target_reached():
                        self._extra[rank] = self._retiring.pop(rank)
                        request.selected_engines = [e for e in request.selected_engines if e != f"engine_{rank}"]
                        continue
            try:
                self._retire(replica, deadline)
            except InterruptedError:
                # Leave the replica and placement in _retiring for close().
                failed.append(f"engine_{rank}")
            except Exception:
                logger.exception("GenRM scale-in %s failed to remove engine %s", request.request_id, rank)
                failed.append(f"engine_{rank}")
            else:
                removed.append(f"engine_{rank}")
        with self._condition:
            request.removed_engines = removed
            request.failed_engines = failed
            if failed:
                self._complete(operation, ScaleInStatus.FAILED, f"{len(failed)} GenRM replicas could not be removed")
            elif graceful_target and not self._target_reached():
                self._complete(operation, ScaleInStatus.FAILED, "GenRM capacity fell below target during scale-in")
            else:
                self._complete(operation, ScaleInStatus.COMPLETED)

    def _force_retirement(self, replicas: dict[int, ElasticReplica]) -> None:
        for replica in replicas.values():
            replica.force = True
        self._interrupt_leases(set(replicas))

    def _interrupt_leases(self, ranks: set[int]) -> None:
        # Preserve the lease until the caller observes the interrupt and finishes.
        self._interrupted.update(rid for rid, rank in self._leases.items() if rank in ranks)

    def _check_shutdown(self) -> None:
        if self._closed:
            raise InterruptedError("GenRM shutdown will finish retiring this replica")

    def _retire(self, replica: ElasticReplica, deadline: float, *, closing: bool = False) -> None:
        if not closing:
            self._check_shutdown()
        if replica.pool is not None:
            replica.pool.retire_elastic(
                deadline,
                drain=replica.endpoint is not None,
                fence=replica.needs_fence,
                force=replica.force,
                poll=None if closing else self._check_shutdown,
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
        limit = self._recovery_limit
        if self._active is not None and replica.rank in self._active.published:
            if self.stopping():
                return False
            limit = self._active.target
        return self._baseline_count + len(self._extra) < limit

    def _recover(self, replica: ElasticReplica, deadline: float) -> bool:
        # The scale lane serializes lifecycle work. Routing and shutdown may
        # still run concurrently, so never hold the routing lock across RPCs.
        with self._condition:
            if not replica.uncertain_ids or not self._can_restore(replica):
                return False
            request_ids = sorted(replica.uncertain_ids)
            replica.uncertain_ids.clear()
        recovery_deadline = min(deadline, time.monotonic() + _RECOVERY_TIMEOUT_S)
        recovered = False
        try:
            recovered = replica.pool.recover_elastic(request_ids, recovery_deadline)
        except Exception:
            logger.warning("GenRM recovery failed rank=%s", replica.rank, exc_info=True)
        with self._condition:
            if recovered is True and time.monotonic() < recovery_deadline and self._can_restore(replica):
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
            if self._closed or cleanup_deadline <= time.monotonic():
                break
            if self._recover(replica, cleanup_deadline):
                continue
            if self._closed:
                break  # The shutdown lane owns the remaining parallel drains.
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
            if replica.endpoint is None or (replica.needs_fence and not replica.uncertain_ids) or pool is None:
                continue
            if not pool.eviction_requested(require_response=require_response):
                continue
            with self._condition:
                if self._extra.get(replica.rank) is replica:
                    del self._extra[replica.rank]
                    self._retiring[replica.rank] = replica
                if self._retiring.get(replica.rank) is replica:
                    replica.needs_fence = True
                    replica.uncertain_ids.clear()
                    self._interrupt_leases({replica.rank})

    def close(self, timeout: float = 60, *, force: bool = False) -> None:
        deadline = time.monotonic() + timeout
        with self._condition:
            self._closed = True
            self._retiring.update(self._extra)
            self._extra.clear()
            if force:
                self._force_retirement(self._retiring)
            replicas = list(self._retiring.values())
        if not replicas:
            return

        def retire(replica):
            with self._condition:
                if not self._condition.wait_for(
                    lambda: replica.force or replica.rank not in self._leases.values(),
                    timeout=max(0, deadline - time.monotonic()),
                ):
                    raise TimeoutError(f"GenRM rank={replica.rank} still has requests in flight during shutdown")
            self._retire(replica, deadline, closing=True)

        # Submit all drains before waiting. A stalled engine must not consume a sibling's deadline.
        with ThreadPoolExecutor(max_workers=len(replicas), thread_name_prefix="genrm-close") as executor:
            futures = [executor.submit(retire, replica) for replica in replicas]
        for future in futures:
            future.result()
