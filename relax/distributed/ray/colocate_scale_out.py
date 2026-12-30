# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Lifecycle of unpublished synchronous colocate rollout replicas."""

import asyncio
import dataclasses
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import ray

from relax.utils.logging_utils import get_logger
from relax.utils.scale_utils import ScaleOutFailure, ScaleOutFailureCategory, is_sync_colocate

from .rollout_scale_types import EngineFinalizeResult, EngineGroupLifecycle, ScaleOutRequest, ScaleOutStatus


if TYPE_CHECKING:
    from .rollout import EngineGroup, RolloutServer

logger = get_logger(__name__)


_COLOCATE_SHUTDOWN_RESERVE = 8.0  # Confirm engine exit and abort the sender.


def scale_out_config_error(args: Any) -> str | None:
    """Static restrictions shared by the training sender and rollout admission."""
    if getattr(args, "inference_recovery", False):
        return "Component recovery uses the engine pool allocated at startup; scale-out is unavailable."
    if getattr(args, "_genrm_rollout_state_name", None):
        # A late engine could miss a publication and serve an older policy.
        return "Scale-out is unavailable with --genrm-backend rollout."
    if not is_sync_colocate(args):
        return None

    from relax.engine.sft.runtime import is_offline_mode

    if getattr(args, "rollout_external", False):
        return "Colocate scale-out requires Ray-native engines"
    if is_offline_mode(args) or getattr(args, "debug_rollout_only", False):
        return "Colocate scale-out requires a training Actor"
    if getattr(args, "train_backend", "megatron") != "megatron":
        return "Colocate scale-out requires Megatron and SGLang"
    for flag in (
        "colocate_expert_weight_routing",
        "lora_adapter_mode",
        "use_fault_tolerance",
        "use_direct_gpu_weight_sync",
    ):
        if getattr(args, flag, False):
            return f"Colocate scale-out is incompatible with --{flag.replace('_', '-')}"
    return None


@dataclasses.dataclass
class _ColocateCandidate:
    request: ScaleOutRequest
    group: "EngineGroup"
    deadline: float
    claimed: bool = False
    prechecking: bool = False
    pending_probe_refs: tuple[ray.ObjectRef, ...] | None = None  # None until the sender returns
    probe_cleanup: asyncio.Task | None = None
    failure: ScaleOutFailure | None = None
    result: EngineFinalizeResult | None = None

    def eligible(self) -> bool:
        return self.failure is None and not self.request.is_terminal() and time.monotonic() < self.deadline


class ColocateScaleOut:
    """Own candidates and FULL state inside the existing Ray Manager."""

    def __init__(
        self, args: Any, lock: Any, weight_updating: Callable[[], bool], set_weight_updating: Callable[[bool], bool]
    ) -> None:
        self.args = args
        self.lock = lock
        self.weight_updating = weight_updating
        self.set_weight_updating = set_weight_updating
        self.candidates: dict[int, _ColocateCandidate] = {}
        self.active_requests: set[str] = set()
        self.source = None
        self.remote_group: tuple[str, tuple[str, ...]] | None = None
        self.retiring: str | None = None
        self._probe_wait_since: float | None = None
        self.dispose_deadline: float | None = None
        self.failure: ScaleOutFailureCategory | None = None
        self.shutdown_pgs: set[ray.PlacementGroupID] = set()
        self.retained_pgs: set[ray.PlacementGroupID] = set()
        self.rollbacks: dict[ray.PlacementGroupID, tuple[EngineGroup, asyncio.Task]] = {}
        self.pending_pgs: dict[ray.PlacementGroupID, Any] = {}
        self.initializing_pgs: set[ray.PlacementGroupID] = set()

    @property
    def disposing(self) -> bool:
        return self.dispose_deadline is not None

    def create_pending_pg(self, bundles: list[dict[str, int]]) -> Any:
        with self.lock:
            if self.disposing:
                raise RuntimeError("Colocate scale-out is shutting down")
            pg = ray.util.placement_group(bundles, strategy="PACK")
            self.pending_pgs[pg.id] = pg
            return pg

    def begin_replica(self, pg_id: ray.PlacementGroupID) -> bool:
        with self.lock:
            if self.disposing:
                return False
            self.initializing_pgs.add(pg_id)
            self.pending_pgs.pop(pg_id, None)
            return True

    def dispose(self, dispose_deadline: float, servers: dict, shutdown_all_engines: Callable) -> None:
        release = {}
        with self.lock:
            self.dispose_deadline = dispose_deadline
            # These PGs have no engine or outstanding GPU transfer.
            for pg in list(self.pending_pgs.values()):
                try:
                    self.submit_pg_removal(pg, self.shutdown_pgs)
                except (ray.exceptions.RayError, RuntimeError):
                    release[pg.id] = pg
                    logger.exception("[Colocate FULL] Will retry removing pending PG %s", pg.id)
        while True:
            with self.lock:
                busy = self.weight_updating() or any(
                    candidate.prechecking and candidate.pending_probe_refs is None
                    for candidate in self.candidates.values()
                )
                # Leave time to stop receivers even if the sender never reports back.
                if busy and not self.failure and time.monotonic() >= dispose_deadline - _COLOCATE_SHUTDOWN_RESERVE:
                    if self.weight_updating():
                        self.fail_full(self.remote_group[0] if self.remote_group else None)
                    else:
                        self.failure = ScaleOutFailureCategory.NCCL_PRECHECK_FAIL
                failed = self.failure
                if failed or not busy:
                    elastic_groups = [
                        group for srv in servers.values() for group in srv.engine_groups if group.is_scaled_out
                    ]
                    pending_groups = [
                        candidate.group
                        for candidate in self.candidates.values()
                        if candidate.result is None or candidate.prechecking
                    ]
                    pending_groups.extend(
                        group for pg_id, (group, _) in self.rollbacks.items() if pg_id in self.retained_pgs
                    )
                    # The request may wake while the shutdown RPCs are still running.
                    # Take ownership before dropping the lifecycle lock.
                    self.retained_pgs.update(group.pg[0].id for group in pending_groups)
                    current = self.remote_group
                    source = self.source
                    break
            time.sleep(0.2)
        if not failed and current is not None:
            try:
                ray.get(
                    source.disconnect_colocate_weight_group.options(concurrency_group="colocate_control").remote(
                        current[0]
                    ),
                    timeout=max(0.0, dispose_deadline - time.monotonic() - _COLOCATE_SHUTDOWN_RESERVE),
                )
            except Exception:
                self.fail_full(current[0])
                failed = True
                logger.exception("[Colocate FULL] Group retirement failed during shutdown")
        sender_error = None
        if failed:
            # Stop the receiver process trees before releasing their PGs.
            # A failed or partially created group cannot be retired by a
            # normal group-destroy RPC to a receiver waiting in NCCL.
            try:
                unconfirmed = shutdown_all_engines(
                    timeout=max(0.0, dispose_deadline - time.monotonic() - 3),
                    extra_groups=pending_groups,
                    confirm_exit=True,
                )
            finally:
                if current is not None:
                    try:
                        ray.get(
                            source.abort_colocate_weight_group.options(concurrency_group="colocate_control").remote(
                                current[0]
                            ),
                            timeout=2,
                        )
                    except Exception as error:
                        sender_error = error
                        logger.exception("[Colocate FULL] Failed to abort the sender's group during shutdown")
        else:
            unconfirmed = shutdown_all_engines(
                timeout=min(15.0, max(0.0, dispose_deadline - time.monotonic())),
                extra_groups=pending_groups,
                confirm_dynamic=bool(elastic_groups or pending_groups),
            )
        with self.lock:
            # A late rollback reply can release the PG while disposal retries it.
            unconfirmed.difference_update(self.shutdown_pgs)
            self.retained_pgs.update(unconfirmed - {None})
            unconfirmed_probes = {
                id(candidate.group)
                for candidate in self.candidates.values()
                if candidate.prechecking and candidate.pending_probe_refs != ()
            }
            for group in [*elastic_groups, *pending_groups]:
                pg = group.pg[0]
                if pg.id in unconfirmed:
                    continue
                if id(group) in unconfirmed_probes:
                    # A late probe acknowledgement still owns this PG.
                    self.retained_pgs.discard(pg.id)
                else:
                    release[pg.id] = pg
            if failed:
                self.set_weight_updating(False)

        # Reconcile every independent PG before reporting any shutdown errors.
        # Requests may hand off additional rollbacks after the first snapshot.
        while True:
            with self.lock:
                for pg_id, pg in list(release.items()):
                    try:
                        self.submit_pg_removal(pg, self.shutdown_pgs, exit_confirmed=True)
                    except (ray.exceptions.RayError, RuntimeError) as error:
                        logger.warning("[ScaleOut] Retrying removal of PG %s (%s)", pg_id, type(error).__name__)
                        continue
                    del release[pg_id]
                retry = [
                    g
                    for pg_id, (g, _) in self.rollbacks.items()
                    if pg_id in self.retained_pgs and pg_id not in unconfirmed and pg_id not in release
                ]
                if not retry and not release and not self.initializing_pgs:
                    break
                if time.monotonic() >= dispose_deadline:
                    raise RuntimeError("Could not confirm cleanup of initializing colocate PGs")
            if not retry:
                time.sleep(0.2)
                continue
            unconfirmed.update(
                shutdown_all_engines(
                    timeout=max(0.0, dispose_deadline - time.monotonic()),
                    extra_groups=retry,
                    only_extra=True,
                    confirm_dynamic=True,
                )
            )
            for group in retry:
                pg = group.pg[0]
                if pg.id not in unconfirmed:
                    release[pg.id] = pg

        if sender_error is not None:
            raise RuntimeError("Could not confirm abort of the colocate FULL sender") from sender_error
        if unconfirmed - self.shutdown_pgs or self.retained_pgs:
            raise RuntimeError("Could not confirm exit of all colocate engines; affected PGs were retained")
        if self.failure is ScaleOutFailureCategory.NCCL_PRECHECK_FAIL:
            raise RuntimeError("Could not confirm exit of the colocate NCCL sender probe")
        if unconfirmed_probes:
            raise RuntimeError("Could not confirm that all colocate NCCL probes stopped; their PGs were retained")

    def acquire_full(
        self,
        source: Any,
        probe_result: tuple[int, bool, bool, tuple[ray.ObjectRef, ...]] | None,
        server: "RolloutServer",
        get_baseline: Callable,
        engine_lock: Any,
        ready_groups: set[int],
    ) -> tuple[dict | None, str | None]:
        """Claim one immutable set of receivers or report the old group to
        clear."""
        with self.lock:
            if probe_result is not None:
                rank_offset, success, sender_stopped, pending = probe_result
                candidate = self.candidates[rank_offset]
                candidate.pending_probe_refs = pending
                candidate.prechecking = bool(pending)
                if not success and candidate.failure is None:
                    candidate.failure = ScaleOutFailure(ScaleOutFailureCategory.NCCL_PRECHECK_FAIL)
                if not sender_stopped:
                    self.failure = ScaleOutFailureCategory.NCCL_PRECHECK_FAIL
                    raise RuntimeError("Could not confirm exit of the colocate NCCL sender probe")
            if self.disposing or self.failure or self.weight_updating():
                raise RuntimeError("Colocate FULL ownership is unavailable")
            groups = tuple(server.engine_groups)
            candidates = [
                candidate for candidate in self.candidates.values() if not candidate.claimed and candidate.eligible()
            ]
            shared = [group for group in groups if not group.is_scaled_out]
            dynamic = [group for group in groups if group.is_scaled_out]
            old = self.remote_group
            if old is not None and self.source != source:
                raise RuntimeError("Colocate FULL source changed while a remote group is connected")
            since = self._probe_wait_since
            self._probe_wait_since = None
            if self.retiring is not None:
                return None, self.retiring
            if any(group.lifecycle_status is EngineGroupLifecycle.DRAINING for group in dynamic):
                return None, old[0] if old else None
            # All published replicas must respond in one round, even if different replicas miss each probe.
            for group in dynamic:
                if id(group) in ready_groups:
                    continue
                now = time.monotonic()
                self._probe_wait_since = now if since is None else since
                waited = now - self._probe_wait_since
                if waited >= self.args.rollout_health_check_timeout:
                    raise TimeoutError(
                        f"Colocate FULL admission waited {waited:.1f}s for eviction probes, "
                        f"replica {group.rank_offset} did not respond"
                    )
                return None, None
            candidates = [c for c in candidates if id(c.group) in ready_groups]

            if getattr(self.args, "scale_weight_sync_precheck", True):
                for candidate in candidates:
                    if not candidate.prechecking and candidate.pending_probe_refs is None:
                        group = candidate.group
                        candidate.prechecking = True
                        gpu_count = min(group.num_gpus_per_engine, self.args.num_gpus_per_node)
                        remaining = candidate.deadline - time.monotonic()
                        return {
                            "precheck": (
                                group.rank_offset,
                                list(group.all_engines),
                                gpu_count,
                                time.time() + remaining,
                            )
                        }, None
                candidates = [candidate for candidate in candidates if candidate.pending_probe_refs == ()]

            receivers = []
            for group in [*shared, *dynamic, *(candidate.group for candidate in candidates)]:
                receivers.extend(
                    (engine, group.num_gpus_per_engine, group.gpu_offset + i * group.num_gpus_per_engine)
                    for i, engine in enumerate(group.engines)
                    if engine is not None
                )
            shared_count = sum(engine is not None for group in shared for engine in group.engines)
            remote_ids = tuple(engine._actor_id.hex() for engine, _, _ in receivers[shared_count:])
            if old is not None and old[1] != remote_ids:
                return None, old[0]
            if not remote_ids:
                # Keep the baseline snapshot and shutdown behavior before the first scale-out
                # and after the last independent receiver leaves.
                engines, engine_lock, num_new, counts, offsets = get_baseline()
                receivers = list(zip(engines, counts, offsets, strict=True))
                shared_count = len(engines)
            else:
                if old is None:
                    self.remote_group = (f"colocate-full-{uuid.uuid4().hex}", remote_ids)
                    logger.info("[Colocate FULL] New group %s: %s", self.remote_group[0], remote_ids)
                self.source = source
                self.set_weight_updating(True)
                for candidate in candidates:
                    candidate.claimed = True
                    candidate.request.update_status(ScaleOutStatus.WEIGHT_SYNCING)
                num_new = sum(group.num_new_engines for group in shared)
            return {
                "receivers": receivers,
                "shared_count": shared_count,
                "lock": engine_lock,
                "num_new_engines": num_new,
                "group_name": self.remote_group[0] if remote_ids else None,
            }, None

    def acknowledge_group_removed(self, group_name: str) -> None:
        with self.lock:
            if self.remote_group and self.remote_group[0] == group_name:
                self.remote_group = None
                self.retiring = None
                logger.info("[Colocate FULL] Removed group %s", group_name)

    def fail_full(self, group_name: str | None) -> None:
        with self.lock:
            current = self.remote_group
            if (current is not None and current[0] == group_name) or (current is None and self.weight_updating()):
                self.failure = ScaleOutFailureCategory.WEIGHT_SYNC_FAILED
                for candidate in self.candidates.values():
                    if candidate.claimed and candidate.result is None and candidate.failure is None:
                        candidate.failure = ScaleOutFailure(ScaleOutFailureCategory.WEIGHT_SYNC_FAILED)

    async def publish_full(
        self, version: int, synced_actor_ids: list[str], get_server: Callable, drain_engines: Callable
    ) -> str | None:
        """Publish claimed candidates and return the group to retire after a
        failed publication."""
        with self.lock:
            if not self.weight_updating() or self.failure:
                raise RuntimeError("No colocate FULL in progress")
            claimed = [
                candidate for candidate in self.candidates.values() if candidate.claimed and candidate.result is None
            ]
        synced = set(synced_actor_ids)
        rejected = False
        for candidate in claimed:
            group = candidate.group
            engines = group.engines
            attempted_registration = False
            category = ScaleOutFailureCategory.WEIGHT_SYNC_FAILED
            try:
                with self.lock:
                    eligible = candidate.eligible() and not self.disposing
                if eligible:
                    if not all(engine._actor_id.hex() in synced for engine in engines):
                        raise RuntimeError("Candidate was absent from the completed FULL")
                    versions = await self._wait_for_publication(
                        asyncio.gather(*(engine.get_weight_version.remote() for engine in engines)),
                        "Candidate weight version",
                        timeout=30,
                    )
                    if not all(str(value) == str(version) for value in versions):
                        raise RuntimeError("Candidate reported a different FULL version")
                    with self.lock:
                        eligible = candidate.eligible() and not self.disposing
                    if eligible:
                        category = ScaleOutFailureCategory.HEALTH_CHECK_FAILED
                        evictions = await self._wait_for_publication(
                            asyncio.gather(*(engine.is_evicted.remote() for engine in group.all_engines)),
                            "Candidate eviction status",
                            timeout=5,
                        )
                        with self.lock:
                            if any(evictions) and candidate.failure is None:
                                self.reject_evicted_candidate(group)
                            eligible = candidate.eligible() and not self.disposing
                if eligible:
                    category = ScaleOutFailureCategory.ROUTER_REGISTRATION_FAILED
                    attempted_registration = True
                    registered = await self._wait_for_publication(
                        asyncio.gather(*(engine.register_to_router.remote(confirm=True) for engine in engines)),
                        "Router registration",
                        timeout=35,
                    )
                    if not all(result is True for result in registered):
                        raise RuntimeError("Router rejected a candidate")
                    evictions = []
                    if not self.disposing:
                        category = ScaleOutFailureCategory.HEALTH_CHECK_FAILED
                        evictions = await self._wait_for_publication(
                            asyncio.gather(*(engine.is_evicted.remote() for engine in group.all_engines)),
                            "Candidate eviction status",
                            timeout=5,
                        )
                        category = ScaleOutFailureCategory.ROUTER_REGISTRATION_FAILED
                    with self.lock:
                        if any(evictions) and candidate.failure is None:
                            self.reject_evicted_candidate(group)
                        if candidate.eligible() and not self.disposing:
                            srv = get_server(candidate.request.model_name)
                            srv.engine_groups.append(group)
                            group.num_new_engines = 0
                            for record in group.engine_init_records.values():
                                record.pending_router_registration = False
                            candidate.request.weight_version = str(version)
                            candidate.result = EngineFinalizeResult(True, group=group)
                            logger.info(
                                "[Colocate FULL] Published replica %s at version %s", group.rank_offset, version
                            )
            except Exception:
                logger.exception("[Colocate FULL] Could not publish replica %s", group.rank_offset)
                with self.lock:
                    if self.failure:
                        raise
                    if candidate.failure is None:
                        candidate.failure = ScaleOutFailure(category)

            if candidate.result is not None:
                continue
            if attempted_registration:
                await self._rollback_registration(group, len(engines), drain_engines)
            rejected = True
            with self.lock:
                if candidate.failure is None:
                    candidate.failure = ScaleOutFailure(ScaleOutFailureCategory.PROVISION_TIMEOUT)

        with self.lock:
            return self.remote_group[0] if rejected else None

    async def _wait_for_publication(
        self, task: asyncio.Future, operation: str, *, timeout: float = float("inf")
    ) -> Any:
        deadline = time.monotonic() + timeout
        try:
            while not task.done():
                now = time.monotonic()
                dispose_deadline = self.dispose_deadline
                if dispose_deadline is not None and now >= dispose_deadline - _COLOCATE_SHUTDOWN_RESERVE:
                    # Canceling the local wait does not confirm the remote RPC stopped.
                    # Leave uncertain registration to the failed FULL shutdown path.
                    self.fail_full(self.remote_group[0])
                    raise TimeoutError(f"{operation} unconfirmed within the colocate shutdown budget")
                if now >= deadline:
                    raise TimeoutError(f"{operation} timed out")
                await asyncio.wait({task}, timeout=min(0.2, deadline - now))
            return task.result()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _rollback_registration(self, group: "EngineGroup", num_engines: int, drain_engines: Callable) -> None:
        # A failed registration response can leave a live Router entry.
        drain_time = getattr(self.args, "scale_in_drain_timeout", 30.0)
        _, failed = await self._wait_for_publication(
            asyncio.create_task(
                drain_engines(
                    [(group, idx) for idx in range(num_engines)],
                    timeout=drain_time,
                    force=True,
                    allow_already_absent=True,
                )
            ),
            "Router removal",
        )
        if failed:
            raise RuntimeError("Could not confirm removal of a rejected colocate candidate")

        await self.drain_after_removal(group, drain_time)

    @staticmethod
    def eviction_budget(deadline: float, timeout: float) -> float:
        return min(timeout, max(0.0, deadline - time.monotonic() - _COLOCATE_SHUTDOWN_RESERVE))

    async def drain_after_removal(self, group: "EngineGroup", drain_time: float) -> None:
        # One independent PG owns one replica. A signal may arrive during a normal drain.
        deadline = time.monotonic() + drain_time
        while not self.disposing and (remaining := deadline - time.monotonic()) > 0:
            if group.eviction_deadline is not None:
                budget = self.eviction_budget(group.eviction_deadline, remaining)
                if budget > 0 and (engine := group.engines[0]) is not None:
                    try:
                        await asyncio.wait_for(engine.flush_cache.remote(timeout_s=budget), timeout=budget)
                    except Exception as exc:
                        logger.warning("[Eviction] Drain failed, proceeding to shutdown: %s", exc)
                return
            await asyncio.sleep(min(0.2, remaining))

    def release_full(self) -> None:
        with self.lock:
            if self.failure:
                raise RuntimeError("Cannot release a failed colocate FULL before shutdown")
            rejected = [
                candidate for candidate in self.candidates.values() if candidate.claimed and candidate.result is None
            ]
            if rejected and self.remote_group is not None:
                raise RuntimeError("Cannot release rejected members before disconnecting their group")
            for candidate in rejected:
                candidate.result = EngineFinalizeResult(False, reason=candidate.failure)
            self.set_weight_updating(False)
            for candidate in self.candidates.values():
                if not candidate.claimed and candidate.eligible():
                    candidate.request.update_status(ScaleOutStatus.WAITING_FOR_WEIGHT_SYNC)

    async def wait_for_full(
        self, request: ScaleOutRequest, group: "EngineGroup", rollback_engines: Callable
    ) -> EngineFinalizeResult:
        remaining = request.timeout_secs - (time.time() - request.created_at)
        candidate = _ColocateCandidate(request, group, time.monotonic() + remaining)
        key = group.rank_offset
        with self.lock:
            if self.disposing or self.failure or not candidate.eligible():
                return EngineFinalizeResult(False, reason=ScaleOutFailure(ScaleOutFailureCategory.PROVISION_TIMEOUT))
            self.candidates[key] = candidate
            if group.pg is not None:
                self.initializing_pgs.discard(group.pg[0].id)
            syncing = any(
                other.request is request and other.claimed and other.result is None
                for other in self.candidates.values()
            )
            if not syncing:
                request.update_status(ScaleOutStatus.WAITING_FOR_WEIGHT_SYNC)
        logger.info("[Colocate FULL] Replica %s waiting in request %s", key, request.request_id)
        while True:
            with self.lock:
                result = candidate.result
                owned = candidate.prechecking or (candidate.claimed and self.weight_updating())
                if result is None and (self.disposing or not candidate.eligible()):
                    if candidate.failure is None:
                        category = (
                            ScaleOutFailureCategory.UNKNOWN
                            if self.disposing
                            else ScaleOutFailureCategory.PROVISION_TIMEOUT
                        )
                        candidate.failure = ScaleOutFailure(category)
                    if not owned:
                        result = EngineFinalizeResult(False, reason=candidate.failure)
                if result is not None and not owned:
                    if (
                        not result.success
                        and group.pg is not None
                        and request.request_id in self.active_requests
                        and not self.owns_pg_cleanup(group.pg[0].id)
                    ):
                        self.initializing_pgs.add(group.pg[0].id)
                    self.candidates.pop(key, None)
                    return result
                probe_refs = candidate.pending_probe_refs
            if probe_refs:
                candidate.probe_cleanup = asyncio.create_task(
                    self._finish_probe_cleanup(candidate, probe_refs, rollback_engines)
                )
                await asyncio.wait({candidate.probe_cleanup}, timeout=max(0, candidate.deadline - time.monotonic()))
                with self.lock:
                    if candidate.prechecking:
                        candidate.result = EngineFinalizeResult(False, reason=candidate.failure)
                        return candidate.result
            await asyncio.sleep(0.2)

    async def _finish_probe_cleanup(
        self, candidate: _ColocateCandidate, refs: tuple[ray.ObjectRef, ...], rollback_engines: Callable
    ) -> None:
        replies = await asyncio.gather(*refs, return_exceptions=True)
        if not all(isinstance(reply, dict) and reply.get("stopped", True) for reply in replies):
            logger.warning(
                "[Colocate FULL] Retaining PG for replica %s with unconfirmed probe exit", candidate.group.rank_offset
            )
            return
        with self.lock:
            candidate.pending_probe_refs = ()
            if candidate.result is None:
                candidate.prechecking = False
                return
        # The scale-out request has already handed this PG off to the waiter.
        group = candidate.group
        try:
            await rollback_engines(group)
            self.submit_pg_removal(group.pg[0], self.shutdown_pgs)
        except Exception:
            logger.exception("[Colocate FULL] Deferred cleanup failed for replica %s", group.rank_offset)
        else:
            with self.lock:
                self.candidates.pop(group.rank_offset, None)

    def _shutdown_replies(self, group: "EngineGroup") -> asyncio.Future:
        # init() may own the default actor thread. Independent receivers skip DCS.
        async def stop(engine):
            shutdown = engine.shutdown.options(concurrency_group="colocate_shutdown")
            try:
                await shutdown.remote(wait_for_exit=5.0, unregister=False)
            except ray.exceptions.RayActorError:
                raise
            except Exception:
                if self.disposing:
                    raise
                # A busy server tree can outlive the first five-second reap.
                await asyncio.wait_for(
                    shutdown.remote(wait_for_exit=5.0, unregister=False), timeout=_COLOCATE_SHUTDOWN_RESERVE
                )

        return asyncio.gather(*(stop(e) for e in group.all_engines if e is not None), return_exceptions=True)

    async def rollback_group(self, group: "EngineGroup") -> None:
        replies = self._shutdown_replies(group)
        done, _ = await asyncio.wait({replies}, timeout=_COLOCATE_SHUTDOWN_RESERVE)
        if done and not any(isinstance(reply, BaseException) for reply in replies.result()):
            return

        # Keep both the in-flight RPCs and the group for a final retry in dispose().
        pg = group.pg[0]
        with self.lock:
            self.retained_pgs.add(pg.id)
            self.initializing_pgs.discard(pg.id)
            self.rollbacks[pg.id] = (group, asyncio.create_task(self._finish_rollback(pg, replies)))
        logger.warning("[ScaleOut] Retaining PG %s until server exit is confirmed", pg.id)

    def retry_cancelled_rollbacks(self, pgs: list, discard_dead: Callable[["EngineGroup"], None]) -> None:
        # A sibling can fail before the request is cancelled. Keep the conflict
        # until its original exit RPCs settle and Ray confirms PG removal.
        async def retry(pg: Any, group: "EngineGroup", cleanup: asyncio.Task) -> None:
            if await cleanup:
                return
            while not self.disposing:
                discard_dead(group)
                if await self._finish_rollback(pg, self._shutdown_replies(group)):
                    return
                await asyncio.sleep(1.0)

        for pg in pgs:
            if pg.id in self.rollbacks:
                group, cleanup = self.rollbacks[pg.id]
                self.rollbacks[pg.id] = (group, asyncio.create_task(retry(pg, group, cleanup)))

    async def _finish_rollback(self, pg: Any, replies: asyncio.Future) -> bool:
        if any(isinstance(reply, BaseException) for reply in await replies):
            logger.error("[ScaleOut] Shutdown failed for PG %s; retaining placement", pg.id)
            return False
        with self.lock:
            if pg.id not in self.rollbacks:
                return True  # dispose already confirmed exit and removed this PG.
            self.retained_pgs.discard(pg.id)
            self.initializing_pgs.add(pg.id)
        await self._confirm_removals({pg.id: pg}, self.shutdown_pgs)
        with self.lock:
            self.rollbacks.pop(pg.id, None)
        return True

    async def disconnect_group_for_removal(self, engine_ids: set[str], timeout: float) -> None:
        with self.lock:
            current = self.remote_group
            if current is None or not engine_ids.intersection(current[1]):
                return
            name, source = current[0], self.source
            self.retiring = name
        # Admission can also retire this generation. Both paths wait for the same acknowledgment.
        ref = source.disconnect_colocate_weight_group.options(concurrency_group="colocate_control").remote(name)
        deadline = time.monotonic() + timeout
        while True:
            with self.lock:
                if self.remote_group != current:
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out disconnecting weight-update group {name}")
            if ray.wait([ref], timeout=0)[0]:
                await ref  # propagate immediate cleanup failure
            await asyncio.sleep(0.2)

    def owns_pg_cleanup(self, pg_id: ray.PlacementGroupID) -> bool:
        with self.lock:
            return (
                pg_id in self.retained_pgs
                or pg_id in self.rollbacks
                or pg_id in self.shutdown_pgs
                or any(
                    candidate.prechecking
                    and candidate.result is not None
                    and candidate.group.pg is not None
                    and candidate.group.pg[0].id == pg_id
                    for candidate in self.candidates.values()
                )
            )

    def pending_groups(self, model_name: str) -> list["EngineGroup"]:
        with self.lock:
            return [
                candidate.group
                for candidate in self.candidates.values()
                if candidate.request.model_name == model_name and candidate.result is None
                if candidate.claimed or candidate.eligible()
            ]

    def reject_evicted_candidate(self, group: "EngineGroup") -> bool:
        with self.lock:
            candidate = self.candidates.get(group.rank_offset)
            if candidate is None or candidate.group is not group or candidate.result is not None:
                return False
            candidate.failure = ScaleOutFailure(
                ScaleOutFailureCategory.ENGINE_INIT_FAILED, "replica evicted or stopped before publication"
            )
            return True

    def submit_pg_removal(
        self, pg: Any, submitted: set[ray.PlacementGroupID], *, exit_confirmed: bool = False
    ) -> None:
        with self.lock:
            if pg.id in self.retained_pgs and not exit_confirmed:
                return
            if pg.id not in submitted and pg.id not in self.shutdown_pgs:
                ray.util.remove_placement_group(pg)
            submitted.add(pg.id)
            if exit_confirmed:
                self.retained_pgs.discard(pg.id)
                self.rollbacks.pop(pg.id, None)
            if self.disposing:
                self.shutdown_pgs.add(pg.id)
            self.pending_pgs.pop(pg.id, None)

    async def confirm_unused_pgs(
        self, srv: "RolloutServer", pgs: list, removal_submitted: set[ray.PlacementGroupID]
    ) -> None:
        with self.lock:
            published = {group.pg[0].id for group in srv.engine_groups if group.pg is not None}
            remaining = {
                pg.id: pg
                for pg in pgs
                if pg.id not in published
                and pg.id not in self.retained_pgs
                and pg.id not in self.rollbacks
                and (pg.id in self.initializing_pgs or not self.owns_pg_cleanup(pg.id))
            }
        await self._confirm_removals(remaining, removal_submitted)

    async def _confirm_removals(self, remaining: dict, removal_submitted: set[ray.PlacementGroupID]) -> None:
        # Keep the scale-out request in charge until Ray confirms release.
        while remaining:
            retry_delay = 0.2
            for pg_id, pg in list(remaining.items()):
                try:
                    self.submit_pg_removal(pg, removal_submitted)
                    with self.lock:
                        if pg_id in self.retained_pgs:
                            del remaining[pg_id]
                            continue
                        confirm = not self.disposing or pg_id in self.initializing_pgs
                    if not confirm or ray.util.placement_group_table(pg).get("state") in (
                        None,
                        "REMOVED",
                    ):
                        with self.lock:
                            self.initializing_pgs.discard(pg_id)
                        del remaining[pg_id]
                except (ray.exceptions.RayError, RuntimeError) as error:
                    logger.warning("[ScaleOut] PG %s removal unconfirmed (%s)", pg_id, type(error).__name__)
                    retry_delay = 1.0
            with self.lock:
                if self.disposing:
                    # Keep reconciling request-owned PGs if dispose has already
                    # reported a timeout. Raw PGs were handled by dispose.
                    remaining = {pg_id: pg for pg_id, pg in remaining.items() if pg_id in self.initializing_pgs}
            if remaining:
                await asyncio.sleep(retry_delay)
