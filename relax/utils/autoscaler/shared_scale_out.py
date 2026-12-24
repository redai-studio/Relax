# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One job-owned placement group at a time, assigned only after it is ready."""

import asyncio
from argparse import Namespace
from typing import Any

import ray
from ray import serve

from relax.core.node_group_affinity import (
    get_genrm_scale_out_node_group,
    get_scale_out_node_group,
    with_control_plane_affinity,
)
from relax.utils.autoscaler.config import AutoscalerConfig
from relax.utils.autoscaler.scale_out_arbitration import Demand, choose, comparable_queues
from relax.utils.logging_utils import get_logger
from relax.utils.scale_utils import is_sync_colocate


logger = get_logger(__name__)


def start_shared_scale_out(args: Namespace, policies: dict[str, AutoscalerConfig]) -> Any:
    rollout = policies["autoscaler"]
    if not rollout.shared_genrm_policy:
        return None
    from relax.distributed.ray.placement_group import gpu_bundle

    name = f"autoscaler-genrm-{rollout.shared_genrm_policy}"
    genrm = policies[name]
    specs = args._genrm_instances_resolved
    if not is_sync_colocate(args) or args.rollout_external or genrm.genrm_model not in specs:
        raise ValueError("shared_scale_out requires synchronous colocate and a local GenRM model")
    width = (args.rollout_elastic_config or {}).get("num_gpus_per_engine", args.rollout_num_gpus_per_engine)
    node_group = get_scale_out_node_group(args)
    if (
        width > args.num_gpus_per_node
        or width != specs[genrm.genrm_model]["elastic_config"]["num_gpus_per_engine"]
        or node_group != get_genrm_scale_out_node_group(args)
    ):
        raise ValueError("shared_scale_out requires identical single-node elastic GPU bundles and worker groups")
    return (
        ray.remote(SharedScaleOut)
        .options(**with_control_plane_affinity(args, {"num_cpus": 0}))
        .remote(
            name,
            genrm.genrm_model,
            [gpu_bundle(node_group) for _ in range(width)],
            args.scale_out_timeout,
            max(rollout.evaluation_interval_secs, genrm.evaluation_interval_secs),
        )
    )


class SharedScaleOut:
    """Serialize PG creation and handoff without blocking policy updates while Ray schedules."""

    def __init__(self, name: str, model: str, bundles: list[dict], timeout: float, interval: float) -> None:
        self.apps = {"rollout": "autoscaler", "genrm": name}
        self.model = model
        self.bundles = bundles
        self.timeout = timeout
        self.bids: dict[str, Demand] = {}
        self.accepted_at: dict[str, float] = {}
        self.last: str | None = None
        self.task: asyncio.Task | None = None
        self.waiting = False
        self.stopped = asyncio.Event()
        self.interval = interval

    async def update(self, role: str, bid: Demand | None) -> None:
        if self.stopped.is_set():
            return
        if bid is None:
            self.bids.pop(role, None)
            if not self.bids and self.waiting:
                self.task.cancel()
            return
        # Both timestamps come from the same policy. A delayed pre-grant bid is already satisfied.
        if bid.since <= self.accepted_at.get(role, 0):
            return
        self.bids[role] = bid
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._allocate())

    async def stop(self) -> None:
        self.stopped.set()
        if self.task:
            if self.waiting:
                self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    async def _manager(self, role: str) -> Any:
        app = await asyncio.to_thread(serve.get_app_handle, role)
        if role == "rollout":
            return await app.get_rollout_manager.remote()
        return await app.get_genrm_manager.remote(self.model)

    async def _refresh(self, role: str) -> tuple[Any, Demand | None]:
        policy = await asyncio.to_thread(serve.get_app_handle, self.apps[role])
        return policy, await policy.refresh_scale_out.remote()

    async def _candidates(self) -> tuple[dict[str, Demand], dict[str, Any]]:
        for attempt in range(2):
            roles = list(self.bids)
            observations = await asyncio.gather(*(self._refresh(role) for role in roles), return_exceptions=True)
            fresh, policies = {}, {}
            missing = False
            for role, result in zip(roles, observations, strict=True):
                if isinstance(result, BaseException):
                    missing = True
                    logger.warning("Failed to refresh %s demand: %s", role, result)
                elif result[1] and role in self.bids:
                    policies[role], fresh[role] = result
            if fresh or not missing or attempt or self.stopped.is_set():
                break
            # Baseline engines can be offloaded during Actor training.
            await asyncio.sleep(self.interval)
        return fresh, policies

    async def _allocate(self) -> None:
        if not self.bids or self.stopped.is_set():
            return
        preferred, reason = choose(self.bids, self.last, [])
        pg = None
        try:
            pg = ray.util.placement_group(self.bundles, strategy="STRICT_PACK")
            logger.info("Shared PG %s requested, preferred=%s (%s)", pg.id.hex(), preferred, reason)
            self.waiting = True
            await asyncio.wait_for(pg.ready(), timeout=max(bid.timeout or self.timeout for bid in self.bids.values()))
            fresh, policies = await self._candidates()
            self.waiting = False
            steps = []
            if comparable_queues(fresh):
                try:
                    manager = await self._manager("rollout")
                    since = max(bid.capacity_changed_at for bid in fresh.values())
                    steps = await manager.get_recent_rollout_metrics.remote(since, 2 * self.interval)
                except Exception:
                    logger.warning("Step metrics unavailable, using live queues only", exc_info=True)
            while fresh and not self.stopped.is_set():
                bids = {role: bid for role, bid in fresh.items() if role in self.bids}
                if not bids:
                    break
                role, reason = choose(bids, self.last, steps)
                bid = fresh.pop(role)
                manager = await self._manager(role)
                if role not in self.bids or self.stopped.is_set():
                    continue
                logger.info(
                    "Shared PG %s ready, selected=%s (%s), pressure=%s",
                    pg.id.hex(),
                    role,
                    reason,
                    {name: b.pressure for name, b in bids.items()},
                )
                # While the reply is unknown neither a retry on another role nor removal is safe.
                offered, pg = pg, None
                receipt = await self._offer(manager, role, offered, bid)
                if receipt["status"] in ("NOOP", "CONFLICT", "INVALID"):
                    pg = offered
                    continue
                self.last = role
                self.accepted_at[role] = await policies[role].record_shared_scale_out.remote(bid, receipt)
                self.bids.pop(role, None)
                return
        except Exception:
            logger.exception("Shared scale-out failed")
        finally:
            self.waiting = False
            if pg is not None:
                ray.util.remove_placement_group(pg)

    async def _offer(self, manager: Any, role: str, pg: Any, bid: Demand) -> dict:
        target = bid.allocated + 1
        timeout = bid.timeout or self.timeout
        try:
            if role == "rollout":
                return await manager.create_scale_out_request.remote(
                    num_replicas=target, timeout_secs=timeout, preallocated_pg=pg
                )
            return await manager.request_scale.remote("out", target, timeout, preallocated_pg=pg)
        except ray.exceptions.RayError as error:
            # Keep the single slot occupied until the original manager confirms ownership.
            key = pg.id.hex()
            logger.warning("Checking lost %s scale-out receipt for PG %s", role, key)
            while True:
                try:
                    if role == "rollout":
                        receipt = await manager.get_scale_out_status.remote(key)
                    else:
                        receipt = await manager.get_scale_status.remote("out", key)
                    if receipt is not None:
                        return receipt
                    if isinstance(error, ray.exceptions.RayTaskError):
                        # The method completed with an exception before registering the request.
                        return {"status": "CONFLICT"}
                except ray.exceptions.RayError:
                    logger.warning("Awaiting %s ownership confirmation for PG %s", role, key)
                try:
                    await asyncio.wait_for(self.stopped.wait(), timeout=self.interval)
                except asyncio.TimeoutError:
                    continue
                # Never remove an ambiguous grant before the job shuts down its managers.
                raise
