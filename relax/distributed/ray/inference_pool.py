# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Adapt the current engine implementation without duplicating its recovery
code.

The legacy actor still serves unmigrated tasks. The managed path instantiates
its implementation locally, in engine-only mode: no second Ray actor, workload
or TransferQueue client owns the engines. This adapter is removed when the
remaining roles no longer need the legacy implementation.
"""

from collections.abc import Callable
from typing import Any

import ray

from relax.engine.inference.placement import ProbedPlacementGroup
from relax.engine.inference.types import LifecycleState, ModelSnapshot, ReplicaSnapshot
from relax.utils.http_utils import _wrap_ipv6


def validate_rollout_placement(args: Any, binding: ProbedPlacementGroup) -> None:
    from relax.distributed.ray.rollout import _resolve_sglang_config

    _, bundles, physical_gpus = binding
    nodes = binding.node_ids
    local_gpus = binding.local_gpu_ids or physical_gpus
    if len(set(zip(nodes, physical_gpus, strict=True))) != len(bundles):
        raise ValueError("Placement bundles reuse a physical GPU")
    models = _resolve_sglang_config(args).models
    if len({model.name for model in models}) != len(models):
        raise ValueError("Rollout models must have unique names")
    offset = 0
    for model in models:
        model.resolve(args)
        for group in model.engine_groups:
            end = offset + group.num_gpus
            if end > len(bundles):
                raise ValueError(f"Placement group has too few bundles for {model.name}")
            if group.worker_type != "placeholder":
                size = group.num_gpus_per_engine
                slot_size = min(size, args.num_gpus_per_node)
                if slot_size < 1 or group.num_gpus % size or size % slot_size:
                    raise ValueError(f"Placement must contain complete replicas for {model.name}")
                for start in range(offset, end, size):
                    replica_nodes = set()
                    for first in range(start, start + size, slot_size):
                        slot = slice(first, first + slot_size)
                        node = nodes[first]
                        gpu = local_gpus[first]
                        if (
                            node in replica_nodes
                            or any(other != node for other in nodes[slot])
                            or list(local_gpus[slot]) != list(range(gpu, gpu + slot_size))
                        ):
                            raise ValueError(f"Invalid node or GPU layout for {model.name} at bundle {first}")
                        replica_nodes.add(node)
            offset = end


class RolloutPool:
    def __init__(self, args: Any, binding: Any) -> None:
        from relax.distributed.ray.rollout import RolloutManager, stop_launched_routers

        validate_rollout_placement(args, binding)
        implementation = RolloutManager.__ray_metadata__.modified_class
        self.backend = implementation.__new__(implementation)
        try:
            implementation.__init__(self.backend, args, binding, inference_only=True)
        except BaseException:
            try:
                if hasattr(self.backend, "_eviction_monitor_stop"):
                    self.backend.dispose()
                elif hasattr(self.backend, "servers"):
                    self.backend._shutdown_all_engines()
            finally:
                try:
                    stop_launched_routers()
                finally:
                    self._dispose_locks()
            raise
        self.synced_actor_ids = {
            engine._actor_id.hex()
            for server in self.backend.servers.values()
            for engine in server.all_engines
            if engine is not None
        }

    def mark_synced(self, actor_ids: set[str]) -> None:
        self.synced_actor_ids.update(actor_ids)

    def _confirmed(self, group: Any, engine: Any, record: Any, metadata: Any, issue: str | None) -> bool:
        return bool(
            engine is not None
            and metadata is not None
            and issue is None
            and record is not None
            and not record.pending_router_registration
            and (group.is_scaled_out or engine._actor_id.hex() in self.synced_actor_ids)
        )

    @staticmethod
    def _required_worker_types(server: Any) -> set[str]:
        if any(group.worker_type in ("prefill", "decode") and group.all_engines for group in server.engine_groups):
            return {"prefill", "decode"}
        return {"regular"}

    @staticmethod
    def _replica_ready(head: int, width: int, slot_count: int, confirmed: Callable[[int], bool]) -> bool:
        return head + width <= slot_count and all(confirmed(i) for i in range(head, head + width))

    def route_target(self, name: str) -> str | None:
        from relax.distributed.ray.rollout import EngineGroupLifecycle, _read_engine_metadata

        lock = self.backend._engine_lifecycle_lock
        if not lock.acquire(blocking=False):
            raise BlockingIOError("Rollout topology is busy")
        try:
            server = self.backend.servers[name]
            if (
                not server.router_ip
                or not server.router_port
                or self.backend._training_weight_updating
                or self.backend._scale_out_weight_updating
            ):
                return None

            required = self._required_worker_types(server)
            for group in server.engine_groups:
                if group.worker_type not in required or group.lifecycle_status is not EngineGroupLifecycle.ACTIVE:
                    continue
                slots = group.all_engines

                def confirmed(slot: int) -> bool:
                    engine = slots[slot]
                    record = group.engine_init_records.get(slot)
                    metadata, _, issue = _read_engine_metadata(
                        group, slot, engine, record, self.backend._engine_actor_states
                    )
                    return self._confirmed(group, engine, record, metadata, issue)

                width = group.nodes_per_engine
                if any(
                    self._replica_ready(head, width, len(slots), confirmed) for head in range(0, len(slots), width)
                ):
                    required.remove(group.worker_type)
                if not required:
                    return f"http://{_wrap_ipv6(server.router_ip)}:{server.router_port}"
            return None
        finally:
            lock.release()

    def wait_for_topology(self) -> None:
        with self.backend._engine_lifecycle_lock:
            pass

    def observe(self, *, ready: bool, state: LifecycleState) -> tuple[ModelSnapshot, ...]:
        from relax.distributed.ray.rollout import EngineGroupLifecycle, _read_engine_metadata

        snapshots = []
        # Re-read generation-checked metadata on each snapshot/admission. Health
        # monitors can replace slots independently of explicit Manager calls.
        lock = self.backend._engine_lifecycle_lock
        if not lock.acquire(blocking=False):
            return tuple(
                ModelSnapshot(name, state=LifecycleState.STARTING, issues=((name, "topology_busy"),))
                for name in self.backend.servers
            )
        try:
            ready = (
                ready and not self.backend._training_weight_updating and not self.backend._scale_out_weight_updating
            )
            for name, server in self.backend.servers.items():
                replicas = []
                workers = []
                issues = []
                available_types = set()
                for group in list(server.engine_groups):
                    if group.worker_type == "placeholder":
                        continue
                    slots = list(group.all_engines)
                    observations = [
                        _read_engine_metadata(
                            group, slot, engine, group.engine_init_records.get(slot), self.backend._engine_actor_states
                        )
                        for slot, engine in enumerate(slots)
                    ]

                    def confirmed(slot: int) -> bool:
                        engine = slots[slot]
                        record = group.engine_init_records.get(slot)
                        metadata, _, issue = observations[slot]
                        return self._confirmed(group, engine, record, metadata, issue) and (
                            group.lifecycle_status is EngineGroupLifecycle.ACTIVE
                        )

                    for slot, engine in enumerate(slots):
                        record = group.engine_init_records.get(slot)
                        metadata, actor_state, issue = observations[slot]
                        identity = f"{name}/engine-{group.rank_offset + slot}"
                        pending = record is not None and record.pending_router_registration
                        unsynced = (
                            engine is not None
                            and not group.is_scaled_out
                            and engine._actor_id.hex() not in self.synced_actor_ids
                        )
                        if slot % group.nodes_per_engine == 0:
                            eligible = self._replica_ready(slot, group.nodes_per_engine, len(slots), confirmed)
                        if issue or pending or unsynced:
                            issues.append(
                                (identity, issue or ("weights_pending" if unsynced else "router_registration_pending"))
                            )
                        replica_state = state
                        if actor_state in ("DEAD", "ABSENT"):
                            replica_state = LifecycleState.DEAD
                        elif not eligible:
                            replica_state = LifecycleState.STARTING
                        elif ready:
                            replica_state = LifecycleState.READY
                        replica = ReplicaSnapshot(
                            identity,
                            replica_state,
                            metadata.get("url") if metadata else None,
                        )
                        if slot % group.nodes_per_engine == 0:
                            if group.worker_type in ("prefill", "decode"):
                                workers.append((group.worker_type, replica))
                            else:
                                replicas.append(replica)
                        if slot % group.nodes_per_engine == 0 and eligible and replica_state is LifecycleState.READY:
                            available_types.add(group.worker_type)
                serves = ready and self._required_worker_types(server) <= available_types
                router = (
                    f"http://{_wrap_ipv6(server.router_ip)}:{server.router_port}"
                    if server.router_ip and server.router_port
                    else None
                )
                snapshots.append(
                    ModelSnapshot(
                        name,
                        tuple(replicas),
                        router,
                        LifecycleState.READY if serves and router else state,
                        admission=bool(serves and router),
                        pd_workers=tuple(workers),
                        issues=tuple(issues),
                    )
                )
            return tuple(snapshots)
        finally:
            lock.release()

    def dispose(self) -> None:
        self.backend.dispose()
        self._dispose_locks()

    def _dispose_locks(self) -> None:
        for name in ("rollout_engine_lock", "_weight_sync_lock"):
            actor = getattr(self.backend, name, None)
            if actor is not None:
                ray.kill(actor)
