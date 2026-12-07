# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Task-local engine owner; blocking GPU RPCs never occupy the actor loop."""

import asyncio
import threading
import time
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import ray

from relax.engine.inference.placement import PlacementPlanner
from relax.engine.inference.types import Role
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from relax.distributed.ray.rollout import EnginePool


logger = get_logger(__name__)

# Failed rollback owners must outlive the failing factory stack. In particular,
# unnamed Teacher actors would otherwise lose their last driver reference.
_FAILED_ROLLBACK_OWNERS: dict[int, Any] = {}


def rollback_static_inference_manager(manager: Any) -> None:
    """Release an owner only after its engines have confirmed disposal."""
    key = id(manager)
    _FAILED_ROLLBACK_OWNERS[key] = manager
    try:
        ray.get(manager.dispose.remote(), timeout=60)
    except BaseException:
        logger.exception("Static inference cleanup unconfirmed; retaining owner %s", key)
        raise
    ray.kill(manager)
    _FAILED_ROLLBACK_OWNERS.pop(key, None)


@ray.remote(num_cpus=1, num_gpus=0, max_concurrency=4096)
class InferenceManager:
    """Own the model pools, rollout worker and shared GPU transitions of one
    task."""

    def __init__(self, binding: Any, num_gpus_per_node: int) -> None:
        self.placement = PlacementPlanner(binding, num_gpus_per_node)
        self._placement_lock = threading.RLock()
        self.models: dict[tuple[Role, str], EnginePool] = {}
        self._registration = asyncio.Lock()
        from relax.engine.inference.phases import PhaseCoordinator

        self._coordinator = PhaseCoordinator({"inference": ()}, "inference", independent_owner=self)
        self._worker = None
        self._closing = False
        self._cleanup_task = None

    async def start(self, args: Any, binding: Any, *, static_placements: tuple = ()) -> dict:
        from relax.distributed.ray.rollout import EnginePool

        async with self._registration:
            if self._closing:
                raise RuntimeError("Inference manager is closing")
            key = (Role.ROLLOUT, "default")
            if key not in self.models:
                with self._placement_lock:
                    self.placement.plan_rollout(args)
                    for role, model_id, offset, total, tp, phase, role_binding in static_placements:
                        self.placement.plan(role, model_id, offset, total, tp, phase, binding=role_binding)
                pool = self.models[key] = EnginePool()
                pool.reserve_scale_placement = self._reserve_scale_placement
                pool.release_scale_placement = self._release_scale_placement
            address = await self.models[key].initialize(args, binding)
            if self._closing:
                raise RuntimeError("Inference manager closed during rollout startup")
            return address

    def _reserve_scale_placement(self, model_id: str, binding: Any, total: int, tp: int) -> None:
        with self._placement_lock:
            self.placement.plan(Role.ROLLOUT, model_id, 0, total, tp, "resident", binding=binding)

    def _release_scale_placement(self, pg: Any) -> None:
        with self._placement_lock:
            self.placement.release(pg, "resident")

    async def register_static(self, role: str, args: Any, binding: Any, options: dict) -> None:
        from relax.distributed.ray.model_router import ModelRouter
        from relax.distributed.ray.placement_group import create_placement_group
        from relax.distributed.ray.rollout import GenRMEnginePool, RolloutServer, TeacherEnginePool, _blocking

        async with self._registration:
            if self._closing:
                raise RuntimeError("Task registration is closed")
            key = Role(role), options.get("model_id", "default")
            if key in self.models:
                raise ValueError(f"Model already registered: {key}")
            if key[0] is Role.GENRM:
                pool = GenRMEnginePool()
                total, tp = args.genrm_num_gpus, args.genrm_num_gpus_per_engine
            else:
                pool = TeacherEnginePool()
                tp = options["gpus_per_replica"]
                total = tp * options["num_replicas"]
            server = pool.static_server = RolloutServer([], model_name=key[1], model_router=ModelRouter())

            def allocate_binding():
                server.owned_binding = create_placement_group(
                    num_gpus=total, node_group_affinity=getattr(args, "enable_affinity", True)
                )
                return server.owned_binding

            self.models[key] = pool
            try:
                if binding is None:
                    binding = await _blocking(allocate_binding)
                if not options.get("placement_validated"):
                    with self._placement_lock:
                        self.placement.plan(
                            key[0],
                            key[1],
                            options.get("bundle_offset", 0),
                            total,
                            tp,
                            options.get("phase", "resident"),
                            binding=binding,
                        )
            except BaseException:
                await pool.dispose()
                del self.models[key]
                raise
            await pool.initialize(args, binding, options)
            if self._closing:
                raise RuntimeError("Inference manager closed during model registration")

    async def begin_weight_update(self, source: str) -> str:
        return await self.models[Role.ROLLOUT, "default"].begin_weight_update(source)

    async def capture_dcs_recipients(self, token: str) -> None:
        await self.models[Role.ROLLOUT, "default"].capture_dcs_recipients(token)

    async def end_weight_update(self, token: str, weight_version: str) -> None:
        await self.models[Role.ROLLOUT, "default"].end_weight_update(token, weight_version)

    async def begin_rollout(self, rollout_id: int) -> None:
        await self.models[Role.ROLLOUT, "default"].begin_rollout(rollout_id)

    async def pool_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return await self.models[Role.ROLLOUT, "default"].pool_call(method, *args, **kwargs)

    async def role_snapshot(self, role: str):
        from dataclasses import replace

        from relax.engine.inference.types import RoutingSpec

        snapshots = [await pool.snapshot() for (kind, _), pool in self.models.items() if kind == Role(role)]
        models = tuple(model for snapshot in snapshots for model in snapshot.models)
        names = tuple(model.model_id for model in models)
        default = (
            names[0] if len(names) == 1 else next((key for key in ("__default__", "default") if key in names), None)
        )
        return replace(
            snapshots[0],
            models=models,
            topology_revision=sum(snapshot.topology_revision for snapshot in snapshots),
            routing=RoutingSpec(default_model=default, route_key_to_model=tuple((name, name) for name in names)),
        )

    async def dispatch(self, role: str, model_id: str, method: str, *args: Any, **kwargs: Any) -> Any:
        pool = self.models[Role(role), model_id]
        return await getattr(pool, method)(*args, **kwargs)

    async def shutdown(self) -> None:
        await self.dispose()

    def configure_phases(self, phases: dict, initial_phase: str) -> None:
        from relax.engine.inference.phases import PhaseCoordinator

        if self._closing:
            raise RuntimeError("Inference manager is closing")

        async def transition(key, method):
            await self.models[key].pool_call(method)

        self._coordinator = PhaseCoordinator(phases, initial_phase, transition)

    async def begin_round(self) -> None:
        await self._coordinator.begin_round()

    def complete_round(self) -> None:
        self._coordinator.complete_round()

    async def offload(self) -> None:
        await self._coordinator.offload()

    async def get_status(self) -> str:
        return await self._coordinator.get_status()

    async def switch(self, phase: str) -> None:
        if self._closing:
            raise RuntimeError("Inference manager is closing")
        await self._coordinator.switch(phase)

    def attach_worker(self, worker: Any) -> None:
        if self._closing:
            raise RuntimeError("Inference manager is closing")
        if self._worker is not None and self._worker != worker:
            raise RuntimeError("Rollout worker is already attached")
        self._worker = worker

    async def dispose(self, worker: Any = None) -> None:
        self._closing = True
        if worker is not None:
            self._worker = worker
        for pool in self.models.values():
            pool.close_admission()
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._dispose())
        await asyncio.shield(self._cleanup_task)

    async def _dispose(self) -> None:
        async with self._registration:
            for pool in self.models.values():
                await pool.stop_requests()
            if self._worker is not None:
                try:
                    await asyncio.wait_for(self._worker.close.remote(), timeout=30)
                except ray.exceptions.ActorDiedError:
                    pass
            failures = []
            for key, pool in reversed(tuple(self.models.items())):
                try:
                    await pool.dispose()
                except Exception as exc:
                    failures.append(exc)
                else:
                    del self.models[key]
            if failures:
                raise RuntimeError(f"Unconfirmed model cleanup: {list(self.models)}") from failures[0]
            if self._worker is not None:
                ray.kill(self._worker)
                self._worker = None


@ray.remote(num_cpus=0)
def dispose_managed_rollout(manager: Any, worker: Any) -> None:
    """Release the CPU owner after cleanup, including on global restarts."""
    ray.get(manager.dispose.remote(worker))
    ray.kill(manager)


def create_managed_rollout(args: Any, pg: Any, data_source: Any, runtime_env: Any) -> tuple[Any, Any]:
    """Create a complete managed task, rolling back every partial startup."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from relax.core.node_group_affinity import require_control_plane_resource_on_node, with_control_plane_affinity
    from relax.distributed.ray.inference_handle import ManagedRolloutHandle
    from relax.distributed.ray.placement_group import _get_head_node_id
    from relax.distributed.ray.rollout_worker import RolloutWorker
    from relax.utils.agentic_obs.startup import record_run_startup

    node = _get_head_node_id()
    require_control_plane_resource_on_node(args, node)
    options = with_control_plane_affinity(
        args,
        {
            "num_cpus": 1,
            "num_gpus": 0,
            "runtime_env": runtime_env,
            "scheduling_strategy": NodeAffinitySchedulingStrategy(node_id=node, soft=False),
        },
    )
    manager = getattr(args, "_rollout_engine_manager", None)
    prepared = manager is not None
    if manager is None:
        manager = InferenceManager.options(**options).remote(pg, args.num_gpus_per_node)
    worker = None
    try:
        address = ray.get(manager.start.remote(deepcopy(args), pg))
        worker_args = deepcopy(args)
        worker_args.sglang_router_ip = address["router_ip"]
        worker_args.sglang_router_port = address["router_port"]
        worker_args._inference_phase_coordinator = manager
        worker_args._inference_manager_handle = manager
        worker = RolloutWorker.options(**options).remote(worker_args, data_source, manager)
        ray.get(manager.attach_worker.remote(worker))
        handle = ManagedRolloutHandle(manager, worker)
        from relax.engine.sft.runtime import is_offline_mode

        if is_offline_mode(args):
            count = args.num_rollout_per_epoch
        else:
            count = ray.get(handle.get_num_rollout_per_epoch.remote())
            args.num_rollout_per_epoch = count
            if args.num_epoch is not None:
                epoch_count = count * args.num_epoch
                args.num_rollout = min(args.num_rollout, epoch_count) if args.num_rollout is not None else epoch_count
        evaluation_only = (
            args.num_rollout == 0
            and args.debug_rollout_only
            and args.eval_interval is not None
            and not args.skip_eval_before_train
        )
        if args.num_rollout is None or (args.num_rollout <= 0 and not evaluation_only):
            raise ValueError(f"Invalid resolved num_rollout: {args.num_rollout}")
        ray.get(worker.configure.remote(args.num_rollout, count))
        record_run_startup(args)
        if args.check_weight_update_equal:
            ray.get(handle.check_weights.remote(action="snapshot"))
            ray.get(handle.check_weights.remote(action="reset_tensors"))
        if args.offload_rollout:
            ray.get(handle.offload.remote())
        return handle, count
    except BaseException:
        if prepared:
            # Record the worker even when startup fails before attachment. The
            # Controller retains this manager until cleanup is confirmed.
            if worker is not None:
                try:
                    ray.get(manager.dispose.remote(worker), timeout=60)
                except BaseException:
                    logger.exception("Shared rollout worker cleanup is unconfirmed; owner retained")
            raise
        while True:
            try:
                ray.get(manager.dispose.remote(worker))
                break
            except ray.exceptions.ActorDiedError:
                raise
            except Exception:
                logger.exception("Retrying unconfirmed rollout startup cleanup")
                time.sleep(2)
        ray.kill(manager)
        raise


def create_static_inference_manager(
    args: Any,
    role: str,
    binding: Any = None,
    *,
    runtime_env: Any = None,
    name: str | None = None,
    pending_owners: list[Any] | None = None,
    **pool_options: Any,
) -> Any:
    """Start one static model with rollback before returning its owner."""
    from relax.core.node_group_affinity import with_control_plane_affinity

    options = {"num_cpus": 1, "num_gpus": 0, "runtime_env": runtime_env}
    if name is not None:
        options["name"] = name
    manager = InferenceManager.options(**with_control_plane_affinity(args, options)).remote(
        binding, args.num_gpus_per_node
    )
    if pending_owners is not None:
        pending_owners.append(manager)
    try:
        ray.get(manager.register_static.remote(role, args, binding, pool_options))
    except BaseException:
        if pending_owners is None:
            rollback_static_inference_manager(manager)
        raise
    return manager
