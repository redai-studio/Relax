# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Ordered startup for inference owners sharing a task placement group."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import ray

from relax.distributed.ray.inference_manager import create_static_inference_manager, rollback_static_inference_manager
from relax.engine.inference.phase_plans import PHASE_GENERATE, placement_phase
from relax.engine.inference.phases import PhaseCoordinator
from relax.engine.inference.placement import PlacementPlanner
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


async def _switch_owner_memory(rollout: Any, owner: Any, method: str) -> None:
    if owner == rollout:
        await rollout.pool_call.remote(method)
    else:
        await getattr(owner, method).remote()


def _release_shared_owner(args: Any, owner: Any) -> None:
    if owner == getattr(args, "_rollout_engine_manager", None):
        ray.get(owner.close_managed.remote(getattr(args, "_rollout_worker", None)), timeout=120)
        ray.kill(owner)
    else:
        rollback_static_inference_manager(owner)


def start_shared_task(
    args: Any,
    rollout_binding: Any,
    static: Sequence[tuple[str, Any, dict[str, Any]]],
    create_rollout_owner: Callable[[], Any],
    *,
    runtime_env: Any = None,
) -> tuple[Any, tuple[Any, ...], Any]:
    """Construct and sleep each preflighted owner before constructing the next.

    Call before training Actor construction, while no training weights reside
    on the borrowed bundles. Returned owners remain sleeping until the phase
    coordinator activates generation. The caller owns all returned handles.
    """
    from relax.distributed.ray.rollout import GenRMEnginePool, TeacherEnginePool

    owners = []
    args._shared_startup_pending_owners = owners
    try:
        rollout = create_rollout_owner()
        ray.get(rollout.pool_call.remote("offload"))
        phases: dict[str, tuple[Any, ...]] = {PHASE_GENERATE: (rollout,)}
        for role, instance, options in static:
            owner = create_static_inference_manager(
                instance,
                {"genrm": GenRMEnginePool, "teacher": TeacherEnginePool}[role],
                rollout_binding,
                runtime_env=runtime_env,
                pending_owners=owners,
                start_sleeping=True,
                **options,
            )
            phase = options["phase"]
            phases[phase] = (*phases.get(phase, ()), owner)
        # No owner is resident. An explicit empty startup phase makes the first
        # generation switch perform onload rather than an idempotent no-op.
        phases["startup"] = ()
        coordinator = PhaseCoordinator.remote(phases, "startup", partial(_switch_owner_memory, rollout))
        args._shared_inference_owners = owners
        del args._shared_startup_pending_owners
        return rollout, tuple(owners[1:]), coordinator
    except BaseException:
        for owner in tuple(reversed(owners)):
            try:
                _release_shared_owner(args, owner)
            except BaseException:
                logger.exception("Shared startup rollback retained an unconfirmed owner")
            else:
                owners.remove(owner)
        raise


def retry_shared_startup_cleanup(args: Any) -> bool:
    """Retry partial startup owners retained on the Controller's config.

    Remove each handle only after its cleanup is confirmed. A failed retry
    leaves that owner and all remaining owners available to later shutdown.
    """
    owners = getattr(args, "_shared_startup_pending_owners", None)
    if owners is None:
        return False
    for owner in tuple(reversed(owners)):
        _release_shared_owner(args, owner)
        owners.remove(owner)
    del args._shared_startup_pending_owners
    return True


def prepare_shared_task(args: Any, binding: Any, *, runtime_env: Any = None) -> Any:
    """Prepare engine owners once, before any training service is deployed."""
    from copy import copy
    from uuid import uuid4

    from relax.core.node_group_affinity import with_control_plane_affinity
    from relax.distributed.ray.rollout import RolloutManager
    from relax.engine.inference.types import Role
    from relax.utils.opd.opd_utils import (
        _parse_teacher_routes,
        is_managed_opd_teacher_enabled,
        parse_delta_teacher_routes,
    )

    if getattr(args, "_shared_startup_pending_owners", None):
        raise RuntimeError("Task startup has unconfirmed cleanup owners")
    args._inference_startup_token = uuid4().hex
    static = []
    planner = PlacementPlanner(binding, args.num_gpus_per_node)
    planner.plan_rollout(args)
    offset = 0
    for index, (key, spec) in enumerate((getattr(args, "_genrm_instances_resolved", None) or {}).items()):
        instance = copy(args)
        for field in ("model_path", "num_gpus", "num_gpus_per_engine", "engine_config", "sampling_config"):
            setattr(instance, f"genrm_{field}", spec[field])
        phase = placement_phase(instance, "genrm")
        actual_offset = offset
        if phase == PHASE_GENERATE:
            actual_offset += args.rollout_num_gpus
        planner.plan(Role.GENRM, key, actual_offset, spec["num_gpus"], spec["num_gpus_per_engine"], phase)
        options = {
            "model_id": key,
            "bundle_offset": actual_offset,
            "port_window_index": index,
            "phase": phase,
            "name": "relax_genrm_manager" if key == "__default__" else f"relax_genrm_manager_{key}",
        }
        static.append(("genrm", instance, options))
        offset += spec["num_gpus"]
    delta_routes = None
    if is_managed_opd_teacher_enabled(args):
        total = args.resource["teacher"][1]
        tp = getattr(args, "teacher_num_gpus_per_engine", None)
        routes = getattr(args, "opd_teacher_routes", None)
        if getattr(args, "opd_teacher_delta_dir", None):
            delta_routes, route_ids, initial = parse_delta_teacher_routes(args, total, tp)
            instances = {initial: {"checkpoint_path": delta_routes[initial], "num_gpus": total}}
        else:
            instances = (
                _parse_teacher_routes(routes, total, tp)
                if routes
                else {"default": {"checkpoint_path": args.teacher_hf_checkpoint, "num_gpus": total}}
            )
        offset = 0
        for key, spec in instances.items():
            instance = copy(args)
            instance.teacher_hf_checkpoint = spec["checkpoint_path"]
            size = tp or spec["num_gpus"]
            phase = placement_phase(instance, "teacher")
            options = {
                "num_replicas": spec["num_gpus"] // size,
                "gpus_per_replica": size,
                "bundle_offset": offset,
                "model_id": key,
                "phase": phase,
            }
            if delta_routes:
                options["teacher_to_adts_id"] = route_ids
                instance.teacher_sglang_disable_cuda_graph = True
            start = args.rollout_num_gpus if phase == PHASE_GENERATE else 0
            planner.plan(Role.TEACHER, key, start + offset, spec["num_gpus"], size, phase)
            static.append(("teacher", instance, options))
            offset += spec["num_gpus"]

    def create_rollout() -> Any:
        rollout_args = copy(args)
        del rollout_args._shared_startup_pending_owners
        options = with_control_plane_affinity(args, {"num_cpus": 1, "num_gpus": 0, "runtime_env": runtime_env})
        owner = RolloutManager.options(**options, max_concurrency=4096).remote(
            rollout_args, binding, inference_only=True
        )
        args._rollout_engine_manager = owner
        args._shared_startup_pending_owners.append(owner)
        ray.get(owner.start_managed.remote())
        return owner

    rollout, owners, coordinator = start_shared_task(args, binding, static, create_rollout, runtime_env=runtime_env)
    args._rollout_engine_manager = rollout
    args._inference_phase_coordinator = coordinator
    by_role = {"genrm": {}, "teacher": {}}
    for (role, _, options), owner in zip(static, owners, strict=True):
        by_role[role][options["model_id"]] = owner
    args._genrm_managers = by_role["genrm"]
    teachers = by_role["teacher"]
    args._teacher_inference_managers = teachers
    if teachers:
        routes = {}
        for key, owner in teachers.items():
            snapshot = ray.get(owner.snapshot.remote())
            routes[key] = [replica.base_url + "/generate" for model in snapshot.models for replica in model.replicas]
        if delta_routes:
            owner = teachers[initial]
            args.opd_teacher_routes_map = dict.fromkeys(delta_routes, routes[initial])
            args._opd_shared_teacher_manager = owner
            return [owner]
        if getattr(args, "opd_teacher_routes", None):
            args.opd_teacher_routes_map = routes
        else:
            args._teacher_inference_manager_handle = teachers["default"]
            args.opd_teacher_url = routes["default"][0]
            args.opd_teacher_urls = routes["default"]
    return list(teachers.values()) if len(teachers) > 1 else next(iter(teachers.values()), None)


def shutdown_shared_task(args: Any) -> None:
    """Release all role owners before Controller releases their borrowed PGs.

    Retain each unconfirmed owner and the coordinator so cleanup can be
    retried. A worker, when constructed, is disposed with its rollout owner.
    """
    owners = getattr(args, "_shared_inference_owners", None)
    if owners is None:
        retry_shared_startup_cleanup(args)
        return
    errors = []
    for owner in tuple(reversed(owners)):
        try:
            _release_shared_owner(args, owner)
        except BaseException as exc:
            errors.append(exc)
        else:
            owners.remove(owner)
    if errors:
        raise RuntimeError("Shared inference owner cleanup is unconfirmed") from errors[0]
    coordinator = getattr(args, "_inference_phase_coordinator", None)
    if coordinator is not None:
        ray.kill(coordinator)
    for field in ("_shared_inference_owners", "_rollout_worker"):
        vars(args).pop(field, None)
