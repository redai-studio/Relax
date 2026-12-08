# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Ordered startup for inference owners sharing a task placement group."""

from collections.abc import Callable, Sequence
from typing import Any

import ray

from relax.distributed.ray.inference_manager import rollback_static_inference_manager
from relax.engine.inference.phase_plans import PHASE_GENERATE, placement_phase
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def start_shared_task(
    args: Any,
    static: Sequence[tuple[str, Any, Any, dict[str, Any]]],
    create_rollout_owner: Callable[[], Any],
    *,
    runtime_env: Any = None,
) -> Any:
    """Construct and sleep each preflighted owner before constructing the next.

    Call before training Actor construction, while no training weights reside
    on the borrowed bundles. Returned owners remain sleeping until the phase
    coordinator activates generation. The caller owns all returned handles.
    """
    owners = []
    args._shared_startup_pending_owners = owners
    try:
        rollout = create_rollout_owner()
        shared = args.colocate and not args.hybrid
        rollout_key = ("rollout", "default")
        phases = {PHASE_GENERATE: [rollout_key], "startup": []}
        if shared or args.offload_rollout:
            ray.get(rollout.dispatch.remote(*rollout_key, "offload"))
        for role, instance, binding, options in static:
            model_id = options["model_id"]
            launch = dict(options, start_sleeping=shared, placement_validated=binding is not None)
            ray.get(rollout.register_static.remote(role, instance, binding, launch))
            phases.setdefault(options["phase"], []).append((role, model_id))
        if shared:
            ray.get(rollout.configure_phases.remote(phases, "startup"))
        args._shared_inference_owners = owners
        del args._shared_startup_pending_owners
        return rollout
    except BaseException:
        for owner in tuple(reversed(owners)):
            try:
                rollback_static_inference_manager(owner)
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
        rollback_static_inference_manager(owner)
        owners.remove(owner)
    del args._shared_startup_pending_owners
    return True


def prepare_shared_task(
    args: Any, binding: Any, *, bindings: dict[str, Any] | None = None, runtime_env: Any = None
) -> Any:
    """Prepare engine owners once, before any training service is deployed."""
    from copy import copy, deepcopy
    from uuid import uuid4

    from relax.core.node_group_affinity import with_control_plane_affinity
    from relax.distributed.ray.inference_manager import InferenceManager
    from relax.engine.inference.types import Role
    from relax.utils.opd.opd_utils import (
        _parse_teacher_routes,
        is_managed_opd_teacher_enabled,
        parse_delta_teacher_routes,
    )

    if getattr(args, "_shared_startup_pending_owners", None):
        raise RuntimeError("Task startup has unconfirmed cleanup owners")
    args._inference_startup_token = uuid4().hex
    bindings = bindings or {}
    shared = args.colocate and not args.hybrid
    static = []
    placements = []
    offset = 0
    for index, (key, spec) in enumerate((getattr(args, "_genrm_instances_resolved", None) or {}).items()):
        instance = copy(args)
        for field in ("model_path", "num_gpus", "num_gpus_per_engine", "engine_config", "sampling_config"):
            setattr(instance, f"genrm_{field}", spec[field])
        phase = placement_phase(instance, "genrm") if shared else "resident"
        role_binding = bindings.get("genrm", binding)
        actual_offset = offset
        if phase == PHASE_GENERATE and role_binding[0] == binding[0]:
            actual_offset += args.rollout_num_gpus
        placements.append(
            (Role.GENRM, key, actual_offset, spec["num_gpus"], spec["num_gpus_per_engine"], phase, role_binding)
        )
        options = {
            "model_id": key,
            "bundle_offset": actual_offset,
            "port_window_index": index,
            "phase": phase,
        }
        static.append(("genrm", instance, role_binding, options))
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
            phase = placement_phase(instance, "teacher") if shared else "resident"
            role_binding = bindings.get("teacher", binding if shared else None)
            start = (
                args.rollout_num_gpus if shared and phase == PHASE_GENERATE and role_binding[0] == binding[0] else 0
            )
            options = {
                "num_replicas": spec["num_gpus"] // size,
                "gpus_per_replica": size,
                "bundle_offset": start + offset,
                "model_id": key,
                "phase": phase,
            }
            if delta_routes:
                options["teacher_to_adts_id"] = route_ids
                instance.teacher_sglang_disable_cuda_graph = True
            if role_binding is not None:
                placements.append((Role.TEACHER, key, start + offset, spec["num_gpus"], size, phase, role_binding))
            else:
                options["bundle_offset"] = 0
            static.append(("teacher", instance, role_binding, options))
            offset += spec["num_gpus"]

    def create_rollout() -> Any:
        owner = InferenceManager.options(
            **with_control_plane_affinity(args, {"num_cpus": 1, "num_gpus": 0, "runtime_env": runtime_env})
        ).remote(binding, args.num_gpus_per_node)
        # Register before start(): its rollback can fail before the factory
        # returns a usable owner to start_shared_task.
        args._shared_startup_pending_owners.append(owner)
        rollout_args = copy(args)
        del rollout_args._shared_startup_pending_owners
        ray.get(owner.start.remote(deepcopy(rollout_args), binding, static_placements=tuple(placements)))
        return owner

    rollout = start_shared_task(args, static, create_rollout, runtime_env=runtime_env)
    args._rollout_engine_manager = rollout
    args._inference_phase_coordinator = rollout
    by_role = {"genrm": {}, "teacher": {}}
    for role, _, _, options in static:
        by_role[role][options["model_id"]] = rollout
    args._genrm_managers = by_role["genrm"]
    teachers = by_role["teacher"]
    args._teacher_inference_managers = teachers
    if teachers:
        routes = {}
        for key, owner in teachers.items():
            snapshot = ray.get(owner.dispatch.remote("teacher", key, "snapshot"))
            routes[key] = [replica.base_url + "/generate" for model in snapshot.models for replica in model.replicas]
        if delta_routes:
            args.opd_teacher_routes_map = dict.fromkeys(delta_routes, routes[initial])
            args._opd_delta_pool_id = initial
            return rollout
        if getattr(args, "opd_teacher_routes", None):
            args.opd_teacher_routes_map = routes
        else:
            args._teacher_inference_manager_handle = teachers["default"]
            args.opd_teacher_url = routes["default"][0]
            args.opd_teacher_urls = routes["default"]
    return rollout if teachers else None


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
            rollback_static_inference_manager(owner)
        except BaseException as exc:
            errors.append(exc)
        else:
            owners.remove(owner)
    if errors:
        raise RuntimeError("Shared inference owner cleanup is unconfirmed") from errors[0]
    del args._shared_inference_owners
