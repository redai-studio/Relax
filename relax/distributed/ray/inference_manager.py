# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission and lifecycle for dedicated GenRM and Teacher engines."""

from typing import Any

import ray

from relax.utils.logging_utils import get_logger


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


def create_static_inference_manager(
    args: Any,
    pool: type,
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
    manager = ray.remote(max_concurrency=4096)(pool).options(**with_control_plane_affinity(args, options)).remote()
    if pending_owners is not None:
        pending_owners.append(manager)
    try:
        ray.get(manager.initialize.remote(args, binding, pool_options))
    except BaseException:
        if pending_owners is None:
            rollback_static_inference_manager(manager)
        raise
    return manager
