# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Node-group affinity helpers for the training entrypoint."""

import os
import time
from typing import Any, Optional

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


_CONTROL_PLANE_NODE_GROUP_ATTR = "_relax_control_plane_node_group"
_ELASTIC_ROLLOUT_ENABLED_ATTR = "_relax_elastic_rollout_enabled"
_ELASTIC_GENRM_ENABLED_ATTR = "_relax_elastic_genrm_enabled"


def _configured_autoscalers(config_path: str) -> dict:
    try:
        from relax.utils.autoscaler.config import AutoscalerConfig

        return AutoscalerConfig.deployments_from_yaml(config_path)
    except Exception as e:
        logger.warning(
            f"Could not read autoscaler config '{config_path}' to decide baseline pinning "
            f"({e}); treating as not enabled and leaving RELAX_INITIAL_NODE_GROUP unset."
        )
        return {}


def elastic_rollout_enabled(args: Any) -> bool:
    """Whether this job enabled the Relax autoscaler at startup."""
    enabled = getattr(args, _ELASTIC_ROLLOUT_ENABLED_ATTR, None)
    if enabled is not None:
        return enabled

    config_path = getattr(args, "autoscaler_config", None)
    return bool(
        config_path and any(p.enabled and p.genrm_model is None for p in _configured_autoscalers(config_path).values())
    )


def genrm_elastic_enabled(args: Any, *, policies: dict | None = None) -> bool:
    """Resolve CLI and YAML activation even before the driver pins the
    baseline."""
    enabled = getattr(args, _ELASTIC_GENRM_ENABLED_ATTR, None)
    if enabled is not None:
        return enabled
    if getattr(args, "genrm_elastic", False):
        return True
    if policies is None:
        config_path = getattr(args, "autoscaler_config", None)
        policies = _configured_autoscalers(config_path) if config_path else {}
    return any(policy.enabled and policy.genrm_model is not None for policy in policies.values())


def maybe_pin_baseline_to_stable(args) -> None:
    """Pin an elastic job's baseline roles to the stable worker group."""
    config_path = args.autoscaler_config
    policies = _configured_autoscalers(config_path) if config_path else {}
    autoscaler_enabled = any(policy.enabled and policy.genrm_model is None for policy in policies.values())
    genrm_enabled = genrm_elastic_enabled(args, policies=policies)
    args._shared_scale_out = bool(policies and policies["autoscaler"].shared_genrm_policy)
    # Resolve the job's setting before passing args to remote actors.
    setattr(args, _ELASTIC_ROLLOUT_ENABLED_ATTR, autoscaler_enabled)
    setattr(args, _ELASTIC_GENRM_ENABLED_ATTR, genrm_enabled)
    args._relax_genrm_scale_out_node_group = _scale_out_node_group(args) if genrm_enabled else None
    elastic = autoscaler_enabled or genrm_enabled
    if elastic and not os.environ.get("RELAX_INITIAL_NODE_GROUP", "").strip():
        os.environ["RELAX_INITIAL_NODE_GROUP"] = "stable"

    node_group = None
    if elastic and getattr(args, "enable_affinity", True):
        node_group = os.environ.get("RELAX_INITIAL_NODE_GROUP", "").strip() or "stable"
    setattr(args, _CONTROL_PLANE_NODE_GROUP_ATTR, node_group)


def _get_elastic_node_group(args: Any) -> Optional[str]:
    """Return the baseline node group for an enabled Relax autoscaler job."""
    if args is None or not args.enable_affinity:
        return None

    if hasattr(args, _CONTROL_PLANE_NODE_GROUP_ATTR):
        return getattr(args, _CONTROL_PLANE_NODE_GROUP_ATTR) or None

    if not (elastic_rollout_enabled(args) or genrm_elastic_enabled(args)):
        return None

    return os.environ.get("RELAX_INITIAL_NODE_GROUP", "").strip() or "stable"


def get_scale_out_node_group(args: Any) -> Optional[str]:
    """Resolve the worker group for new scale-out PGs in an elastic job."""
    if not elastic_rollout_enabled(args):
        return None
    return _scale_out_node_group(args)


def get_genrm_scale_out_node_group(args: Any) -> Optional[str]:
    if hasattr(args, "_relax_genrm_scale_out_node_group"):
        return args._relax_genrm_scale_out_node_group
    return _scale_out_node_group(args) if genrm_elastic_enabled(args) else None


def _scale_out_node_group(args: Any) -> Optional[str]:
    prefix = os.environ.get("RELAX_ELASTIC_NODE_GROUP")
    if prefix is not None:
        # An explicitly empty prefix keeps scale-out on generic resources.
        return prefix.strip() or None
    if args.enable_affinity:
        return Envs.RELAX_ELASTIC_NODE_GROUP
    return None


def with_control_plane_affinity(args: Any, actor_options: Optional[dict] = None) -> dict:
    """Copy actor options and pin an elastic job's control plane to its stable
    CPU group."""
    options = dict(actor_options or {})
    node_group = _get_elastic_node_group(args)
    if node_group is None:
        return options

    resources = dict(options.get("resources") or {})
    resources[f"{node_group}_cpu"] = 1
    options["resources"] = resources
    return options


def require_control_plane_resource(args: Any, retries: int = 3, retry_delay: float = 2.0) -> None:
    """Fail fast when an elastic job's stable CPU marker is not declared."""
    node_group = _get_elastic_node_group(args)
    if node_group is None:
        return

    import ray

    resource_name = f"{node_group}_cpu"
    for attempt in range(retries):
        if float(ray.cluster_resources().get(resource_name, 0)) >= 1:
            return
        if attempt < retries - 1:
            logger.warning(
                f"[Affinity] Control-plane resource '{resource_name}' is not yet present "
                f"(attempt {attempt + 1}/{retries}); retrying in {retry_delay}s..."
            )
            time.sleep(retry_delay)

    raise RuntimeError(
        f"Control-plane affinity requires Ray custom resource '{resource_name}', but the cluster does not declare it"
    )


def require_control_plane_resource_on_node(args: Any, node_id: str) -> None:
    """Fail fast when a hard node affinity conflicts with the stable CPU
    marker."""
    node_group = _get_elastic_node_group(args)
    if node_group is None:
        return

    import ray

    resource_name = f"{node_group}_cpu"
    for node in ray.nodes():
        if node.get("NodeID") != node_id:
            continue
        if not node.get("Alive", False):
            raise RuntimeError(f"Target node {node_id} is not alive for control-plane affinity")
        if float((node.get("Resources") or {}).get(resource_name, 0)) < 1:
            raise RuntimeError(
                f"Target node {node_id} does not declare required control-plane resource "
                f"'{resource_name}', which conflicts with its hard node affinity"
            )
        return

    raise RuntimeError(f"Target node {node_id} was not found for control-plane affinity")
