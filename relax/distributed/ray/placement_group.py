# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager

import ray
from ray.util.placement_group import PlacementGroup, placement_group, remove_placement_group
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy

from relax.core.node_group_affinity import (
    elastic_rollout_enabled,
    genrm_elastic_enabled,
    require_control_plane_resource_on_node,
    with_control_plane_affinity,
)
from relax.engine.sft.runtime import is_offline_mode
from relax.utils import device as device_utils
from relax.utils.agentic_obs.startup import record_run_startup
from relax.utils.device import ray_get_device_ids
from relax.utils.env import Envs
from relax.utils.http_utils import get_host_info
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_ray_accelerator_kwargs

from .actor_group import RayTrainGroup


logger = get_logger(__name__)
ELASTIC_PLACEMENT_TIMEOUT_S = 1800


def baseline_placement_timeout(args) -> float | None:
    """Bound the wait when the baseline competes for stable GPUs."""
    if elastic_rollout_enabled(args) or (args.enable_affinity and genrm_elastic_enabled(args)):
        return ELASTIC_PLACEMENT_TIMEOUT_S
    return None


def _get_head_node_id():
    """Get the head node ID based on the head node IP.

    The head node IP is determined from environment variable SLIME_HOST_IP or
    from get_host_info(). Returns the Ray NodeID (hex string) for use with
    NodeAffinitySchedulingStrategy.
    """
    # Get the target head IP from environment or auto-detect
    head_ip = Envs.SLIME_HOST_IP
    if not head_ip:
        _, head_ip = get_host_info()
    head_ip = head_ip.strip("[]")

    # Find the node ID that matches the head IP
    nodes = ray.nodes()
    for node in nodes:
        if node.get("Alive", False):
            node_ip = node.get("NodeManagerAddress", "")
            if node_ip == head_ip:
                node_id = node["NodeID"]
                logger.info(f"Found head node: IP={head_ip}, NodeID={node_id}")
                return node_id

    if Envs.SLIME_HOST_IP and head_ip not in ("127.0.0.1", "::1", "localhost", "0.0.0.0", "::"):
        raise RuntimeError(f"Configured SLIME_HOST_IP={head_ip} does not belong to an alive Ray node")

    # Local loopback/wildcard addresses refer to the current node.
    logger.warning(f"Could not find node with IP {head_ip} in ray.nodes(), falling back to current node")
    return ray.get_runtime_context().get_node_id()


@ray.remote
class InfoActor:
    def get_ip_and_gpu_id(self):
        return ray.util.get_node_ip_address(), ray_get_device_ids()[0]

    def get_gpu_placement(self) -> tuple[str, int, str]:
        host, gpu = self.get_ip_and_gpu_id()
        return host, gpu, ray.get_runtime_context().get_node_id()


@ray.remote(num_cpus=0)
def _probe_gpu_placement() -> tuple[str, int, str]:
    return ray.util.get_node_ip_address(), ray_get_device_ids()[0], ray.get_runtime_context().get_node_id()


def sort_key(x: tuple[int, str, int]) -> tuple[list[int], int]:
    _, node_identifier, gpu_id = x
    # Sort by node IP number and then by GPU ID
    try:
        # try to parse it as an IP address.
        ip_address = node_identifier
        node_ip_parts = list(map(int, ip_address.split(".")))
    except ValueError:
        # Try to resolve the hostname to an IP address.
        try:
            ip_address = socket.gethostbyname(node_identifier)
            node_ip_parts = list(map(int, ip_address.split(".")))
        except (socket.gaierror, TypeError):
            # Instead, we convert each character of the original identifier string
            # to its ASCII value. This provides a stable and consistent numerical
            # representation that allows for sorting.
            node_ip_parts = [ord(c) for c in node_identifier]

    return (node_ip_parts, int(gpu_id))


def order_gpu_bundles(placements: list[tuple[str, int, str]]) -> list[tuple[int, str, int, str]]:
    return sorted(
        ((index, *placement) for index, placement in enumerate(placements)), key=lambda row: sort_key(row[:3])
    )


def gpu_bundle(node_group: str | None = None) -> dict[str, int]:
    accelerator = device_utils.get_ray_accelerator_name()
    bundle = {"GPU" if accelerator == "CPU" else accelerator: 1, "CPU": 1}
    if node_group:
        # Keep the marker in the demand even when the group has zero nodes.
        bundle[f"{node_group}_gpu"] = 1
    return bundle


@contextmanager
def probe_gpu_bundles(pg: PlacementGroup, num_bundles: int) -> Iterator[list[ray.ObjectRef]]:
    """Hold one probe per GPU bundle until the caller reads its placement."""
    accelerator_kwargs = (
        {"num_gpus": 1} if device_utils.get_ray_accelerator_name() == "CPU" else get_ray_accelerator_kwargs(1)
    )
    refs = []
    probes = []
    try:
        for index in range(num_bundles):
            probe = InfoActor.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=index
                ),
                **accelerator_kwargs,
            ).remote()
            probes.append(probe)
            refs.append(probe.get_gpu_placement.remote())
        yield refs
    finally:
        for probe in probes:
            try:
                ray.kill(probe)
            except Exception as exc:
                logger.warning(f"Failed to kill InfoActor during cleanup: {exc}")


def _require_node_group_markers(node_group: str, retries: int = 3, retry_delay: float = 2.0) -> None:
    """Raise if the node-group marker resources remain unavailable."""
    required = {f"{node_group}_gpu", f"{node_group}_cpu"}
    last_available: dict = {}
    for attempt in range(retries):
        cluster_resources = ray.cluster_resources()
        last_available = cluster_resources
        missing = {r for r in required if cluster_resources.get(r, 0) <= 0}
        if not missing:
            return
        if attempt < retries - 1:
            logger.warning(
                f"[Affinity] Node-group marker resources {sorted(missing)} not yet present "
                f"(attempt {attempt + 1}/{retries}); retrying in {retry_delay}s..."
            )
            time.sleep(retry_delay)

    missing = sorted(r for r in required if last_available.get(r, 0) <= 0)
    raise RuntimeError(
        f"Node-group affinity is enabled (RELAX_INITIAL_NODE_GROUP='{node_group}'), but the "
        f"required custom marker resources {missing} are not declared anywhere in this cluster. "
        f"Baseline placement groups would hang forever waiting for them. This usually means the "
        f"cluster has no '{node_group}' worker-group declaring '{node_group}_gpu'/'{node_group}_cpu' "
        f"custom resources. Please check your cluster environment; if this cluster intentionally has "
        f"no such marker resources, disable affinity by passing --no-enable-affinity."
    )


def create_placement_group(
    num_gpus: int, node_group_affinity: bool = True, *, timeout: float | None = None
) -> tuple[PlacementGroup, list[int], list[int]]:
    """Create a packed GPU placement group with optional node-group
    affinity."""
    detected_accel = device_utils.get_ray_accelerator_name()
    if detected_accel == "CPU" and timeout is None:
        raise RuntimeError(f"Insufficient GPU resources: {num_gpus} GPUs required but no accelerator is available")
    node_group = os.environ.get("RELAX_INITIAL_NODE_GROUP", "").strip() if node_group_affinity else None
    base_bundle = gpu_bundle(node_group)
    if node_group:
        _require_node_group_markers(node_group)
        base_bundle[f"{node_group}_cpu"] = 1
    pg = placement_group([dict(base_bundle) for _ in range(num_gpus)], strategy="PACK")
    try:
        # Submit the real resource demand before waiting for elastic workers.
        ray.get(pg.ready(), timeout=timeout)
        # The placement group owns these bundles, so one task per GPU suffices.
        accelerator_kwargs = {"num_gpus": 1} if detected_accel == "CPU" else get_ray_accelerator_kwargs(1)
        refs = [
            _probe_gpu_placement.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg, placement_group_bundle_index=index
                ),
                **accelerator_kwargs,
            ).remote()
            for index in range(num_gpus)
        ]
        ordered = order_gpu_bundles(ray.get(refs, timeout=timeout))
    except BaseException as error:
        try:
            remove_placement_group(pg)
        except Exception as exc:
            logger.warning(f"Failed to remove placement group during cleanup: {exc}")
        if isinstance(error, ray.exceptions.GetTimeoutError):
            raise ray.exceptions.GetTimeoutError(
                f"Timed out after {timeout}s waiting for {num_gpus} GPUs in node group {node_group or 'any'}: {error}"
            ) from error
        raise
    for i, (index, host, gpu, _) in enumerate(ordered):
        logger.info(f"  bundle {i:4}, actual_bundle_index: {index:4}, node: {host}, gpu: {gpu}")
    return pg, [row[0] for row in ordered], [row[2] for row in ordered]


def allocate_train_group(
    args, num_gpus, pg, runtime_env=None, role="actor", *, rendezvous_timeout: float | None = None
):
    return RayTrainGroup(
        args=args,
        num_gpus=num_gpus,
        pg=pg,
        num_gpus_per_actor=0.4,
        role=role,
        runtime_env=runtime_env,
        rendezvous_timeout=rendezvous_timeout,
    )


def create_rollout_manager(args, pg, data_source=None, runtime_env=None):
    from .rollout import RolloutManager

    # Get the head node ID to ensure RolloutManager runs on the head node
    # This is critical because the Router binds to the SLIME_HOST_IP address,
    # and other components expect the router to be accessible at the head node's IP
    head_node_id = _get_head_node_id()
    logger.info(f"Scheduling RolloutManager on head node: {head_node_id}")
    require_control_plane_resource_on_node(args, head_node_id)
    # KubeRay heads can advertise zero schedulable CPUs while hosting the control plane.
    zero_cpu_control_plane = any(
        node["NodeID"] == head_node_id and node.get("Alive", False) and node.get("Resources", {}).get("CPU", 0) == 0
        for node in ray.nodes()
    )

    from relax.utils.config_serialization import dehydrate_config

    rollout_manager = RolloutManager.options(
        **with_control_plane_affinity(
            args,
            {
                "num_cpus": 0 if zero_cpu_control_plane else 1,
                "num_gpus": 0,
                "runtime_env": runtime_env,
                "scheduling_strategy": NodeAffinitySchedulingStrategy(
                    node_id=head_node_id,
                    soft=False,  # Hard constraint: must run on the specified node
                ),
            },
        )
    ).remote(dehydrate_config(args), pg, data_source=data_source)

    # Add timeout protection to prevent indefinite blocking during initialization
    # The timeout is set to 120 seconds to allow sufficient time for:

    # Resolve num_rollout. Semantics:
    #   - both set         -> min(num_rollout, num_epoch * rollout_per_epoch)
    #   - only num_epoch   -> num_epoch * rollout_per_epoch
    #   - only num_rollout -> use as-is
    # Offline training pre-resolves num_rollout and num_rollout_per_epoch from its
    # dataset in controller.py before any role is launched; the injected Rollout
    # has no RL global dataset, so trust those values and skip the RL-side
    # computation (which would assert on rollout_global_dataset).
    if is_offline_mode(args):
        num_rollout_per_epoch = getattr(args, "num_rollout_per_epoch", None)
        logger.info(
            f"RolloutManager initialized successfully (offline mode). "
            f"num_rollout_per_epoch={num_rollout_per_epoch} (pre-resolved by controller)."
        )
    else:
        num_rollout_per_epoch = ray.get(
            rollout_manager.get_num_rollout_per_epoch.remote(),
        )
        logger.info(f"RolloutManager initialized successfully. num_rollout_per_epoch: {num_rollout_per_epoch}")

        args.num_rollout_per_epoch = num_rollout_per_epoch
        if args.num_epoch is not None:
            epoch_rollout = num_rollout_per_epoch * args.num_epoch
            args.num_rollout = min(args.num_rollout, epoch_rollout) if args.num_rollout is not None else epoch_rollout
        evaluation_only = (
            args.num_rollout == 0
            and args.debug_rollout_only
            and args.eval_interval is not None
            and not args.skip_eval_before_train
        )
        assert args.num_rollout is not None and (args.num_rollout > 0 or evaluation_only), (
            f"num_rollout resolved to {args.num_rollout}; "
            f"num_rollout_per_epoch={num_rollout_per_epoch}, num_epoch={args.num_epoch}"
        )

    record_run_startup(args)

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="snapshot"))
        ray.get(rollout_manager.check_weights.remote(action="reset_tensors"))

    from relax.utils.config_serialization import can_skip_initial_colocate_weight_sync

    if args.offload_rollout:
        if can_skip_initial_colocate_weight_sync(args):
            logger.info(
                "Skipping initial Rollout offload after startup (colocate step 0 shares identical HF weights "
                "and proceeds directly to rollout)."
            )
        else:
            ray.get(rollout_manager.offload.remote())

    return rollout_manager, num_rollout_per_epoch


def create_genrm_manager(args, pg, runtime_env=None):
    """Create and initialize a single GenRM manager (legacy single-instance
    path).

    Args:
        args: Argument namespace containing genRM configuration
        pg: Placement group for resource allocation
        runtime_env: Optional runtime environment configuration

    Returns:
        Initialized GenRM manager
    """
    from .genrm import GenRMManager

    # `name` (with no explicit namespace) lets user code inside other actors of
    # the same Ray job look this up via ray.get_actor("relax_genrm_manager").
    # Used by custom_reward_post_process_path when GenRM lifecycle is managed
    # from userland. Only safe as a fixed, well-known name because this path
    # is exclusively for the single-instance case (see create_genrm_managers).
    genrm_manager = GenRMManager.options(
        **with_control_plane_affinity(
            args,
            {
                "name": "relax_genrm_manager",
                "num_cpus": 1,
                "num_gpus": 0,
                "runtime_env": runtime_env,
            },
        )
    ).remote(args, pg)

    logger.info("GenRMManager initialized successfully")

    # Offload if requested (for colocated mode)
    if args.offload_rollout:
        logger.info("Offloading GenRM engines (colocated mode)")
        ray.get(genrm_manager.offload.remote())

    return genrm_manager


def create_genrm_managers(args, pg, runtime_env=None):
    """Create and initialize the GenRM manager(s) declared by
    ``args._genrm_instances_resolved``.

    Single-instance configs (the legacy --genrm-model-path path, normalized to
    the sentinel key "__default__") go through ``create_genrm_manager`` so the
    well-known Ray actor name "relax_genrm_manager" keeps working for userland
    lookups. Multi-instance configs (--genrm-instances) launch one manager per
    route key, sharing ``pg`` at non-overlapping GPU offsets, named
    "relax_genrm_manager_{key}" -- there is no single well-known name to
    preserve once more than one instance exists.

    Returns:
        ``{route_key: manager_handle}``.
    """
    import copy

    from .genrm import GenRMManager
    from .multi_instance_orchestrator import start_multi_instance_managers

    instance_specs = args._genrm_instances_resolved
    # Check every route before starting any of the managers.
    for name, spec in instance_specs.items():
        if spec.get("elastic_config") is not None:
            from relax.backends.sglang.sglang_engine import validate_genrm_elastic_topology

            validate_genrm_elastic_topology(args, name, spec["elastic_config"])

    if list(instance_specs.keys()) == ["__default__"]:
        instance_args = copy.copy(args)
        instance_args.genrm_elastic_config = instance_specs["__default__"].get("elastic_config")
        return {"__default__": create_genrm_manager(instance_args, pg, runtime_env=runtime_env)}
    port_window_indices = {key: index for index, key in enumerate(instance_specs)}

    def _build_genrm_manager_args(base_args, key, spec):
        instance_args = copy.copy(base_args)
        instance_args.genrm_model_path = spec["model_path"]
        instance_args.genrm_num_gpus = spec["num_gpus"]
        instance_args.genrm_num_gpus_per_engine = spec["num_gpus_per_engine"]
        instance_args.genrm_engine_config = spec["engine_config"]
        instance_args.genrm_sampling_config = spec["sampling_config"]
        instance_args.genrm_elastic_config = spec.get("elastic_config")
        return instance_args

    def _spawn_genrm_manager(key, instance_args, bundle_offset, spec):
        return GenRMManager.options(
            **with_control_plane_affinity(
                instance_args,
                {
                    "name": f"relax_genrm_manager_{key}",
                    "num_cpus": 1,
                    "num_gpus": 0,
                    "runtime_env": runtime_env,
                },
            )
        ).remote(
            instance_args,
            pg,
            bundle_offset=bundle_offset,
            port_window_index=port_window_indices[key],
        )

    managers = start_multi_instance_managers(
        args=args,
        instance_specs=instance_specs,
        build_manager_args=_build_genrm_manager_args,
        spawn_manager=_spawn_genrm_manager,
        region_offset=0,
    )
    logger.info(f"GenRM managers initialized successfully: instances={list(managers.keys())}")
    return managers
