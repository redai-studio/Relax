# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import asyncio
import concurrent.futures
import copy
import os
import threading
import time
import traceback
from argparse import Namespace
from collections.abc import Sequence
from enum import Enum, IntEnum
from functools import partial
from typing import TYPE_CHECKING, Any, NoReturn

import ray
import transfer_queue as tq
from omegaconf import OmegaConf
from ray import serve
from ray.util.placement_group import remove_placement_group
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy

from relax import utils as relax_utils
from relax.agentic.session.service import (
    deploy_agentic_chat_api_services,
    shutdown_agentic_chat_api_services,
)
from relax.algorithms import algorithm_needs_critic
from relax.backends.fsdp_turbo.checkpoint_publication import checkpoint_saving_enabled
from relax.components.recovery import (
    MAINTENANCE_NAMESPACE,
    ROLE_DRAINED,
    InferenceRecoveryState,
    inference_recovery_enabled,
    supports_inference_recovery,
)
from relax.core.node_group_affinity import (
    elastic_rollout_enabled,
    genrm_elastic_enabled,
    require_control_plane_resource,
    with_control_plane_affinity,
)
from relax.core.optional_roles import GENRM_ROLE, register_extra_roles
from relax.core.registry import ALGOS, ROLES, process_role
from relax.core.service import Service, create_placement_group
from relax.distributed.checkpoint_service.coordinator.service import create_dcs_deployment
from relax.distributed.coordination import ActorStartupGate, PeerStepBarrier, RolloutOffloadBarrier
from relax.engine.rollout.base_types import DatasetStateMismatchError, EvalJudgeError
from relax.engine.sft.bootstrap import resolve_sft_algo_key, resolve_sft_num_rollout, validate_sft_resource
from relax.hot_tune.mode import configure_hot_tune, maintenance_id
from relax.utils import device as device_utils
from relax.utils.async_utils import run, shutdown_async_loop
from relax.utils.data.identity_window_sampler import IdentityWindowSampler
from relax.utils.env import Envs
from relax.utils.fault_events.models import RecoveryEvidence
from relax.utils.fault_events.recovery import GlobalStartup
from relax.utils.health_system import HealthManager
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.opd.opd_utils import (
    maybe_start_managed_opd_teacher,
    set_managed_opd_teacher_on_actor_service,
    shutdown_managed_opd_teacher,
)
from relax.utils.s3_model_loader import (
    cleanup_s3_model_weights_from_shm,
    is_s3_uri,
    prepare_local_model,
    read_s3_model_config,
    remove_stale_s3_model_caches,
)
from relax.utils.tq.config import (
    build_backend_config,
    resolve_mooncake_master_address,
    validate_config,
    validate_mooncake_runtime_contract,
)
from relax.utils.tq.lifecycle import (
    TqHandshakeIsolationError,
    TqInitResult,
    close_tq_owner,
    initialize_tq_with_fallback,
    reap_unusable_tq_controller,
    safe_exception_kind,
    uses_mooncake,
    verify_cluster_attach,
)
from relax.utils.training.ppo_utils import validate_ppo_config
from relax.utils.utils import compute_dp_size, recovery_load_path


if TYPE_CHECKING:
    from relax.utils.autoscaler.config import AutoscalerConfig


def create_data_source_actor(config: Namespace, data_source_cls: Any) -> Any:
    from relax.utils.config_serialization import dehydrate_config

    actor_cls = ray.remote(num_cpus=1)(data_source_cls)
    return actor_cls.options(**with_control_plane_affinity(config)).remote(dehydrate_config(config))


def _needs_rollout_manager_setup(serve_dict: dict) -> bool:
    """Skip rollout_manager wiring in SFT-only mode (no rollout role)."""
    return ROLES.rollout in serve_dict


def _is_colocate(config: Namespace) -> bool:
    """True when actor/rollout (and optionally critic) share GPUs."""
    return not getattr(config, "fully_async", False) and not getattr(config, "hybrid", False)


logger = get_logger(__name__)

ACTOR_ROLLOUT_PG_ROLES = ["actor", "rollout", GENRM_ROLE]
# ``auto`` may resolve to a node-local full checkpoint on a single-node engine,
# while ``runai_streamer`` keeps the model source on raw S3.  Be conservative:
# cleanup is enabled only when the configured plan cannot retain SHM weights.
_S3_MODEL_CLEANUP_SAFE_LOAD_FORMATS = {"dummy", "runai_streamer"}


class ModelCompleteness(IntEnum):
    NONE = 0
    METADATA = 1
    FULL = 2


class ServiceStartupPhase(str, Enum):
    ALLOCATE_RESOURCES = "allocate resources"
    DEPLOY = "deploy"


def _uses_s3_model_prefetch(config: Namespace) -> bool:
    source = getattr(config, "model_source", None)
    return source is not None and is_s3_uri(source.uri)


def _can_overlap_rollout_startup(config: Namespace) -> bool:
    """Only offloaded Megatron and native, fixed-size rollout engines support the startup gate."""
    if config.train_backend != "megatron" or not config.offload_train:
        return False
    if config.rollout_external or config.rollout_engine_class_path:
        return False
    return not elastic_rollout_enabled(config)


def _build_train_start_config(config: Namespace) -> Namespace:
    start_config = copy.copy(config)
    if not _uses_s3_model_prefetch(config):
        return start_config
    try:
        start_config._model_source_config = read_s3_model_config(config)
    except Exception as exc:
        logger.warning(
            "Unable to read remote model config for train START telemetry "
            f"({type(exc).__name__}); continuing without it."
        )
    return start_config


def _require_positive_timeout(value: float, env_name: str) -> float:
    if value <= 0:
        raise ValueError(f"{env_name} must be greater than 0, got {value}")
    return value


def _cleanup_s3_model_weights_on_node(config: Namespace) -> tuple[int, int]:
    return cleanup_s3_model_weights_from_shm(config)


def _current_node_id() -> str:
    return ray.get_runtime_context().get_node_id()


def _remove_stale_s3_model_caches_on_node(config: Namespace) -> tuple[int, int]:
    return remove_stale_s3_model_caches(config)


def _prefetch_s3_model_on_node(config: Namespace, completeness: ModelCompleteness) -> str:
    return prepare_local_model(config, completeness=completeness.name.lower()).path


def _can_cleanup_s3_model_weights(config: Namespace, serve_dict: dict) -> bool:
    model_source = getattr(config, "model_source", None)
    if model_source is None:
        return False
    if getattr(config, "debug_rollout_only", False):
        return False
    has_rollout = any(str(role) == "rollout" for role in serve_dict)
    if not has_rollout:
        return True
    if getattr(config, "rollout_external", False):
        return False
    if getattr(config, "sglang_config", None) is not None:
        return False
    return getattr(config, "sglang_load_format", "auto") in _S3_MODEL_CLEANUP_SAFE_LOAD_FORMATS


def _actor_rollout_pg_roles(config: Namespace) -> list[str]:
    """Roles that share the actor/rollout placement group.

    PPO co-hosts the critic on the same GPUs only when its resource entry
    matches the actor's; otherwise critic runs on its own placement group.
    """
    roles = list(ACTOR_ROLLOUT_PG_ROLES)
    if not algorithm_needs_critic(config):
        return roles
    resource = getattr(config, "resource", None) or {}
    if resource.get("critic") == resource.get("actor"):
        roles.append("critic")
    return roles


class GlobalRestartRequired(RuntimeError):
    def __init__(self, role: str, state: Any) -> None:
        super().__init__(f"Local recovery of {role} requires global restart")
        self.role, self.state = role, state


class Controller:
    _driver_owns_shutdown: bool = False
    _precreated_shared_pg: tuple | None = None

    # Fault observation is optional; class defaults also cover controllers
    # built with ``__new__``.
    _fault_events: Any = None
    _fault_recovery: Any = None
    _fault_rebuild_ready: Any = None

    def __init__(
        self, config: Namespace, runtime_env: dict | None = None, fault_events: Any = None, fault_recovery: Any = None
    ) -> None:
        self._fault_events = fault_events
        self._fault_recovery = fault_recovery
        self.config = config
        configure_hot_tune(config)
        if getattr(config, "train_backend", None) == "fsdp_turbo":
            from relax.backends.fsdp_turbo.checkpoint_metadata import remember_initial_load_policy

            remember_initial_load_policy(config)
        if checkpoint_saving_enabled(config):
            from relax.backends.fsdp_turbo.checkpoint_publication import checkpoint_generation

            config._turbo_checkpoint_generation = checkpoint_generation(config.save)
        # Startup tasks receive this config before TQ selects the backend. A global restart reuses it.
        self._inference_recovery = config.inference_recovery_state = None
        self._terminal_eval_error: EvalJudgeError | None = None
        config.inference_recovery = False
        self.serve_dict = {}
        self._teacher_manager = None
        self._judge_weight_state = None
        # Initialize health management system
        self.runtime_env = {} if runtime_env is None else runtime_env
        self._health_check_enabled = getattr(config, "use_health_check", False)
        self._max_global_restart = getattr(config, "max_global_restart", 3)
        require_control_plane_resource(config)
        self._health_manager = HealthManager(
            check_interval=1.0, config=config, fault_events=fault_events, fault_recovery=fault_recovery
        )
        self._inference_recovery_timeout = _require_positive_timeout(
            Envs.RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT,
            "RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT",
        )
        if not hasattr(self, "_training_wait_done"):
            self._training_wait_done = threading.Event()
        self._training_wait_done.set()
        self._local_recovery_thread: threading.Thread | None = None
        self._local_recovery_role: str | None = None
        if not hasattr(self, "_restarting"):
            self._restarting = False  # Flag to indicate a restart is in progress
        # Keep the synchronization object stable across the self.__init__ call
        # performed by a global restart. Both the restart worker and the main
        # training thread must always refer to the same event generation.
        if not hasattr(self, "_restart_done_event"):
            self._restart_done_event = threading.Event()
        if not hasattr(self, "_restart_lock"):
            self._restart_lock = threading.RLock()
        if not hasattr(self, "_restart_consumed_event"):
            # A HealthChecker snapshot may contain multiple unhealthy roles.
            # Do not let the next callback overwrite this cycle's mode/error
            # until the training thread has consumed its completion signal.
            self._restart_consumed_event = threading.Event()
            self._restart_consumed_event.set()
        if not hasattr(self, "_restart_error"):
            self._restart_error = None
        if not hasattr(self, "_restart_mode"):
            self._restart_mode = None
        # Preserve across __init__ calls during global restart (same pattern as _global_restart_count)
        if not hasattr(self, "_pending_task_refs"):
            self._pending_task_refs: list = []
            self._pending_task_refs_lock = threading.Lock()
        if not hasattr(self, "_global_restart_count"):
            self._global_restart_count = 0
        self._tq_owner = None
        self._tq_legacy_init = False
        self._model_cache_node_bindings: dict[str, tuple[Any, int]] = {}
        self._model_cache_node_ids: set[str] = set()

        # SFT: fill in num_rollout / num_rollout_per_epoch before any actor
        # is launched (RL is resolved later in placement_group.py).
        self._sft_line_offsets_cache = resolve_sft_num_rollout(self.config)

        try:
            if state_name := getattr(config, "_genrm_rollout_state_name", None):
                from relax.distributed.ray.judge_weight_state import create_judge_weight_state

                self._judge_weight_state = create_judge_weight_state(state_name)
                ray.get(self._judge_weight_state.begin_update.remote(), timeout=config.rollout_http_timeout)
            # Agentic shards and data-source actors may read model metadata as
            # soon as they are created, before service prefetch begins.
            self._remove_stale_model_caches_before_startup()

            # Include data-system initialization in the constructor cleanup
            # transaction: a cluster-handshake orchestration error can happen
            # after the owner actor has created global TQ state.
            from relax.distributed.replay_manager import replay_data_manager

            self.requires_clean_shutdown = replay_data_manager.uses_references
            replay_data_manager.start_run()
            # Initialize independent control-plane services (TransferQueue, DCSCoordinator,
            # MetricsService) and colocate GPU placement group in parallel to hide cold-start latency.
            from relax.engine.sft.runtime import is_offline_mode

            self._metrics_service_enabled = getattr(config, "use_metrics_service", False)
            dcs_options = with_control_plane_affinity(config, {"num_cpus": 1})
            can_precreate_shared_pg = (
                getattr(config, "colocate", False)
                and not getattr(config, "hybrid", False)
                and not getattr(config, "debug_train_only", False)
                and not getattr(config, "debug_rollout_only", False)
                and not is_offline_mode(config)
                and not getattr(config, "opd_teacher_model_path", None)
                and not getattr(config, "opd_teacher_load", None)
                and isinstance(getattr(config, "resource", None), dict)
                and "actor" in config.resource
                and "rollout" in config.resource
            )
            if can_precreate_shared_pg:
                actor_gpus = config.resource["actor"][1]
                accel_resource = device_utils.get_ray_accelerator_name()
                if accel_resource == "CPU":
                    accel_resource = "GPU"
                avail_gpus = int(ray.cluster_resources().get(accel_resource, 0))
                if actor_gpus > avail_gpus and not elastic_rollout_enabled(config):
                    can_precreate_shared_pg = False

            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ctrl_pool:
                tq_fut = ctrl_pool.submit(self._initialize_data_system)
                dcs_fut = ctrl_pool.submit(create_dcs_deployment, ray_actor_options=dcs_options)
                metrics_fut = ctrl_pool.submit(self._deploy_metrics_service) if self._metrics_service_enabled else None
                if can_precreate_shared_pg:
                    from relax.distributed.ray.placement_group import baseline_placement_timeout

                    self._precreated_shared_pg = create_placement_group(
                        num_gpus=config.resource["actor"][1],
                        node_group_affinity=config.enable_affinity,
                        timeout=baseline_placement_timeout(config),
                    )
                tq_fut.result()
                self._inference_recovery = self._create_inference_recovery_state()
                self.dcs, self.config.coordinator_url = dcs_fut.result()
                if metrics_fut is not None:
                    metrics_fut.result()

            if self.config.use_agentic_rollout and not self.config.debug_train_only:
                deploy_agentic_chat_api_services(
                    config=self.config,
                    runtime_env=self.runtime_env,
                )
            self._autoscaler_apps: list[str] = []
            try:
                self.register_all_serve()
            except Exception as e:
                self._report_error_to_metrics_service(e)
                raise

            autoscaler_config_path = getattr(config, "autoscaler_config", None)
            if autoscaler_config_path:
                from relax.utils.autoscaler.config import AutoscalerConfig
                from relax.utils.utils import get_serve_url

                rollout_service_url = get_serve_url("/rollout")
                policies = AutoscalerConfig.deployments_from_yaml(autoscaler_config_path, rollout_service_url)
                for name, policy in policies.items():
                    if policy.enabled and policy.genrm_model is not None:
                        models = config._genrm_instances_resolved
                        if policy.genrm_model not in models:
                            raise ValueError(f"Autoscaler '{name}' targets unknown GenRM model '{policy.genrm_model}'")
                    self._deploy_autoscaler_service(name, policy)

            # Start health management with service restart callback
            if self._health_check_enabled:
                self._health_manager.start(
                    on_unhealthy=self._on_service_unhealthy,
                    on_fatal=self._on_service_fatal,
                )
                logger.info("Global health check system enabled")
            else:
                logger.info("Global health check system disabled (use --use-health-check to enable)")
        except BaseException:
            if self._precreated_shared_pg is not None:
                try:
                    remove_placement_group(self._precreated_shared_pg[0])
                except Exception:
                    pass
                self._precreated_shared_pg = None
            if self._driver_owns_shutdown:
                # The entrypoint cleans up this instance under its shutdown watchdog.
                raise
            logger.error("Controller construction failed; closing any initialized TQ state.")
            try:
                if getattr(self, "requires_clean_shutdown", False):
                    self.shutdown()
                else:
                    self._close_data_system()
            except Exception as cleanup_error:  # pragma: no cover - best effort
                logger.warning(
                    f"TQ owner cleanup during failed construction failed ({safe_exception_kind(cleanup_error)})."
                )
            raise

    def _cleanup_s3_model_weights_after_init(self, *, force: bool = False) -> None:
        """Remove policy weight shards after every startup consumer is
        ready."""
        if getattr(self.config, "disable_s3_model_cleanup", False):
            logger.info("S3 model SHM cleanup is disabled")
            return
        if not _uses_s3_model_prefetch(self.config):
            return
        if not force and not _can_cleanup_s3_model_weights(self.config, self.serve_dict):
            logger.info("Keeping S3 model weights in SHM because the rollout load plan may retain SHM-backed weights")
            return

        cleanup_task = ray.remote(num_cpus=0, max_retries=0)(_cleanup_s3_model_weights_on_node)
        refs = []
        alive_node_ids = {node["NodeID"] for node in ray.nodes() if node.get("Alive") and node.get("NodeID")}
        target_node_ids = getattr(self, "_model_cache_node_ids", set()) or alive_node_ids
        for node_id in sorted(target_node_ids & alive_node_ids):
            refs.append(
                cleanup_task.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
                ).remote(self.config)
            )
        if not refs:
            return

        task_timeout = _require_positive_timeout(
            Envs.RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S,
            "RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S",
        )
        terminal_refs, pending_refs = ray.wait(
            refs,
            num_returns=len(refs),
            timeout=task_timeout,
        )
        if pending_refs:
            for ref in pending_refs:
                ray.cancel(ref, force=True)
            cancel_timeout = _require_positive_timeout(
                Envs.RELAX_S3_MODEL_CLEANUP_CANCEL_TIMEOUT_S,
                "RELAX_S3_MODEL_CLEANUP_CANCEL_TIMEOUT_S",
            )
            _, uncancelled_refs = ray.wait(
                pending_refs,
                num_returns=len(pending_refs),
                timeout=cancel_timeout,
            )
            if uncancelled_refs:
                raise TimeoutError(
                    "S3 model SHM cleanup timed out and cancellation did not reach "
                    f"{len(uncancelled_refs)} of {len(pending_refs)} pending node tasks"
                )
            raise TimeoutError(
                f"S3 model SHM cleanup timed out with {len(pending_refs)} of {len(refs)} node tasks pending"
            )
        results = ray.get(terminal_refs)
        removed_files = sum(result[0] for result in results)
        removed_bytes = sum(result[1] for result in results)
        logger.info(
            f"S3 model SHM cleanup completed on {len(results)} nodes: "
            f"removed_files={removed_files}, removed_bytes={removed_bytes}"
        )

    def _initialize_data_system(self):
        algo_key = resolve_sft_algo_key(self.config)
        from relax.engine.sft.runtime import is_i2i_sft

        if getattr(self.config, "train_backend", "megatron") == "fsdp_turbo":
            # TQ consumers fetch only their FSDPTurbo dp_rank, so shard by the turbo plan's dp size.
            from relax.backends.fsdp_turbo.turbo_config_utils import get_turbo_dp_size

            dp_size = get_turbo_dp_size(self.config)
        else:
            dp_size = compute_dp_size(self.config)
        required_node_resources = with_control_plane_affinity(self.config).get("resources", {})
        required_node_resource = next(iter(required_node_resources), None)
        use_sft_prepack = algo_key == "sft" and getattr(self.config, "sft_async_prepack", False)
        from relax.backends.fsdp_turbo.turbo_config_utils import length_round_sampler

        round_sampler = length_round_sampler(self.config, algo_key, dp_size)
        if round_sampler is not None:
            sampler = round_sampler
            logger.info("Using LengthSortedRoundSampler with dp_size=%s", dp_size)
        elif (
            getattr(self.config, "fully_async", False)
            and getattr(self.config, "use_dynamic_batch_size", False)
            and not (getattr(self.config, "hybrid", False) and getattr(self.config, "balance_data", False))
            and not use_sft_prepack
        ):
            sampler = IdentityWindowSampler(
                dp_size=dp_size,
                placement="streaming",
                balance_unit_multiplier=self.config.n_samples_per_prompt,
            )
            logger.info("Using IdentityWindowSampler (fully_async + dynamic batch)")
        elif is_i2i_sft(self.config):
            sampler = IdentityWindowSampler(dp_size=dp_size, placement="sequential")
        elif algo_key == "sft":
            from relax.utils.data.wholepack import WholepackSampler, config_contract, enabled

            if enabled(self.config):
                capacity, pad_size = config_contract(self.config)
                sampler = WholepackSampler(
                    n_samples_per_prompt=self.config.n_samples_per_prompt,
                    dp_size=dp_size,
                    capacity=capacity,
                    pad_size=pad_size,
                    tp_size=self.config.tensor_model_parallel_size,
                    global_batch_size=self.config.global_batch_size,
                )
            else:
                from relax.utils.data.sft_dp_balance import build_sft_sampler

                sampler = build_sft_sampler(self.config, dp_size)
            logger.info(f"Using {type(sampler).__name__} with dp_size={dp_size}")
        elif getattr(self.config, "balance_data", False):
            sampler = IdentityWindowSampler(dp_size=dp_size, placement="balanced")
            logger.info(f"Using IdentityWindowSampler with balanced row placement, dp_size={dp_size}")
        else:
            sampler = IdentityWindowSampler(dp_size=dp_size, placement="sequential")
            logger.info(f"Using IdentityWindowSampler with sequential row placement, dp_size={dp_size}")

        controller_config = {
            "sampler": sampler,
            "polling_mode": True,
            "required_node_resource": required_node_resource,
        }
        if (owner_timeout := getattr(self.config, "tq_owner_metadata_timeout", None)) is not None:
            controller_config["owner_metadata_timeout"] = owner_timeout
        backend_config = self._resolve_tq_backend()
        if "SimpleStorage" in backend_config:
            backend_config["SimpleStorage"]["required_node_resource"] = required_node_resource
        tq_config = OmegaConf.create(
            {
                "controller": controller_config,
                "backend": backend_config,
            },
            flags={"allow_objects": True},
        )

        if getattr(self.config, "tq_rdma_mode", "off") == "off":
            # Preserve the upstream SimpleStorage ownership model: the first
            # tq.init runs inside Controller and no _TransferQueueOwner actor
            # is created.  Lifecycle hardening still applies: the F10 reaper
            # removes a provably half-initialised controller, worker attaches
            # use a 60-second default deadline, and constructor failure closes
            # any legacy tq.init completed by this process.
            reap_unusable_tq_controller()
            self._tq_owner = None
            self._tq_legacy_init = True
            self.config.tq_config = tq.init(conf=tq_config) or tq_config
            logger.info("[dataplane] backend=SimpleStorage (default in-process init, no owner actor)")
            return

        fallback_config = None
        if backend_config.get("storage_backend") == "MooncakeStore":
            from relax.utils.tq.config import build_simple_storage_config

            fallback_config = OmegaConf.create(
                {
                    "controller": controller_config,
                    "backend": build_simple_storage_config(
                        total_storage_size=None,
                        num_data_storage_units=self.config.num_data_storage_units,
                    ),
                },
                flags={"allow_objects": True},
            )
            fallback_config.backend.SimpleStorage.required_node_resource = required_node_resource

        init_result = initialize_tq_with_fallback(
            tq_config,
            mode=getattr(self.config, "tq_rdma_mode", "off"),
            fallback_conf=fallback_config,
        )
        # The owner becomes this Controller's cleanup responsibility before
        # the cluster handshake.  Otherwise a driver-side scheduling error can
        # escape while ``self._tq_owner`` is still None and orphan global TQ
        # state during constructor failure.
        self._tq_owner = init_result.owner
        if uses_mooncake(init_result.config):
            init_result = self._confirm_mooncake_attach(init_result, fallback_config)
        self._tq_owner = init_result.owner
        self.config.tq_config = init_result.config
        if init_result.fallback_reason:
            logger.warning(f"[dataplane] effective backend=SimpleStorage fallback={init_result.fallback_reason}")
        logger.info("[dataplane] controller ownership=owner")

    def _confirm_mooncake_attach(self, init_result: TqInitResult, fallback_config) -> TqInitResult:
        """Validate Mooncake attach/setup on every alive Ray node.

        There is no static ``/sys`` probe.  TQ clients live in Ray Serve
        replicas and 0-CPU actors with no placement binding, so they may land
        on any alive node, and a worker-side ``tq.init`` has no timeout of its
        own.  Each alive node therefore performs a bounded attach with the
        stored config, confirms a Mooncake manager whose client is configured
        for RDMA, and detaches.  This is configuration/setup evidence, not
        negotiated-transport or wire proof.
        Failures are aggregated here so ``auto`` converges the whole job on one
        backend instead of failing a single replica mid-deployment.

        On failure the Mooncake state created for this attempt is torn down
        *before* any SimpleStorage initialisation: a surviving half-initialised
        controller would make the next ``tq.init`` poll forever (F10).
        """

        def _close_owned_attempt() -> None:
            # Retain the handle if teardown fails.  The constructor's outer
            # cleanup boundary can then retry instead of losing the only
            # reference to possibly live process-global TQ state.
            close_tq_owner(init_result.owner)
            self._tq_owner = None

        try:
            failures = verify_cluster_attach(init_result.config)
        except TqHandshakeIsolationError:
            _close_owned_attempt()
            raise RuntimeError(
                "Mooncake attach handshake workers could not be confirmed stopped; global fallback is unsafe"
            ) from None
        except Exception as error:
            # Defensive boundary: verify_cluster_attach normally converts
            # driver failures into stable summaries.  An unexpected exception
            # still must not strand the owner created for this attempt.
            _close_owned_attempt()
            raise RuntimeError(
                f"Mooncake attach handshake orchestration failed ({safe_exception_kind(error)})"
            ) from None
        if not failures:
            logger.info("[dataplane] Mooncake attach handshake passed on all alive nodes.")
            return init_result

        detail = "; ".join(failures)
        mode = getattr(self.config, "tq_rdma_mode", "off")
        if mode != "auto" or fallback_config is None:
            # ``required`` must fail loudly after cleaning this job's owner.
            _close_owned_attempt()
            raise RuntimeError(
                f"Mooncake attach handshake reported {len(failures)} failure(s) (--tq-rdma-mode={mode}): {detail}"
            )

        logger.warning(
            f"[dataplane] Mooncake attach handshake reported {len(failures)} failure(s) ({detail}); "
            "closing Mooncake state and converging the whole job to SimpleStorage."
        )
        # A cleanup failure leaves global TQ state unknown, so it must propagate
        # instead of starting SimpleStorage on top of a possibly dirty cluster.
        _close_owned_attempt()
        fallback_result = initialize_tq_with_fallback(fallback_config, mode="auto")
        self._tq_owner = fallback_result.owner
        return TqInitResult(
            config=fallback_result.config,
            owner=fallback_result.owner,
            fallback_reason=f"attach_handshake_failed:{len(failures)}_failures",
        )

    def _resolve_tq_backend(self) -> dict:
        """Resolve the TransferQueue ``backend`` config dict.

        This method only validates *configuration*: the requested mode, the
        TransferQueue correctness contract, the master endpoint and the segment
        capacity.  It deliberately performs no hardware capability probe -- a
        ``/sys`` scan cannot see which nodes the scheduler will actually use,
        and host-RDMA capability is established afterwards by the real attach
        handshake in :meth:`_confirm_mooncake_attach`.

        SimpleStorage is always built unbounded (see
        :func:`~relax.utils.tq.config.build_simple_storage_config`).

        ``off`` retains the previous SimpleStorage and ownership semantics.  For
        ``auto``/``required``, any unmet precondition either falls back to
        SimpleStorage (``auto``) or fails fast (``required``).
        """
        # 1. Validate the requested mode. A malformed mode is a configuration
        #    error, never a reason to silently run on SimpleStorage.
        errors = validate_config(self.config)
        if errors:
            raise ValueError("Invalid TransferQueue RDMA configuration:\n  " + "\n  ".join(errors))

        mode = getattr(self.config, "tq_rdma_mode", "off")

        def _simple_storage() -> dict:
            from relax.utils.tq.config import build_simple_storage_config

            return build_simple_storage_config(
                total_storage_size=None,
                num_data_storage_units=self.config.num_data_storage_units,
            )

        def _fall_back_or_raise(reason: str, error: Exception) -> dict:
            """Every unmet host-RDMA precondition funnels through here.

            ``auto`` converges the whole job on SimpleStorage; ``required`` re-
            raises so an operator who demanded RDMA never runs silently
            downgraded.
            """
            if mode != "auto":
                raise RuntimeError(f"--tq-rdma-mode={mode} but {reason}: {error}") from None
            logger.warning(f"[dataplane] {reason}; auto fallback to SimpleStorage: {error}")
            return _simple_storage()

        # 2. SimpleStorage short-circuit (default, zero behavior change).
        if mode == "off":
            return _simple_storage()

        # 3. Configuration preconditions for the host-RDMA path.
        device = getattr(self.config, "tq_rdma_device", "")
        try:
            validate_mooncake_runtime_contract()
        except RuntimeError as e:
            return _fall_back_or_raise(
                "the installed TransferQueue does not satisfy the Mooncake correctness contract", e
            )
        try:
            master_address = resolve_mooncake_master_address()
        except RuntimeError as e:
            # A missing/invalid MC_MASTER_ADDRESS makes MooncakeStore
            # unreachable for the whole job, so it degrades like any other
            # unmet precondition rather than aborting an ``auto`` run.
            return _fall_back_or_raise("the Mooncake master endpoint is not configured", e)

        # 4. Build the backend dict.  Capacity validation reports an
        #    insufficient segment via ``cap_error``, but it can also *raise* for
        #    an unusable capacity input (garbage
        #    ``RELAX_TQ_GLOBAL_SEGMENT_SIZE_GB``, missing ``seq_length``); both
        #    are configuration failures and must degrade identically.
        try:
            backend_dict, cap_error = build_backend_config(
                self.config,
                device=device,
                master_address=master_address,
            )
        except RuntimeError as e:
            return _fall_back_or_raise("the segment-capacity configuration is unusable", e)
        if cap_error:
            return _fall_back_or_raise("segment capacity insufficient", RuntimeError(cap_error))

        # 5. One startup line stating what was requested and what will run. The
        #    effective transport is only confirmed once the cluster-wide attach
        #    handshake passes.
        device_selection = "explicit" if device else "auto"
        logger.info(f"[dataplane] requested: rdma_mode={mode} device_selection={device_selection}")
        logger.info(
            f"[dataplane] backend=MooncakeStore protocol=rdma device_selection={device_selection} (pending handshake)"
        )
        return backend_dict

    def _close_data_system(self, *, restarting: bool = False) -> None:
        from relax.distributed.replay_manager import replay_data_manager

        try:
            if restarting:
                replay_data_manager.prepare_restart(self.runtime_env)
            else:
                replay_data_manager.finish_run()
        finally:
            self._close_transfer_queue()

    def _close_transfer_queue(self) -> None:
        """Tear down the data system.

        Default in-process path keeps upstream's plain ``tq.close()``;
        owner-mediated runs delegate to
        :func:`relax.utils.tq.lifecycle.close_tq_owner`.
        """
        if self._tq_legacy_init:
            self._tq_legacy_init = False
            tq.close()
            return
        close_tq_owner(self._tq_owner)
        self._tq_owner = None

    def _deploy_metrics_service(self):
        """Deploy the MetricsService as a lightweight Ray Serve deployment.

        The metrics service runs on CPU only, collecting and forwarding metrics
        to configured backends (TensorBoard, W&B, ClearML). It must be deployed
        before other services so they can connect to it during initialization.
        """
        from relax.utils.config_serialization import dehydrate_config
        from relax.utils.metrics.service import MetricsService

        deployment = MetricsService.options(
            ray_actor_options=with_control_plane_affinity(self.config, {"num_cpus": 1})
        ).bind(
            healthy=self._health_manager.status,
            pg=None,
            config=dehydrate_config(self.config, strip_torch=True),
            role="metrics",
        )
        serve.run(deployment, name="metrics", route_prefix="/metrics")
        logger.info("MetricsService deployed at /metrics")

    def _deploy_autoscaler_service(self, name: str, policy: "AutoscalerConfig") -> None:
        """Start a policy after its inference service is available."""
        from relax.utils.autoscaler.autoscaler_service import AutoscalerService

        deployment = AutoscalerService.options(
            ray_actor_options=with_control_plane_affinity(self.config, {"num_cpus": 1})
        ).bind(
            healthy=self._health_manager.status,
            pg=None,
            autoscaler_config=policy,
            role="autoscaler",
        )
        handle = serve.run(deployment, name=name, route_prefix=f"/{name}")
        self._autoscaler_apps.append(name)
        logger.info("AutoscalerService deployed at /%s", name)

        try:
            handle.start.remote()
            logger.info("AutoscalerService started successfully")
        except Exception as e:
            logger.exception(f"Failed to start AutoscalerService: {e}")
            self._report_error_to_metrics_service(e)
            raise

    def _cancel_pending_tasks(self) -> None:
        """Cancel all pending service task handles to unblock the main thread.

        Must be called BEFORE ray.shutdown() during global restart. Without
        this, the main thread remains blocked awaiting ObjectRefs that become
        dangling after ray.shutdown(), causing a fatal C++ crash:
        ``TryReadObjectRefStream API can be used only when the stream has been
        created and not removed.``

        Ray Serve task handles expose ``cancel()``; ObjectRefs require
        ``ray.cancel()``. Use the appropriate API for each handle and report
        cancellation failures, which can block restart recovery.
        """
        with self._pending_task_refs_lock:
            refs_to_cancel = list(self._pending_task_refs)
            self._pending_task_refs.clear()

        if not refs_to_cancel:
            return

        logger.info(f"[Global Restart] Cancelling {len(refs_to_cancel)} pending task ref(s)...")
        cancelled = 0
        for ref in refs_to_cancel:
            try:
                # DeploymentResponse / DeploymentResponseGenerator carry their own
                # cancel(); plain ObjectRefs go through ray.cancel().
                if isinstance(ref, ray.ObjectRef):
                    ray.cancel(ref, force=False)
                elif hasattr(ref, "cancel"):
                    ref.cancel()
                else:
                    logger.warning(
                        f"[Global Restart] Don't know how to cancel {type(ref).__name__}; "
                        "the main thread may stay blocked in run_all_services()"
                    )
                    continue
                cancelled += 1
            except Exception as e:
                # Cancellation failures must remain visible because they can block restart recovery.
                logger.warning(f"[Global Restart] Failed to cancel {type(ref).__name__} (may already be done): {e!r}")
        logger.info(f"[Global Restart] Cancelled {cancelled}/{len(refs_to_cancel)} pending task ref(s)")

    def _consume_restart_cycle(self) -> tuple[str, BaseException | None]:
        """Snapshot one completed restart before acknowledging its
        generation."""
        with self._restart_lock:
            self._restart_done_event.clear()
            restart_mode = self._restart_mode or "unknown"
            restart_error = self._restart_error

            # Commit all state changes for this cycle before publishing the
            # acknowledgement. After set(), the health checker may immediately
            # start the next generation and own these fields.
            self._restarting = False
            self._restart_mode = None
            self._restart_consumed_event.set()
        return restart_mode, restart_error

    def _on_service_unhealthy(self, role: str) -> None:
        """Callback when a service becomes unhealthy. Initiates service
        restart.

        Args:
            role: Service role name that became unhealthy.
        """
        self.restart_serve(role, expected_state=self._inference_recovery, from_health_check=True)

    def _on_service_fatal(self, role: str, error_msg: str) -> None:
        """Callback when a service reports a fatal (non-recoverable) error.

        Runs immediately before the HealthChecker calls ``os._exit(1)`` — used
        to push the error to the metrics service for Apprise so the operator
        gets a notification before the process dies.
        """
        logger.error(f"Fatal error from service '{role}': {error_msg}")
        try:
            self._report_error_to_metrics_service(RuntimeError(f"{role}: {error_msg}"))
        except Exception as e:
            logger.warning(f"Failed to report fatal error to metrics service: {e}")

    def _create_service_task(
        self,
        role: str,
        cls: Any,
        num_gpus: int,
        data_source: Any,
        shared_pgs: dict[str, tuple] | None = None,
        *,
        defer_deploy: bool = False,
    ) -> tuple[str, Service | None, str | None]:
        """Allocate a service and optionally deploy it in the same task."""
        try:
            service_config = self.config
            if role == "sft" and getattr(self, "_sft_line_offsets_cache", None) is not None:
                service_config = copy.copy(self.config)
                service_config._sft_line_offsets_cache = self._sft_line_offsets_cache
            elif role == "rollout" and getattr(self.config, "opd_teacher_delta_dir", None):
                # Only rollout workers need this live Ray handle.
                service_config = copy.copy(self.config)
                service_config._opd_shared_teacher_manager = self._teacher_manager[0]
            service = Service(
                cls,
                role=role,
                healthy=self._health_manager.status,
                config=service_config,
                num_gpus=num_gpus,
                data_source=data_source,
                actor_rollout_pgs=shared_pgs.get(role) if shared_pgs else None,
                defer_deploy=True,
                runtime_env=self.runtime_env,
            )
        except Exception as e:
            logger.exception(f"Failed to create service {role}: {e}")
            return role, None, str(e)

        if not defer_deploy:
            return self._deploy_service_task(role, service)

        abort = getattr(self, "_startup_abort_event", None)
        if abort is not None and abort.is_set():
            self._cleanup_aborted_service(role, service, deploy=False)
            return role, None, "startup phase aborted"
        return role, service, None

    def _deploy_service_task(self, role: str, service: Service) -> tuple[str, Service | None, str | None]:
        try:
            if self._startup_abort_event.is_set():
                self._cleanup_aborted_service(role, service, deploy=False)
                return (role, None, "startup phase aborted")
            service.deploy()
            if self._startup_abort_event.is_set():
                self._cleanup_aborted_service(role, service, deploy=True)
                return (role, None, "startup phase aborted")
            return (role, service, None)
        except Exception as e:
            logger.exception(f"Failed to deploy service {role}: {e}")
            return (role, service, str(e))

    def _run_service_phase(
        self,
        phase: ServiceStartupPhase,
        task: Any,
        task_args: list[tuple],
    ) -> dict[Any, Service]:
        """Run tasks in order, or consume parallel results as they finish."""
        if not task_args:
            return {}
        if not hasattr(self, "_startup_abort_event"):
            self._startup_abort_event = threading.Event()
        self._startup_abort_event.clear()
        services = {}
        if not self.config.fully_async:
            logger.info(f"Using serial service {phase.value} mode (fully_async=False)")
            for args in task_args:
                role, service, error = task(*args)
                if error is not None:
                    self._abort_service_phase(phase, services, (role, service, error))
                services[role] = service
            return services

        logger.info(f"Using parallel service {phase.value} mode with {len(task_args)} services")
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(task_args))
        try:
            pending = {executor.submit(task, *args): args[0] for args in task_args}
            for future in concurrent.futures.as_completed(pending):
                role = pending.pop(future)
                try:
                    role, service, error = future.result()
                except Exception as exc:
                    service, error = None, str(exc)
                if error is not None:
                    self._abort_service_phase(phase, services, (role, service, error), pending)
                services[role] = service
            return services
        finally:
            # A sibling may still be blocked in serve.run() during teardown.
            executor.shutdown(wait=False, cancel_futures=True)

    def _abort_service_phase(
        self,
        phase: ServiceStartupPhase,
        services: dict[str, Service],
        failure: tuple[str, Service | None, str | None],
        pending: dict[concurrent.futures.Future, str] | None = None,
    ) -> NoReturn:
        """Cancel outstanding work and roll back every completed service."""
        self._startup_abort_event.set()
        role, service, error = failure
        failed_services = {role: service} if service is not None else {}
        for future, sibling in (pending or {}).items():
            if not future.done():
                future.cancel()
                if phase == ServiceStartupPhase.DEPLOY:
                    try:
                        serve.delete(sibling)
                    except Exception as exc:
                        logger.warning(f"[{sibling}] Failed to cancel deployment during phase abort: {exc}")
                continue
            try:
                name, peer, peer_error = future.result()
            except Exception:
                continue
            if peer is None:
                continue
            if peer_error is None:
                services[name] = peer
            else:
                failed_services[name] = peer

        self._rollback_services(phase, services, failed_services)
        raise RuntimeError(f"Failed to {phase.value} service {role}: {error}")

    def _rollback_services(
        self, phase: ServiceStartupPhase, services: dict[str, Service], failed_services: dict[str, Service]
    ) -> None:
        # Only deployed services have handles that shutdown() can dispose.
        if phase == ServiceStartupPhase.DEPLOY:
            self.serve_dict.update(services)
            for role, service in failed_services.items():
                self._cleanup_aborted_service(role, service, deploy=True)
            return
        seen_pgs = set()
        for role, service in {**services, **failed_services}.items():
            pgs = getattr(service, "pgs", None)
            if pgs is None or getattr(service, "_is_shared_pgs", False):
                continue
            pg = pgs[0] if isinstance(pgs, tuple) else pgs
            if id(pg) in seen_pgs:
                continue
            seen_pgs.add(id(pg))
            try:
                remove_placement_group(pg)
            except Exception as e:
                logger.warning(f"[{role}] Failed to release placement group during phase abort: {e}")

    def _cleanup_aborted_service(self, role: Any, service: Service, *, deploy: bool) -> None:
        """Release resources for a service that finished after startup
        abort."""
        if deploy:
            try:
                service._stop_heartbeat_thread()
            except Exception as e:
                logger.warning(f"[{role}] Failed to stop heartbeat during phase abort: {e}")
            if str(role) == "rollout" and getattr(service, "_deployed", False):
                try:
                    rollout_manager = run(service.get_rollout_manager())
                    ray.get(rollout_manager.dispose.remote(), timeout=30)
                except Exception as e:
                    logger.warning(f"[{role}] Failed to dispose rollout manager during phase abort: {e}")
            try:
                serve.delete(role)
            except Exception as e:
                logger.warning(f"[{role}] Failed to delete deployment during phase abort: {e}")
        if getattr(service, "_is_shared_pgs", False):
            return
        pgs = getattr(service, "pgs", None)
        if pgs is None:
            return
        pg = pgs[0] if isinstance(pgs, tuple) else pgs
        try:
            remove_placement_group(pg)
        except Exception as e:
            logger.warning(f"[{role}] Failed to release placement group during phase abort: {e}")

    def _deploy_colocated(self, actor: Service, rollout: Service) -> dict[str, Service]:
        """Let rollout prepare on CPU, but publish the actor result before engine init."""
        gate = ActorStartupGate.remote()
        rollout.config = copy.copy(rollout.config)
        rollout.config._actor_ready = gate.wait.remote()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            actor_error = "Actor deployment interrupted"
            try:
                rollout_future = executor.submit(self._deploy_service_task, rollout.role, rollout)
                # Observe actor first even if rollout preparation fails early.
                actor_result = self._deploy_service_task(actor.role, actor)
                _, _, actor_error = actor_result
            finally:
                # Release rollout before the executor joins its thread, even on interruption.
                if actor_error is not None:
                    self._startup_abort_event.set()
                gate.finish.remote(actor_error)

        if actor_error is not None:
            self._abort_service_phase(ServiceStartupPhase.DEPLOY, {}, actor_result, {rollout_future: rollout.role})
        rollout_result = rollout_future.result()
        if rollout_result[2] is not None:
            self._abort_service_phase(ServiceStartupPhase.DEPLOY, {actor.role: actor}, rollout_result)
        return {actor.role: actor, rollout.role: rollout}

    def _start_services(
        self, roles: list[tuple], shared_pg: tuple | None = None, shared_roles: Sequence[str] = ()
    ) -> list[Any]:
        """Prepare placement groups up front only for S3 prefetch or colocated startup."""
        create = self._create_service_task
        if shared_pg is not None:
            create = partial(create, shared_pgs=dict.fromkeys(shared_roles, shared_pg))

        prefetch_refs = []
        prepare = partial(create, defer_deploy=True)
        if _uses_s3_model_prefetch(self.config):
            prepared = self._run_service_phase(ServiceStartupPhase.ALLOCATE_RESOURCES, prepare, roles)
            prefetch_refs = self._start_model_prefetch({role: service.pgs for role, service in prepared.items()})
            services = self._run_service_phase(
                ServiceStartupPhase.DEPLOY, self._deploy_service_task, list(prepared.items())
            )
        elif (
            shared_pg is not None
            and not self.config.fully_async
            and [role for role, *_ in roles] == ["actor", "rollout"]
            and _can_overlap_rollout_startup(self.config)
        ):
            prepared = self._run_service_phase(ServiceStartupPhase.ALLOCATE_RESOURCES, prepare, roles)
            services = self._deploy_colocated(prepared["actor"], prepared["rollout"])
        else:
            services = self._run_service_phase(ServiceStartupPhase.DEPLOY, create, roles)

        self.serve_dict.update(services)
        return prefetch_refs

    @staticmethod
    def _policy_model_completeness(
        config: Namespace,
        role: Any,
        *,
        shares_actor_pg: bool,
    ) -> ModelCompleteness:
        role_name = str(role)
        if role_name in {"actor", "critic", "reference", "actor_fwd"}:
            return ModelCompleteness.FULL
        if role_name != "rollout" or getattr(config, "rollout_external", False):
            return ModelCompleteness.NONE
        if getattr(config, "sglang_config", None) is not None:
            return ModelCompleteness.FULL
        load_format = getattr(config, "sglang_load_format", "auto")
        if load_format == "dummy":
            return ModelCompleteness.METADATA
        if load_format == "runai_streamer":
            return ModelCompleteness.NONE
        if load_format == "auto":
            return ModelCompleteness.FULL if shares_actor_pg else ModelCompleteness.NONE
        return ModelCompleteness.FULL

    def _remove_stale_model_caches_before_startup(self) -> None:
        """Finish stale-cache removal before any model consumer can start."""
        if not _uses_s3_model_prefetch(self.config):
            return

        cleanup_task = ray.remote(num_cpus=0, max_retries=0)(_remove_stale_s3_model_caches_on_node)
        accelerator = device_utils.get_ray_accelerator_name()
        cleanup_node_ids = sorted(
            node["NodeID"]
            for node in ray.nodes()
            if node.get("Alive") and node.get("NodeID") and float(node.get("Resources", {}).get(accelerator, 0)) > 0
        )
        cleanup_refs = [
            cleanup_task.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
            ).remote(self.config)
            for node_id in cleanup_node_ids
        ]
        if cleanup_refs:
            ray.get(cleanup_refs)

    def _start_model_prefetch(self, service_pgs: dict[Any, Any]) -> list[Any]:
        source = getattr(self.config, "model_source", None)
        if source is None or not is_s3_uri(source.uri):
            return []

        probe = ray.remote(num_cpus=0, max_retries=0)(_current_node_id)
        role_nodes: dict[Any, set[str]] = {}
        seen_pgs: dict[int, set[str]] = {}
        for role, pgs in service_pgs.items():
            if pgs is None:
                role_nodes[role] = set()
                continue
            pg, bundle_indices, _gpu_ids = pgs
            if id(pg) not in seen_pgs:
                refs = [
                    probe.options(
                        scheduling_strategy=PlacementGroupSchedulingStrategy(
                            placement_group=pg,
                            placement_group_bundle_index=bundle_index,
                        )
                    ).remote()
                    for bundle_index in bundle_indices
                ]
                resolved_node_ids = ray.get(refs)
                node_ids = set(resolved_node_ids)
                seen_pgs[id(pg)] = node_ids
                for node_id, bundle_index in zip(resolved_node_ids, bundle_indices, strict=True):
                    self._model_cache_node_bindings.setdefault(node_id, (pg, bundle_index))
            role_nodes[role] = seen_pgs[id(pg)]

        actor_pgs = next((pgs for role, pgs in service_pgs.items() if str(role) == "actor"), None)
        node_completeness: dict[str, ModelCompleteness] = {}
        for role, node_ids in role_nodes.items():
            role_pgs = service_pgs[role]
            shares_actor_pg = actor_pgs is not None and role_pgs is not None and role_pgs[0] is actor_pgs[0]
            completeness = self._policy_model_completeness(
                self.config,
                role,
                shares_actor_pg=shares_actor_pg,
            )
            if completeness == ModelCompleteness.NONE:
                continue
            for node_id in node_ids:
                node_completeness[node_id] = max(
                    completeness,
                    node_completeness.get(node_id, ModelCompleteness.NONE),
                )

        self._model_cache_node_ids = set(node_completeness)

        prefetch_task = ray.remote(num_cpus=0, max_retries=0)(_prefetch_s3_model_on_node)
        return [
            prefetch_task.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=self._model_cache_node_bindings[node_id][0],
                    placement_group_bundle_index=self._model_cache_node_bindings[node_id][1],
                )
            ).remote(self.config, completeness)
            for node_id, completeness in node_completeness.items()
        ]

    def _validate_gpu_resources(self, roles_to_create, colocate, actor_rollout_pg_roles):
        """Validate that the cluster has enough GPUs before creating placement
        groups.

        In colocate mode, roles in actor_rollout_pg_roles share one placement group,
        so only the max GPU count among them is needed. In non-colocate (fully_async)
        mode, each role gets its own placement group and GPUs are summed.

        Raises:
            RuntimeError: If the cluster does not have enough GPUs.
        """
        if colocate:
            shared_gpu = 0
            independent_gpu = 0
            for role, _cls, num_gpus, _ds in roles_to_create:
                if role in actor_rollout_pg_roles:
                    shared_gpu = max(shared_gpu, num_gpus)
                else:
                    independent_gpu += num_gpus
            total_required = shared_gpu + independent_gpu
        else:
            total_required = sum(num_gpus for _, _, num_gpus, _ in roles_to_create)

        cluster_resources = ray.cluster_resources()
        accel_resource = device_utils.get_ray_accelerator_name()
        if accel_resource == "CPU":
            accel_resource = "GPU"
        total_available = int(cluster_resources.get(accel_resource, 0))

        logger.info(
            f"Resource validation: required GPUs={total_required}, cluster GPUs={total_available}, colocate={colocate}"
        )

        if total_required > total_available and not elastic_rollout_enabled(self.config):
            role_details = ", ".join(f"{role}={num_gpus}" for role, _, num_gpus, _ in roles_to_create)
            raise RuntimeError(
                f"Insufficient GPU resources: {total_required} GPUs required but only "
                f"{total_available} available in the cluster. "
                f"Role breakdown: [{role_details}]. "
                f"Either add more GPU nodes, reduce GPU allocation per role, "
                f"or switch to colocate mode to share GPUs between actor and rollout."
            )

    def _maybe_resolve_num_rollout(self, roles_to_create):
        # Resolve --num-rollout from --num-epoch here, before any service is
        # deployed: services pickle self.config, so resolving later (inside the
        # Rollout actor) leaves Actor/Critic with num_rollout=None and breaks
        # args.train_iters. SFT is already pre-resolved in __init__, so this only
        # fills the RL "--num-epoch without --num-rollout" case.
        if self.config.num_rollout is not None:
            return
        if getattr(self.config, "num_epoch", None) is None:
            return
        rollout_data_source = None
        for role, _cls, _num_gpus, ds in roles_to_create:
            if str(role) == "rollout" and ds is not None:
                rollout_data_source = ds
                break
        if rollout_data_source is None:
            return
        num_rollout_per_epoch = ray.get(rollout_data_source.lengths.remote()) // self.config.rollout_batch_size
        self.config.num_rollout = num_rollout_per_epoch * self.config.num_epoch
        assert self.config.num_rollout > 0, (
            f"Resolved num_rollout={self.config.num_rollout} from num_epoch={self.config.num_epoch} and "
            f"num_rollout_per_epoch={num_rollout_per_epoch}; check dataset size vs rollout_batch_size."
        )
        logger.info(
            f"Resolved --num-rollout={self.config.num_rollout} from --num-epoch={self.config.num_epoch} "
            f"(num_rollout_per_epoch={num_rollout_per_epoch})"
        )

    def register_all_serve(self):
        validate_ppo_config(self.config)

        teacher_pg, self._teacher_manager = maybe_start_managed_opd_teacher(
            self.config,
            runtime_env=self.runtime_env,
        )

        algo_key = resolve_sft_algo_key(self.config)
        if algo_key not in ALGOS:
            raise ValueError(f"Algorithm key '{algo_key}' not registered in ALGOS. Available: {list(ALGOS.keys())}")
        from relax.core.registry import resolve_algorithm

        algo: dict = resolve_algorithm(self.config)
        ROLES = process_role(self.config)

        # Fail-fast on missing SFT producer role; without this the train
        # workers silently block on TransferQueue forever.
        validate_sft_resource(self.config)
        # Register optional services (e.g., GenRM, SFT-side rollout)
        extra_roles = register_extra_roles(self.config, algo)

        roles_iter = list(ROLES) + extra_roles
        role_names = {str(r) for r in roles_iter}
        # SFT path returns ROLES_SFT_ONLY (no `rollout` attr); rollout may be
        # injected via extra_roles — gate on the unified name set, not the enum.
        actor_rollout_colocate = self.config.colocate and "rollout" in role_names and "actor" in role_names

        roles_to_create = []
        for role in roles_iter:
            cls = algo.get(role)
            if cls is None:
                logger.warning(f"No class registered for role '{role}', skipping")
                continue
            if str(role) == "rollout":
                data_source_cls = load_function(self.config.data_source_path)
                data_source = create_data_source_actor(self.config, data_source_cls)
            else:
                data_source = None
            # Optional roles (e.g. reference) may be absent from resource config
            if role not in self.config.resource:
                logger.warning(
                    f"Role '{role}' not in resource config (available: {list(self.config.resource.keys())}), skipping"
                )
                continue
            num_serves, num_gpus = self.config.resource.get(role)
            assert num_serves == 1, f"Currently only support num_serves=1 for {role}, but received {num_serves=}"
            self._health_manager.mark_healthy(role)
            logger.info(f"Service {role} start creating.")

            roles_to_create.append((role, cls, num_gpus, data_source))

        self._maybe_resolve_num_rollout(roles_to_create)
        relax_utils.report_train_start(_build_train_start_config(self.config))

        actor_rollout_pg_roles = _actor_rollout_pg_roles(self.config)
        self._validate_gpu_resources(roles_to_create, actor_rollout_colocate, actor_rollout_pg_roles)

        if teacher_pg is not None:
            shared_pg = teacher_pg
        elif self._precreated_shared_pg is not None:
            shared_pg = self._precreated_shared_pg
            self._precreated_shared_pg = None
        elif actor_rollout_colocate and not self.config.hybrid:
            from relax.distributed.ray.placement_group import baseline_placement_timeout

            shared_pg = create_placement_group(
                num_gpus=self.config.resource[ROLES.actor][1],
                node_group_affinity=self.config.enable_affinity,
                timeout=baseline_placement_timeout(self.config),
            )
        else:
            shared_pg = None

        model_prefetch_refs = self._start_services(roles_to_create, shared_pg, actor_rollout_pg_roles)
        if model_prefetch_refs:
            ray.get(model_prefetch_refs)
            logger.info(f"S3 model prefetch completed on {len(model_prefetch_refs)} consumer nodes")

        logger.info(f"All {len(self.serve_dict)} services registered successfully: {list(self.serve_dict.keys())}")

    def _report_error_to_metrics_service(self, error: Exception):
        """Report error to metrics service for Apprise notification.

        Args:
            error: The exception that occurred
        """
        if not self._metrics_service_enabled:
            return

        try:
            import requests

            # Get error message and traceback
            error_message = str(error)
            error_traceback = traceback.format_exc()

            # Send to metrics service
            response = requests.post(
                "http://localhost:8000/metrics/log_error",
                json={"error_message": error_message, "error_traceback": error_traceback},
                timeout=5.0,
            )

            if response.status_code == 200:
                logger.info("Error reported to metrics service successfully")
            else:
                logger.warning(f"Failed to report error to metrics service: {response.status_code}")

        except Exception as e:
            logger.error(f"Failed to report error to metrics service: {e}")

    def _shutdown_agentic_rollout_services(self) -> None:
        if not self.config.use_agentic_rollout:
            return
        shutdown_agentic_chat_api_services()

    def _create_inference_recovery_state(self) -> Any:
        """Create this Controller generation's component admission state."""
        config = self.config
        state = None
        tuning = getattr(config, "_hot_tune", None)
        maintenance = tuning and tuning.maintenance_id
        if (
            inference_recovery_enabled(config) or (maintenance and supports_inference_recovery(config))
        ) and not uses_mooncake(config.tq_config):
            max_attempts = 0 if maintenance else Envs.RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS
            if max_attempts < 0:
                raise ValueError("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS must be a non-negative integer")
            options = with_control_plane_affinity(config)
            if maintenance:
                options.update(name=maintenance, namespace=MAINTENANCE_NAMESPACE)
            state = InferenceRecoveryState.options(**options).remote(
                config.fully_async
                and not getattr(config, "hybrid", False)
                and not getattr(config, "true_on_policy_mode", False),
                max_attempts=max_attempts,
                hot_tune_mode=tuning.mode if tuning else None,
            )
        elif maintenance:
            raise ValueError("Role maintenance requires an eligible SimpleStorage GRPO job")
        config.inference_recovery_state = state
        config.inference_recovery = state is not None
        return state

    def _check_inference_recovery(self, state: Any) -> None:
        if self._restarting or state is not self._inference_recovery:
            raise RuntimeError("Global restart has taken over inference recovery")
        if self._terminal_eval_error is not None:
            raise self._terminal_eval_error

    def _recover_inference(self, role: str, state: Any) -> Any:
        """Run on the tracked recovery worker, including the entire rebuild."""
        self._check_inference_recovery(state)
        planned, attempt = ray.get(state.request_recovery.remote(str(role)))
        expected_failures = set() if planned else {str(role)}
        started = time.monotonic()
        deadline = started + self._inference_recovery_timeout
        actor = self.serve_dict["actor"]
        while True:
            self._check_inference_recovery(state)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Old operations did not finish; require global restart")
            status = ray.get(state.snapshot.remote(), timeout=remaining)
            if status["unsafe"] or status["sync"] or set(status["failures"]) != expected_failures:
                raise RuntimeError("Training or inference state changed during recovery")
            if not status["active"]:
                break
            # Release a healthy Fwd already waiting for the original Actor's weights.
            if "actor" not in status["active"] and status["fwd_ready"] and str(role) != "actor_fwd":
                if not ray.get(state.begin_sync.remote(maintenance=True), timeout=remaining):
                    raise RuntimeError("Cannot release the healthy forward receiver")
                remaining = max(0, deadline - time.monotonic())
                sync_step = run(asyncio.wait_for(actor.get_step(), remaining))
                remaining = max(0, deadline - time.monotonic())
                run(
                    asyncio.wait_for(
                        actor.handle.update_weights_fully_async.remote(
                            actor_fwd_only=True, sync_step=sync_step, maintenance=True
                        ),
                        remaining,
                    )
                )
                ray.get(state.end_sync.remote(), timeout=max(0, deadline - time.monotonic()))
            time.sleep(0.05)

        step = run(self._prepare_inference_recovery(role, state, deadline))
        self._check_inference_recovery(state)
        if str(role) == "rollout" and (judge_state := getattr(self, "_judge_weight_state", None)) is not None:
            # A new router may be reachable before the replacement receives weights.
            ray.get(judge_state.begin_update.remote(), timeout=max(0, deadline - time.monotonic()))
        # Cancellation of the waiter must not detach an untracked rebuild thread.
        if planned:
            from relax.hot_tune.maintenance import maintain_role

            maintain_role(
                self.config,
                self.serve_dict,
                str(role),
                state,
                step,
                _is_colocate(self.config),
                lambda: self._check_inference_recovery(state),
            )
        else:
            self.serve_dict[role].rebuild_for_recovery(lambda: self._check_inference_recovery(state))
        self._check_inference_recovery(state)
        generation = run(self._synchronize_inference_recovery(role, state, step, planned=planned))
        response = run(self._activate_inference_recovery(role, state))
        logger.info(
            f"Local recovery completed role={role} attempt={attempt} generation={generation} "
            f"next_training_step={step} elapsed_s={time.monotonic() - started:.3f}"
        )
        return response

    async def _drain_inference_recovery(self, role: str, state: Any) -> int:
        rollout = self.serve_dict["rollout"]
        # The old loop tail can still exit after generation has drained.
        if str(role) == "actor_fwd" and await rollout.get_step() >= self.config.num_rollout - 1:
            raise RuntimeError("Rollout reached its final generation; require global restart")
        step = await self.serve_dict["actor"].get_step()
        if str(role) != "actor_fwd" and self.config.fully_async:
            # After the Actor clears its last partition, a fresh Rollout sees it as missing
            # and attempts a final backfill with no pending samples.
            if step >= self.config.num_rollout:
                raise RuntimeError("Actor already committed the final partition; require global restart")
            # A finished consumer cannot regenerate its fields after we clear the last partition.
            for consumer_role in ("actor_fwd", "advantages"):
                consumer = self.serve_dict.get(consumer_role)
                if consumer is not None and await consumer.get_step() >= self.config.num_rollout:
                    raise RuntimeError(f"{consumer_role} already finished the final partition; require global restart")
        if str(role) == "rollout":
            try:
                await rollout.handle.drain_eval_judges.remote(recovering=True)
            except EvalJudgeError as exc:
                self._record_terminal_eval_error(state, exc)
                raise
        return step

    async def _prepare_inference_recovery(self, role: str, state: Any, deadline: float) -> int:
        self._check_inference_recovery(state)
        drain = asyncio.create_task(self._drain_inference_recovery(role, state))
        try:
            while True:
                self._check_inference_recovery(state)
                remaining = deadline - time.monotonic()
                if drain.done():
                    # Preserve a known scoring failure even if this waiter resumed after the deadline.
                    step = drain.result()
                    if remaining > 0:
                        break
                if remaining <= 0:
                    raise TimeoutError("Old operations did not finish; require global restart")
                await asyncio.wait([drain], timeout=min(1.0, self._inference_recovery_timeout / 2, remaining))
        finally:
            if not drain.done():
                drain.cancel()
            await asyncio.gather(drain, return_exceptions=True)
        self._check_inference_recovery(state)
        client = tq.get_client()
        from relax.utils.tq.recovery_storage import clear_pending_training_partitions

        await clear_pending_training_partitions(client, step)
        await self.serve_dict["rollout"].handle.discard_recovery_window.remote()
        return step

    async def _synchronize_inference_recovery(self, role: str, state: Any, step: int, *, planned: bool = False) -> int:
        self._check_inference_recovery(state)
        actor = self.serve_dict["actor"]
        rollout = self.serve_dict["rollout"]
        for component_role in ("rollout", "actor_fwd", "advantages"):
            if component_role in self.serve_dict:
                await self.serve_dict[component_role].set_step(step)
        if str(role) in ("rollout", "actor"):
            manager = await rollout.get_rollout_manager()
            await actor.handle.rebind_rollout_manager.remote(manager)
            if str(role) == "rollout":
                await rollout.handle.resume_data_source.remote()
            if not getattr(self.config, "fully_async", False) and not getattr(self.config, "hybrid", False):
                await actor.set_barriers(rollout=RolloutOffloadBarrier(manager, logger=logger))
        if not ray.get(state.begin_sync.remote(maintenance=True)):
            raise RuntimeError("Cannot reserve replacement weight synchronization")
        if self.config.fully_async or getattr(self.config, "hybrid", False):
            # A pause can interrupt the Actor's publication after it committed
            # a step. Refresh both live receivers when replacing a consumer.
            send_to_fwd = str(role) != "rollout" and "actor_fwd" in self.serve_dict
            sync_options = dict(rollout_only=not send_to_fwd, actor_fwd_only=str(role) == "actor_fwd" and not planned)
            if str(role) in ("rollout", "actor"):
                engines, *_ = await manager.get_rollout_engines_and_lock.remote()
                if not engines or any(engine is None for engine in engines):
                    raise RuntimeError("Replacement Rollout engines are incomplete; require global restart")
                sync_options["expected_rollout_actor_ids"] = [engine._actor_id.hex() for engine in engines]
            if str(role) in ("rollout", "actor_fwd"):
                await actor.handle.reset_inference_transport.remote(str(role))
            if planned and send_to_fwd:
                sync_options["maintenance"] = True
            sends = [actor.handle.update_weights_fully_async.remote(**sync_options, sync_step=step)]
            if send_to_fwd:
                sends.append(self.serve_dict["actor_fwd"].handle.recv_weight_fully_async.remote(sync_step=step))
            await asyncio.gather(*sends)
        else:
            # Service lifecycle belongs here, not to the training rank or tensor updater.
            engines, lock, _, counts, offsets = await manager.get_rollout_engines_and_lock.remote()
            if not engines or any(engine is None for engine in engines):
                raise RuntimeError("Replacement Rollout engines are incomplete; require global restart")
            await manager.onload_weights.remote()
            await actor.handle.recovery_update_weights_colocate.remote(engines, lock, counts, offsets)
            await manager.onload_kv.remote()
            await manager.clear_num_new_engines.remote()
        ray.get(state.end_sync.remote())
        # Every old writer is terminal and every replacement weight RPC succeeded.
        self._check_inference_recovery(state)
        return ray.get(state.resume.remote(step))

    async def _activate_inference_recovery(self, role: str, state: Any) -> Any:
        """Publish on the original async loop under Controller's restart
        lock."""
        with self._restart_lock:
            self._check_inference_recovery(state)
            self._health_manager.mark_healthy(role)
            response = self.serve_dict[role].run()
            with self._pending_task_refs_lock:
                self._pending_task_refs.append(response)
        return response

    def _run_inference_recovery(self, role: str, state: Any, result: concurrent.futures.Future) -> None:
        try:
            result.set_result(self._recover_inference(role, state))
        except EvalJudgeError as exc:
            self._record_terminal_eval_error(state, exc)
            result.set_exception(exc)
        except BaseException as exc:
            result.set_exception(exc)
        # No resource operations after completing the result; callers still join this thread.

    def _record_terminal_eval_error(self, state: Any, exc: EvalJudgeError) -> None:
        # Publish before the worker exits so a pending health callback cannot restart this generation.
        with self._restart_lock:
            if not self._restarting and state is self._inference_recovery and self._terminal_eval_error is None:
                self._terminal_eval_error = exc

    async def _supervise_inference(self, role: str, response: Any, lock: asyncio.Lock) -> None:
        state = self._inference_recovery
        while True:
            try:
                if await response != ROLE_DRAINED:
                    return
            except DatasetStateMismatchError:
                raise
            except EvalJudgeError as exc:
                self._record_terminal_eval_error(state, exc)
                raise
            except Exception:
                # A failed training/advantages response is never a planned stop.
                if getattr(self.config, "_hot_tune", None) or str(role) not in ("rollout", "actor_fwd"):
                    raise
            async with lock:
                with self._restart_lock:
                    self._check_inference_recovery(state)
                    if self._local_recovery_thread is not None and self._local_recovery_thread.is_alive():
                        raise GlobalRestartRequired(role, state)
                    result = concurrent.futures.Future()
                    worker = threading.Thread(
                        target=self._run_inference_recovery, args=(role, state, result), daemon=True
                    )
                    self._local_recovery_role, self._local_recovery_thread = role, worker
                    worker.start()
                try:
                    replacement = await asyncio.shield(asyncio.wrap_future(result))
                except EvalJudgeError:
                    raise
                except Exception as exc:
                    raise GlobalRestartRequired(role, state) from exc
                finally:
                    if result.done():
                        worker.join()
                        with self._restart_lock:
                            if self._local_recovery_thread is worker:
                                self._local_recovery_role, self._local_recovery_thread = None, None
                with self._restart_lock:
                    self._check_inference_recovery(state)
                    with self._pending_task_refs_lock:
                        self._pending_task_refs = [ref for ref in self._pending_task_refs if ref is not response]
                    response = replacement

    def training_loop(self):
        # Start all services in parallel without blocking on their completion
        # Each service runs independently: rollout, actor, critic, etc.
        async def run_all_services(*, resume_existing: bool = False, startup: GlobalStartup):
            if not resume_existing and not (self.config.debug_train_only or self.config.debug_rollout_only):
                # Pass genRM manager(s) to actor for coordinated offload/onload
                if GENRM_ROLE in self.serve_dict and not self.config.fully_async:
                    genrm_service = self.serve_dict[GENRM_ROLE]
                    genrm_managers = [
                        await genrm_service.get_genrm_manager(route_key)
                        for route_key in self.config._genrm_instances_resolved
                    ]
                    await self.serve_dict[ROLES.actor].set_genrm_manager(genrm_managers)

                await set_managed_opd_teacher_on_actor_service(
                    self.serve_dict.get(ROLES.actor),
                    self._teacher_manager,
                    self.config,
                )

                # Always set rollout_manager for both sync and async modes
                # (needed for scaled-out engine weight sync in fully_async mode)
                if _needs_rollout_manager_setup(self.serve_dict) and ROLES.actor in self.serve_dict:
                    rollout_manager = await self.serve_dict[ROLES.rollout].get_rollout_manager()
                    await self.serve_dict[ROLES.actor].set_rollout_manager(rollout_manager)

                    # Colocate wiring topology:
                    #   - actor.rollout_barrier: always, so wake_up doesn't
                    #     collide with SGLang's static KV pool.
                    #   - critic.rollout_barrier / actor.peer_barrier /
                    #     rollout.peer_barrier: only when critic is co-hosted
                    #     (PPO colocate). GRPO has no third GPU claimant.
                    # In fully_async / hybrid nothing is wired and every
                    # barrier-guarded site short-circuits.
                    if _is_colocate(self.config):
                        rollout_barrier = RolloutOffloadBarrier(rollout_manager, logger=logger)
                        actor_set_kwargs: dict[str, Any] = {"rollout": rollout_barrier}
                        if ROLES.critic in self.serve_dict:
                            critic_handle = self.serve_dict[ROLES.critic].handle
                            actor_handle = self.serve_dict[ROLES.actor].handle
                            await self.serve_dict[ROLES.critic].set_barriers(rollout=rollout_barrier)
                            actor_set_kwargs["peers"] = PeerStepBarrier(
                                {ROLES.critic.value: critic_handle}, logger=logger
                            )
                            await self.serve_dict[ROLES.rollout].set_barriers(
                                peers=PeerStepBarrier(
                                    {
                                        ROLES.actor.value: actor_handle,
                                        ROLES.critic.value: critic_handle,
                                    },
                                    logger=logger,
                                ),
                            )
                        await self.serve_dict[ROLES.actor].set_barriers(**actor_set_kwargs)

                if self.config.fully_async and not self.config.hybrid and ROLES.actor in self.serve_dict:
                    # Pure fully_async: actor sends weights to separate actor_fwd/reference services
                    # via checkpoint engine. Hybrid mode skips this because the actor handles
                    # ref/actor_fwd internally via _switch_model.
                    if self._inference_recovery is not None and not ray.get(
                        self._inference_recovery.begin_sync.remote(maintenance=True)
                    ):
                        raise RuntimeError("Cannot reserve initial synchronization")
                    token = startup.token()
                    receivers = [role for role in (ROLES.actor_fwd, ROLES.reference) if role in self.serve_dict]
                    handles = [
                        self.serve_dict[ROLES.actor].update_weights_fully_async(
                            rollout_only=not receivers, recovery_token=token
                        ),
                        *(self.serve_dict[role].recv_weight_fully_async(recovery_token=token) for role in receivers),
                    ]
                    # Start senders and receivers together, and await the real
                    # Serve responses before set_step or generation can start.
                    with startup.weight_sync():
                        sync_tasks = [asyncio.create_task(handle) for handle in handles]
                        try:
                            await asyncio.gather(*sync_tasks)
                        finally:
                            # Do not leave receive waiters alive after a sender fails (or vice versa).
                            for task in sync_tasks:
                                if not task.done():
                                    task.cancel()
                            await asyncio.gather(*sync_tasks, return_exceptions=True)
                    if self._inference_recovery is not None:
                        ray.get(self._inference_recovery.end_sync.remote())
                if ROLES.actor in self.serve_dict:
                    with startup.step_restore():
                        step = await self.serve_dict[ROLES.actor].get_step()
                        for service in self.serve_dict.values():
                            await service.set_step(step)

            # All startup consumers have now initialized and the first policy
            # weights have been synchronized. Remove source weight shards
            # before any service starts its training/rollout loop.
            if not resume_existing:
                from relax.utils import tracing

                tracing.record_job_setup(self.config)
                self._cleanup_s3_model_weights_after_init()

            task_refs = []
            supervised = []
            recovery_lock = asyncio.Lock()
            recovery_state = self._inference_recovery
            service_names = []
            maintenance = recovery_state is not None and maintenance_id(self.config)
            if maintenance:
                from relax.hot_tune.maintenance import maintenance_roles

                roles = maintenance_roles(self.config, self.serve_dict, _is_colocate(self.config))
                await recovery_state.enable_maintenance.remote(roles, self.config._hot_tune.rollout, self.config)
            if not resume_existing and getattr(self.config, "_hot_tune", None):
                from relax.hot_tune.api import deploy_hot_tune

                await asyncio.to_thread(deploy_hot_tune, self.config, roles if maintenance else [], recovery_state)
                self._hot_tune_deployed = True
            for role, service in self.serve_dict.items():
                task_ref = service._task_ref if resume_existing else service.run()
                if task_ref is not None:
                    task_refs.append(task_ref)
                    if recovery_state is not None and (
                        str(role) in {"rollout", "actor_fwd"} or (maintenance and str(role) in {"actor", "advantages"})
                    ):
                        supervised.append(self._supervise_inference(role, task_ref, recovery_lock))
                    else:
                        supervised.append(task_ref)
                    service_names.append(service.role)

            with self._pending_task_refs_lock:
                self._pending_task_refs = list(task_refs)

            startup.handoff(self.config, self.serve_dict, len(task_refs))
            if task_refs:
                logger.info(f"Started {len(task_refs)} services in parallel: {service_names}")

                try:
                    await asyncio.gather(*supervised)
                    if ROLES.rollout in self.serve_dict and (
                        recovery_state is not None or not getattr(self.config, "disable_eval_async_judge", False)
                    ):
                        rollout = self.serve_dict[ROLES.rollout]
                        if recovery_state is None:
                            rollout_manager = await rollout.get_rollout_manager()
                        # Register the cancellable RPC or future before a concurrent restart tears Ray down.
                        with self._restart_lock:
                            if self._restarting:
                                raise RuntimeError("Global restart has taken over eval judge drain")
                            if recovery_state is not None:
                                drain_ref = drain_waiter = rollout.handle.drain_eval_judges.remote()
                            else:
                                drain_ref = rollout_manager.drain_eval_judges.remote().future()
                                drain_waiter = asyncio.wrap_future(drain_ref)
                            with self._pending_task_refs_lock:
                                self._pending_task_refs.append(drain_ref)
                        await drain_waiter
                    logger.info("Service task completed successfully")
                except asyncio.CancelledError as e:
                    if not self._restarting:
                        raise
                    raise RuntimeError("Service task cancelled for recovery") from e
                except EvalJudgeError as exc:
                    if recovery_state is not None:
                        self._record_terminal_eval_error(recovery_state, exc)
                    raise
                except (GlobalRestartRequired, DatasetStateMismatchError):
                    raise
                except Exception as e:
                    raise RuntimeError(f"Service task failed: {e}") from e
                finally:
                    with self._pending_task_refs_lock:
                        self._pending_task_refs.clear()

        resume_existing = False
        pending_recovery = None
        pending_initialized = False
        while True:
            startup = GlobalStartup(self._fault_events, pending_recovery, pending_initialized)
            try:
                try:
                    with self._restart_lock:
                        if self._restarting:
                            raise RuntimeError("Global restart already in progress")
                        self._training_wait_done.clear()
                    run(run_all_services(resume_existing=resume_existing, startup=startup))
                finally:
                    self._training_wait_done.set()
                if self._restarting:
                    raise RuntimeError("Service completion interrupted by recovery")
                logger.info("All services running successfully")
                return  # Normal completion, exit
            except Exception as e:
                if isinstance(e, GlobalRestartRequired) and not getattr(self.config, "_hot_tune", None):
                    self.restart_serve(e.role, expected_state=e.state)
                startup.fail(self._restarting, self._fault_recovery)
                if self._restarting:
                    startup.interrupt()
                    # A restart is in progress (triggered by HealthChecker callback thread).
                    # The service task failure is expected because restart kills the old replica.
                    # Block here until the global restart completes (teardown + re-init),
                    # then loop back to re-run run_all_services() with the freshly
                    # initialized Controller state.
                    logger.warning(
                        f"Training loop interrupted by ongoing restart, waiting for restart to complete: {e}"
                    )
                    restart_done_event = self._restart_done_event
                    restart_done_event.wait()  # Block until _global_restart signals done
                    # Copy the completed attempt before ACK permits the next
                    # checker callback to replace these shared fields.
                    pending_recovery = self._fault_recovery
                    pending_initialized = (
                        pending_recovery is not None and self._fault_rebuild_ready is pending_recovery
                    )
                    restart_mode, restart_error = self._consume_restart_cycle()
                    resume_existing = restart_mode == "local"
                    if resume_existing:
                        pending_recovery = None
                        pending_initialized = False

                    if restart_error is not None:
                        logger.exception(f"{restart_mode} restart failed, cannot recover: {restart_error}")
                        self._report_error_to_metrics_service(restart_error)
                        raise RuntimeError(f"{restart_mode} restart failed: {restart_error}") from restart_error

                    logger.info(f"{restart_mode} restart completed, re-running training loop")
                    continue
                if self._terminal_eval_error is not None and e is not self._terminal_eval_error:
                    self._report_error_to_metrics_service(self._terminal_eval_error)
                    raise self._terminal_eval_error from e
                logger.exception(f"Training loop failed: {e}")
                # Report error to metrics service for Apprise notification
                self._report_error_to_metrics_service(e)
                raise

    def _dispose_rollout_manager(self, lookup_timeout: float = 5.0, dispose_timeout: float = 35.0) -> bool:
        """Ask the owning actor to release engines and routers before deleting
        its deployment."""
        service = self.serve_dict.get(ROLES.rollout)
        if service is None:
            return True
        try:
            rollout_manager = run(asyncio.wait_for(service.get_rollout_manager(), timeout=lookup_timeout))
            ray.get(rollout_manager.dispose.remote(), timeout=dispose_timeout)
            logger.info("RolloutManager disposal completed in its owning actor.")
            return True
        except Exception as e:
            logger.warning(f"RolloutManager disposal did not complete; resource cleanup is unverified: {e}")
            return False

    def shutdown(self) -> None:
        """Gracefully shut down all services, cleaning up SGLang engine
        processes.

        Must be called before ``serve.shutdown()`` / ``ray.shutdown()`` to
        ensure SGLang child processes (scheduler, detokenizer) are terminated
        instead of being orphaned.
        """
        logger.info("Controller shutting down — cleaning up engine processes...")
        try:
            self._shutdown_services()
        finally:
            try:
                self._close_data_system()
            except Exception as e:
                if getattr(self, "requires_clean_shutdown", False):
                    raise
                logger.warning(f"Failed to tear down data system during controller shutdown: {e}")
        logger.info("Controller shutdown complete.")

    def _dispose_elastic_genrm(self, *, force: bool = False) -> Exception | None:
        service = self.serve_dict.get(GENRM_ROLE)
        if service is None or not genrm_elastic_enabled(self.config):
            return None

        async def dispose() -> None:
            await asyncio.wait_for(service.handle.dispose_genrm.remote(force=force), timeout=70)

        try:
            run(dispose())
        except Exception as error:
            logger.warning("GenRM disposal did not complete; resource cleanup is unverified", exc_info=True)
            return error
        return None

    def _delete_autoscaler_apps(self) -> None:
        for name in self._autoscaler_apps:
            try:
                serve.delete(name)
            except Exception as e:
                logger.warning("Failed to delete autoscaler deployment '%s': %s", name, e)
        self._autoscaler_apps = []

    def _delete_hot_tune(self) -> None:
        if getattr(self, "_hot_tune_deployed", False):
            try:
                serve.delete("hot_tune")
                self._hot_tune_deployed = False
            except Exception:
                logger.exception("Failed to delete hot_tune deployment")

    def _shutdown_services(self) -> None:
        self._delete_hot_tune()
        if hasattr(self, "_health_manager"):
            self.stop_health_check()

        # Join heartbeat submitters while Ray is still alive. A live submitter
        # can otherwise enter the native worker after ray.shutdown destroys it.
        for service in self.serve_dict.values():
            service._stop_heartbeat_thread()

        from relax.engine.sft.runtime import is_i2i_sft

        if is_i2i_sft(getattr(self, "config", None)) and ROLES.sft in self.serve_dict:

            async def stop_image_producer() -> None:
                await asyncio.wait_for(self.serve_dict[ROLES.sft].handle.stop.remote(), timeout=10)

            try:
                run(stop_image_producer())
            except Exception as exc:
                logger.warning(f"Image SFT producer shutdown failed: {exc}")

        self._dispose_rollout_manager()
        if getattr(self, "_autoscaler_apps", ()):
            self._delete_autoscaler_apps()
        genrm_dispose_error = None
        if getattr(getattr(self, "config", None), "_relax_elastic_genrm_enabled", False):
            genrm_dispose_error = self._dispose_elastic_genrm()

        shutdown_managed_opd_teacher(self._teacher_manager)

        self._shutdown_agentic_rollout_services()

        # Agentic startup launches its Router in this driver process before
        # creating RolloutManager, so actor-side disposal cannot stop it.
        try:
            from relax.distributed.ray.rollout import stop_launched_routers

            stopped_routers = stop_launched_routers()
            if stopped_routers > 0:
                logger.info(f"Terminated {stopped_routers} driver-owned Router(s) during shutdown")
        except Exception as e:
            logger.warning(f"Failed to stop driver-owned Routers during shutdown: {e}")

        try:
            self._cleanup_s3_model_weights_after_init(force=True)
        except Exception as e:
            logger.warning(f"Failed to clean S3 model SHM cache during shutdown: {e}")

        if genrm_dispose_error is not None:
            raise genrm_dispose_error

    def add_serve(self, role: str) -> None:
        """Placeholder for future dynamic service addition."""
        raise NotImplementedError("Dynamic service addition not yet implemented")

    def del_serve(self, role: str) -> None:
        """Placeholder for future dynamic service removal."""
        raise NotImplementedError("Dynamic service removal not yet implemented")

    def stop_health_check(self, timeout: float = 2.0) -> None:
        """Stop the health management system.

        Args:
            timeout: Seconds to wait for health checker to stop.
        """
        self._health_manager.stop(timeout)

    def restart_serve(self, role: str, *, expected_state: Any = None, from_health_check: bool = False) -> None:
        """Publish each recovery generation before work that can fail."""
        state = self._inference_recovery if expected_state is None else expected_state
        global_count = self._global_restart_count
        while True:
            if expected_state is None:
                self._restart_consumed_event.wait()
            with self._restart_lock:
                if (
                    state is not self._inference_recovery
                    or global_count != self._global_restart_count
                    or self._terminal_eval_error is not None
                ):
                    return
                if expected_state is not None and self._restarting:
                    return
                if not self._restart_consumed_event.is_set():
                    if expected_state is not None:
                        return
                    continue
                worker = self._local_recovery_thread
                if (
                    from_health_check
                    and self._local_recovery_role == role
                    and worker is not None
                    and worker.is_alive()
                ):
                    logger.warning(f"Inference service '{role}' is already undergoing local recovery")
                    return
                self._restart_consumed_event.clear()
                self._restarting = True
                self._restart_done_event.clear()
                self._restart_error = None
                self._restart_mode = "global"
                self._fault_recovery = None

                break
        try:
            self._restart_serve(role, worker)
        except BaseException as exc:
            self._restart_error = exc
            logger.exception("Service recovery failed")
        finally:
            if self._restart_error is not None:
                if self._restart_mode != "local" and self._fault_events is not None:
                    self._fault_events.finish(self._fault_recovery, "recovery_failed", "restart_exception")
                checker = getattr(self._health_manager, "_checker", None)
                if checker is not None:
                    checker._stop_event.set()
                try:
                    self._cancel_pending_tasks()
                except BaseException as cancel_error:
                    logger.warning(f"Failed to cancel tasks after recovery error: {cancel_error}")
            self._restart_done_event.set()

    def _restart_serve(self, role: str, worker: threading.Thread | None = None) -> None:
        """Restart a service after it becomes unhealthy.

        Rebuild all services when they must restore shared state together,
        or when a role reaches three restarts.

        For other cases, delegates to Service.restart() for in-place restart.

        Args:
            role: Service role name to restart.
            worker: Optional in-flight local inference recovery thread to join via
                ``_wait_recovery_exit`` before triggering a global restart so old and
                new deployments do not overlap. Unused for in-place restarts.
        """
        logger.info(f"Restarting service '{role}'...")
        # Must mirror register_all_serve's algo-key resolution. Offline mode is
        # identified by ``loss_type``, not by ``advantage_estimator``
        # (Megatron's parser doesn't accept "sft" as an --advantage-estimator
        # choice), so looking the algo up under ``advantage_estimator`` here
        # silently misses the {sft, actor} dict, hits the cls-is-None skip
        # below, leaves the unhealthy flag set, and the health checker spins
        # restart attempts forever on a service that was already deleted.
        algo_key = resolve_sft_algo_key(self.config)
        if algo_key not in ALGOS:
            raise ValueError(f"Algorithm key '{algo_key}' not registered in ALGOS. Available: {list(ALGOS.keys())}")
        from relax.core.registry import resolve_algorithm

        algo: dict = resolve_algorithm(self.config)
        # Include dynamically added optional roles.
        register_extra_roles(self.config, algo)
        cls = algo.get(role)
        if cls is None:
            if self._fault_events is not None:
                self._fault_events.special(role, "handling_skipped", "role_unregistered")
            raise RuntimeError(f"No class registered for role '{role}' during recovery")

        restart_count = self._health_manager.increment_restart_count(role)
        logger.info(f"Restarting {role}, restart count: {restart_count}")

        # Locally handled inference errors bypass this entry. Budget exhaustion,
        # unsafe recovery and unclaimed health failures retain full rewiring.
        full_rewire_roles = {
            ROLES.actor,
            ROLES.rollout,
            ROLES.actor_fwd,
            ROLES.critic,
            ROLES.reference,
            ROLES.advantages,  # An unacknowledged TQ write may already be readable by the Actor.
            GENRM_ROLE,
        }
        global_restart = role in full_rewire_roles or restart_count >= 3
        self._restart_mode = "global" if global_restart else "local"
        self._fault_recovery = None
        if self._fault_events is not None:
            self._fault_recovery = self._fault_events.plan_recovery(
                role, self._restart_mode, self.config, self.serve_dict
            )
        if global_restart:
            reason = (
                f"{role} requires cross-service rewiring"
                if role in full_rewire_roles
                else f"restart_count({restart_count}) >= 3 for '{role}'"
            )
            logger.warning(f"Triggering global restart due to: {reason}")
            self._wait_recovery_exit(worker)
            self._run_global_restart()
            # _restarting is reset by the main thread after it processes the restart_done_event
        else:
            # Delegate in-place restart to Service (reuses PG, restores step, syncs weights, re-runs task)
            service = self.serve_dict[role]
            recovery_failed = True
            try:
                service.restart(
                    fault_observer=(
                        lambda observed=0, failed=0: self._fault_events.evidence(
                            self._fault_recovery, observed=observed, failed=failed, reason="step_restore_failed"
                        )
                    )
                    if self._fault_recovery is not None
                    else None
                )
                self._health_manager.mark_healthy(role)
                logger.info(f"Service '{role}' restarted successfully")
                recovery_failed = False
            finally:
                if self._fault_recovery is not None:
                    self._fault_events.complete_local(self._fault_recovery, failed=recovery_failed)

    def _wait_recovery_exit(self, worker: threading.Thread | None) -> None:
        deadline = time.monotonic() + self._inference_recovery_timeout
        if worker is not None:
            worker.join(timeout=max(0, deadline - time.monotonic()))
        # Keep the old loop alive until both its worker and its service waiter exit.
        self._cancel_pending_tasks()
        if (worker is not None and worker.is_alive()) or not self._training_wait_done.wait(
            max(0, deadline - time.monotonic())
        ):
            logger.error("Old recovery or service waiter did not exit; refusing overlapping deployments")
            os._exit(1)

    def _run_global_restart(self) -> None:
        """Perform a full global restart by re-initializing the Controller from
        zero.

        This completely tears down ALL existing resources and re-executes the
        full Controller.__init__ initialization sequence. After completion,
        it signals the main thread (blocked in training_loop) to re-run the
        training loop with the freshly initialized state.

        Steps:
        Phase 1 — Teardown:
          1. Stop health management to prevent further callbacks
          2. Cancel pending ObjectRefs to unblock the main thread
          3. Tear down all existing Ray Serve deployments (services + metrics + DCS)
          4. Tear down data system (storage units + controller)
          5. Stop the async event loop (prevents C++ crash on ObjectRefStream)
          6. Shutdown Ray Serve and Ray completely
          7. Re-initialize Ray and Ray Serve

        Phase 2 — Re-initialize:
          8. Call self.__init__() to re-create all subsystems from zero
          9. Signal the main thread to re-run training_loop()
        """
        # --- Check global restart limit ---
        self._global_restart_count += 1
        logger.info(
            f"=== Starting GLOBAL restart #{self._global_restart_count} "
            f"(max={self._max_global_restart}, full Controller re-initialization from zero) ==="
        )
        if self._global_restart_count > self._max_global_restart:
            if self._fault_recovery is not None:
                self._fault_events.special(
                    self._fault_recovery.members[0].role,
                    "termination_requested",
                    "restart_limit",
                    self._fault_recovery,
                )
            error_msg = (
                f"Global restart count ({self._global_restart_count}) exceeded "
                f"maximum allowed ({self._max_global_restart}). "
                f"Refusing to restart — terminating process."
            )
            logger.error(error_msg)
            # Stop the HealthChecker thread to prevent further restart attempts
            # (this thread IS the checker thread, but setting stop_event ensures
            # it exits immediately when control returns to _check_loop).
            if self._health_manager._checker is not None and hasattr(self._health_manager._checker, "_stop_event"):
                self._health_manager._checker._stop_event.set()
            # Report error and force-exit the entire process.
            # os._exit is necessary because:
            # 1. raise only exits the main thread; Ray Serve / daemon threads keep the process alive
            # 2. The old HealthChecker thread would otherwise loop and re-trigger _global_restart
            self._report_error_to_metrics_service(RuntimeError(error_msg))
            logger.error("Calling os._exit(1) to force-terminate the process")
            os._exit(1)

        # Save references needed after __init__ overwrites them
        config = self.config
        runtime_env = self.runtime_env

        # Save the old HealthChecker's stop event. Since _global_restart is
        # called FROM the old HealthChecker thread (via on_unhealthy callback),
        # _health_manager.stop() cannot actually stop the thread (join times
        # out because the thread is running this very function). We must
        # explicitly set the stop event so that when control returns to the
        # old _check_loop after _global_restart finishes, the loop exits
        # immediately instead of trying to use stale Ray actor handles from
        # the destroyed cluster (which would cause "Can't find actor" and
        # potentially a fatal C++ TryReadObjectRefStream crash).
        old_checker_stop_event = None
        if self._health_manager._checker is not None and hasattr(self._health_manager._checker, "_stop_event"):
            old_checker_stop_event = self._health_manager._checker._stop_event

        # ==============================================================
        # Phase 1: Tear down everything
        # ==============================================================
        # --- 1.1 Stop health management to prevent further callbacks ---
        try:
            self._health_manager.stop(timeout=2.0)
            logger.info("[Global Restart] Health manager stopped")
        except Exception as e:
            logger.warning(f"[Global Restart] Failed to stop health manager: {e}")

        # --- 1.2 Cancel pending ObjectRefs to unblock the main thread ---
        # This MUST happen while Ray is still alive so ray.cancel() can reach
        # the workers.  Without this, the main thread stays blocked on stale
        # ObjectRef streams and ray.shutdown() triggers a fatal C++ crash.
        self._cancel_pending_tasks()

        # The rollout actor owns router subprocesses; dispose before deleting its handle.
        self._dispose_rollout_manager()
        if self._autoscaler_apps:
            self._delete_autoscaler_apps()
        # Training has already been cancelled. A stale scoring lease must not
        # keep an elastic replica alive during a full restart.
        genrm_dispose_error = self._dispose_elastic_genrm(force=True)

        # --- 1.3 Tear down all service deployments ---
        for svc_role, service in self.serve_dict.items():
            try:
                service._stop_heartbeat_thread()
                logger.info(f"[Global Restart] Stopped heartbeat for '{svc_role}'")
            except Exception as e:
                logger.warning(f"[Global Restart] Failed to stop heartbeat for '{svc_role}': {e}")

            try:
                serve.delete(svc_role)
                logger.info(f"[Global Restart] Deleted Ray Serve deployment '{svc_role}'")
            except Exception as e:
                logger.warning(f"[Global Restart] Failed to delete deployment '{svc_role}': {e}")

        self.serve_dict.clear()
        logger.info("[Global Restart] All service references cleared")

        # --- 1.4 Tear down metrics deployment ---
        if self._metrics_service_enabled:
            try:
                serve.delete("metrics")
                logger.info("[Global Restart] Deleted metrics deployment")
            except Exception as e:
                logger.warning(f"[Global Restart] Failed to delete metrics deployment: {e}")

        self._shutdown_agentic_rollout_services()

        # The registry is process-local: agentic Routers belong to this driver,
        # while other locally launched Rollout Routers belong to the Manager.
        driver_stopped_routers = 0
        try:
            from relax.distributed.ray.rollout import stop_launched_routers

            driver_stopped_routers = stop_launched_routers()
        except Exception as e:
            logger.warning(f"[Global Restart] Failed to stop driver-owned Routers: {e}")
        # Only driver-launched primary Routers are cached in Controller config.
        # Manager-owned auxiliary Routers can coexist with an external primary.
        if driver_stopped_routers > 0:
            self.config.sglang_router_ip = None
            self.config.sglang_router_port = None
            logger.info(f"[Global Restart] Terminated {driver_stopped_routers} driver-owned Router(s), endpoint reset")

        self._delete_hot_tune()

        # --- 1.6 Tear down DCS coordinator ---
        try:
            serve.delete("dcs_coordinator")
            logger.info("[Global Restart] Deleted DCS coordinator deployment")
        except Exception as e:
            logger.warning(f"[Global Restart] Failed to delete DCS coordinator: {e}")

        # --- 1.7 Tear down data system (storage units + controller) ---
        try:
            self._close_data_system(restarting=True)
        except Exception as e:
            if getattr(self, "requires_clean_shutdown", False):
                raise
            logger.warning(f"[Global Restart] Failed to tear down data system: {e}")

        # --- 1.8 Stop the global async event loop BEFORE ray.shutdown() ---
        # The AsyncLoopThread may still hold internal watchers on Ray
        # ObjectRefStreams.  If we call ray.shutdown() while the loop is alive,
        # those watchers touch destroyed streams → fatal C++ crash
        # (TryReadObjectRefStream on a removed stream).
        shutdown_async_loop()
        logger.info("[Global Restart] Async event loop stopped")

        # --- 1.9 Shutdown Ray Serve and Ray to kill all processes ---
        try:
            serve.shutdown()
            logger.info("[Global Restart] Ray Serve shutdown completed")
        except Exception as e:
            logger.warning(f"[Global Restart] Failed to shutdown Ray Serve: {e}")

        # Ensure the old HealthChecker thread's stop event is set BEFORE
        # ray.shutdown() destroys the old HealthStatus actor. This way, even
        # if the old thread resumes after _global_restart returns, it will
        # see _stop_event set and exit without touching stale actor handles.
        if old_checker_stop_event is not None:
            old_checker_stop_event.set()
            logger.info("[Global Restart] Old HealthChecker stop event explicitly set")

        try:
            ray.shutdown()
            if self._fault_events is not None:
                self._fault_events.retire_source()
            logger.info("[Global Restart] Ray shutdown completed")
        except Exception as e:
            logger.warning(f"[Global Restart] Failed to shutdown Ray: {e}")

        if genrm_dispose_error is not None:
            raise RuntimeError(
                "Cannot rebuild services without confirming elastic GenRM cleanup"
            ) from genrm_dispose_error

        # Wait for all processes to fully terminate
        time.sleep(5)
        logger.info("[Global Restart] Waited 5s for resource release")

        # --- 1.10 Re-initialize Ray and Ray Serve (same as train.py) ---
        ray.init(runtime_env=runtime_env)
        logger.info("[Global Restart] Ray re-initialized")
        try:
            serve.start(
                http_options={"host": "0.0.0.0", "port": "8000"},
                detached=True,
            )
        except RuntimeError:
            pass
        logger.info("[Global Restart] Ray Serve re-started")

        # ==============================================================
        # Phase 2: Re-initialize from zero by calling __init__
        # ==============================================================
        # Save _restarting and _global_restart_count since __init__ resets them.
        # _restart_done_event itself is deliberately preserved by __init__.
        saved_restarting = True  # Must remain True so main thread knows to wait
        saved_global_restart_count = self._global_restart_count

        try:
            # A first checkpoint may finish while old services are shutting down.
            if checkpoint_saving_enabled(config):
                from relax.backends.fsdp_turbo.checkpoint_publication import fence_checkpoint_publishers

                fence_checkpoint_publishers(config.save)
            recovery_load_path(config)

            # Serve serializes config during initialization. The old Ray job no longer owns any references.
            from relax.backends.sglang.admin_auth import refresh_rollout_admin_key

            refresh_rollout_admin_key(config)
            self.__init__(config, runtime_env, fault_events=self._fault_events, fault_recovery=self._fault_recovery)
            self._fault_rebuild_ready = self._fault_recovery
            if self._fault_events is not None:
                self._fault_events.evidence(self._fault_recovery, observed=RecoveryEvidence.DEPLOYED)
            # Restore fields that __init__ overwrites but must survive across restarts
            self._restarting = saved_restarting
            self._global_restart_count = saved_global_restart_count
            logger.info("[Global Restart] Controller re-initialized from zero via __init__")
        except Exception as e:
            logger.exception(f"[Global Restart] Failed to re-initialize Controller: {e}")
            self._restart_error = e
            return

        # Signal the main thread that global restart is done.
        # The main thread (blocked in training_loop's while-loop) will wake up
        # and re-run run_all_services() with the freshly initialized state.
        self._restart_error = None
        logger.info("=== Global restart (full re-initialization) completed ===")
