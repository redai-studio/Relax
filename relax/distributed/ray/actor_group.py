# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
import re
from copy import copy
from typing import Any

import ray
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from relax.core.node_group_affinity import with_control_plane_affinity
from relax.distributed.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, Lock
from relax.utils.agentic_obs.config import train_generation_args
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_ray_accelerator_kwargs


logger = get_logger(__name__)


_BACKEND_ACTOR_SPECS: dict[str, tuple[str, str]] = {
    "megatron": ("relax.backends.megatron.actor", "MegatronTrainRayActor"),
    "fsdp": ("relax.backends.fsdp.actor", "FSDPTrainRayActor"),
    "fsdp_turbo": ("relax.backends.fsdp_turbo.actor", "FSDPTurboTrainRayActor"),
}

_LAZY_ACTOR_FORWARD_METHODS: tuple[str, ...] = (
    "init",
    "train",
    "train_async",
    "train_hybrid",
    "train_critic",
    "train_actor",
    "compute_log_prob",
    "compute_ref_log_prob",
    "compute_actor_log_prob",
    "finish_forward_metrics",
    "finish_training_after_skipped_sync",
    "finish_training_metrics",
    "record_inference_wait",
    "save_model",
    "evaluate_after_training",
    "reset_inference_transport",
    "unregister_inference_transport",
    "recovery_update_weights_colocate",
    "update_weights",
    "update_weights_fully_async",
    "recv_weight_fully_async",
    "load_other_checkpoint",
    "all_consumed",
    "all_consumed_streaming",
    "sleep",
    "wake_up",
    "clear_memory",
    "set_rollout_manager",
    "set_genrm_manager",
    "set_teacher_manager",
    "get_master_addr_and_port",
    "termination_probe",
    "close",
    "sampling_fingerprint",
)

_LAZY_TRAIN_ACTOR_CACHE: dict[str, type] = {}


def _make_lazy_train_actor_class(backend: str) -> type:
    """Build a lightweight Ray actor shell that imports the training backend
    inside the GPU worker process instead of the CPU Serve orchestrator.

    Preserves the backend class name (e.g. ``MegatronTrainRayActor``) so Ray
    process titles, logs, and ``kill_for_ray.sh`` whitelisting remain identical.
    """
    cached = _LAZY_TRAIN_ACTOR_CACHE.get(backend)
    if cached is not None:
        return cached

    mod_name, cls_name = _BACKEND_ACTOR_SPECS.get(backend, _BACKEND_ACTOR_SPECS["megatron"])

    def _init(self, world_size, rank, master_addr, master_port, lock):
        import importlib

        impl_cls = getattr(importlib.import_module(mod_name), cls_name)
        self._impl = impl_cls(world_size, rank, master_addr, master_port, lock)

    def _invoke(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return getattr(self._impl, method)(*args, **kwargs)

    attrs: dict[str, Any] = {
        "__module__": __name__,
        "__init__": _init,
        "_invoke": _invoke,
    }
    for method_name in _LAZY_ACTOR_FORWARD_METHODS:

        def _make_forwarder(name: str):
            def _forward(self, *args: Any, **kwargs: Any) -> Any:
                return getattr(self._impl, name)(*args, **kwargs)

            _forward.__name__ = name
            return _forward

        attrs[method_name] = _make_forwarder(method_name)

    cls = type(cls_name, (), attrs)
    _LAZY_TRAIN_ACTOR_CACHE[backend] = cls
    return cls


def _resolve_train_actor_class(args):
    """Return the train actor class for the configured ``--train-backend``.

    Defaults to Megatron so existing token-RL runs are unaffected; ``fsdp``
    selects the FSDP2 actor used by native generative RL (design doc 8.3);
    ``fsdp_turbo`` selects the FSDPTurbo actor for colocate synchronous GRPO.
    """
    backend = args.train_backend
    if backend == "fsdp":
        from relax.backends.fsdp.actor import FSDPTrainRayActor

        return FSDPTrainRayActor
    if backend == "fsdp_turbo":
        from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor

        return FSDPTurboTrainRayActor
    from relax.backends.megatron.actor import MegatronTrainRayActor

    return MegatronTrainRayActor


class RayTrainGroup:
    """A group of ray actors Functions start with 'async' should return list of
    object refs.

    Args:
        args (Namespace): Arguments for the actor group.
        num_nodes (int): Number of nodes for this actor group.
        num_gpus_per_node (int): Number of gpus for this actor group.
        pg (PlacementGroup, optional): Placement group to schedule actor on.
            If none, create new placement group automatically. Defaults to None.
        num_gpus_per_actor (float, optional): Number of gpus allocated for each actor.
            If < 1.0, multiple models can share same gpu. Defaults to 1.
        resources (Dict[str, float], optional): Custom resources to allocate for each actor.
            See https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
        num_resources_per_node (int, optional): Number of custom resources to allocate for each node.
            See https://docs.ray.io/en/latest/ray-core/scheduling/resources.html
    """

    def __init__(
        self,
        args,
        num_gpus,
        pg: tuple[PlacementGroup, list[int], list[int]],
        num_gpus_per_actor: float = 1,
        role: str = "actor",
        runtime_env: dict | None = None,
    ) -> None:
        self.args = args
        self._num_gpus = num_gpus
        self.role = role
        self.runtime_env = runtime_env
        # Allocate the GPUs for actors w/o instantiating them
        self._allocate_gpus_for_actor(pg, num_gpus_per_actor)

    def _allocate_gpus_for_actor(self, pg, num_gpus_per_actor):
        world_size = self._num_gpus

        # Use placement group to lock resources for models of same type
        assert pg is not None
        pg, reordered_bundle_indices, _reordered_gpu_ids = pg

        env_vars = {
            # because sglang will always set NCCL_CUMEM_ENABLE to 0
            # we need also set it to 0 to prevent nccl error.
            "NCCL_CUMEM_ENABLE": Envs.NCCL_CUMEM_ENABLE,
            "NVTE_FP8_BLOCK_SCALING_FP32_SCALES": Envs.NVTE_FP8_BLOCK_SCALING_FP32_SCALES,
            **{name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST},
            **self.runtime_env.get("env_vars", {}),
            **self.args.train_env_vars,
        }
        # Compiler cache paths are train-actor-only.  Putting them in the Job
        # runtime env would make Serve/TQ/SGLang processes pollute the cache.
        from relax.distributed.replay_manager import reference_environment

        env_vars.update(reference_environment())

        kernel_cache_local_dir = env_vars.get("RELAX_KERNEL_CACHE_LOCAL_DIR")
        if kernel_cache_local_dir:
            env_vars["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(kernel_cache_local_dir, "inductor")
            env_vars["TRITON_CACHE_DIR"] = os.path.join(kernel_cache_local_dir, "triton")

        # Select before workers start: TMS preload cannot be switched safely later.
        self._selective_offload_for_weight_sync = False
        if self.role == "actor" and self.args.train_backend == "megatron" and self.args.use_direct_gpu_weight_sync:
            from relax.backends.megatron.weight_update.utils import validate_actor_weight_retention

            reason = validate_actor_weight_retention(
                self.args,
                role=self.role,
                with_ref=bool(self.args.kl_coef or self.args.use_kl_loss),
                with_teacher=bool(self.args.opd_teacher_load),
            )
            if reason is None:
                self._selective_offload_for_weight_sync = True
                # Remove only TMS from the effective worker preload, including
                # inherited job settings; retain unrelated user libraries.
                env_vars["LD_PRELOAD"] = " ".join(
                    path
                    for path in re.split(r"[\s:]+", env_vars.get("LD_PRELOAD", os.environ.get("LD_PRELOAD", "")))
                    if path and "torch_memory_saver" not in os.path.basename(path)
                )
                env_vars["TMS_INIT_ENABLE"] = env_vars["TMS_INIT_ENABLE_CPU_BACKUP"] = "0"
                logger.info(
                    "Colocate weight-sync overlap: %sselective offload before Actor startup; "
                    "TMS preload disabled. Unsupported receivers will use ordinary selective offload and weight sync.",
                    "automatically selecting " if not self.args.selective_offload else "using ",
                )

        # Only preload the torch_memory_saver hook when it is actually the offload
        # mechanism. --selective-offload uses application-level selective CPU offload
        # and must NOT LD_PRELOAD the TMS hook (its global allocator hook + whole-pool
        # CPU backup would defeat the purpose and confuse torch_memory_saver_preloaded()).
        if (
            self.args.offload_train
            and self.args.train_backend == "megatron"
            and not self.args.selective_offload
            and not self._selective_offload_for_weight_sync
        ):
            import torch_memory_saver

            dynlib_path = os.path.join(
                os.path.dirname(os.path.dirname(torch_memory_saver.__file__)),
                "torch_memory_saver_hook_mode_preload.abi3.so",
            )
            assert os.path.exists(dynlib_path), f"LD_PRELOAD so file {dynlib_path} does not exist."

            env_vars["LD_PRELOAD"] = dynlib_path
            env_vars["TMS_INIT_ENABLE"] = "1"
            env_vars["TMS_INIT_ENABLE_CPU_BACKUP"] = "1"
            env_vars.setdefault("TMS_RETAIN_CPU_BACKUP", "1")

        if self.args.use_routing_replay and (
            self.role == "actor" or (self.role == "actor_fwd" and self.args.use_rollout_routing_replay)
        ):
            env_vars["ENABLE_ROUTING_REPLAY"] = "1"

        actor_impl = _make_lazy_train_actor_class(getattr(self.args, "train_backend", "megatron"))

        TrainRayActor = ray.remote(runtime_env={"env_vars": env_vars})(actor_impl)
        lock = Lock.options(**with_control_plane_affinity(self.args, {"num_cpus": 1, "num_gpus": 0})).remote()
        self._actor_lock = lock

        # Probe (master_addr, master_port) on rank 0's bundle via a lightweight 0-GPU task
        # so all ranks can be launched in parallel instead of waiting for rank 0 cold-import first.
        @ray.remote(num_cpus=0, num_gpus=0)
        def _probe_master_addr_and_port():
            import random

            from relax.utils.misc import get_current_node_ip, get_free_port

            return get_current_node_ip(), get_free_port(start_port=random.randint(20000, 21000))

        master_addr, master_port = ray.get(
            _probe_master_addr_and_port.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=reordered_bundle_indices[0],
                ),
            ).remote()
        )

        # Create all worker actors concurrently
        self._actor_handlers = []
        accelerator_kwargs = get_ray_accelerator_kwargs(num_gpus_per_actor)
        for rank in range(world_size):
            actor = TrainRayActor.options(
                num_cpus=num_gpus_per_actor,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=reordered_bundle_indices[rank],
                ),
                **accelerator_kwargs,
            ).remote(world_size, rank, master_addr, master_port, lock)
            self._actor_handlers.append(actor)

    def async_init(self, args, role, with_ref=False, with_opd_teacher=False):
        """Allocate GPU resourced and initialize model, optimzier, local ckpt,
        etc."""
        if getattr(self, "_selective_offload_for_weight_sync", False):
            if role != "actor" or with_ref or with_opd_teacher:
                raise ValueError("Actor role/snapshots changed after selecting selective offload for weight sync")
            args = copy(args)
            args.selective_offload = True
        self.args = args
        init_args = train_generation_args(args)
        return [
            actor.init.remote(init_args, role, with_ref=with_ref, with_opd_teacher=with_opd_teacher)
            for actor in self._actor_handlers
        ]

    def init_and_wait(
        self,
        args: Any,
        role: str,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
    ) -> list[Any]:
        """Initialize every train actor, destroying the group on any failure.

        ``MegatronTrainRayActor.init`` attaches the process-global
        TransferQueue client from a regular actor method. If its bounded
        ``tq.init`` times out, the method raises while the native daemon thread
        may still be running. A failed distributed group cannot be reused
        safely, so all actor processes are force-killed and confirmed terminal
        before the initialization error is propagated.
        """
        try:
            # Submission itself can fail after one or more actor calls were
            # already queued.  Keep it inside the same cleanup boundary as
            # asynchronous task failures so no partially initialized group is
            # left reusable.
            refs = self.async_init(args, role, with_ref=with_ref, with_opd_teacher=with_opd_teacher)
            pending = list(refs)
            results: dict[Any, Any] = {}
            # ``ray.get(refs)`` may wait for every ref before surfacing one
            # failure. A rank blocked in native initialization would then
            # prevent cleanup forever, so consume whichever ref finishes first.
            while pending:
                ready, pending = ray.wait(pending, num_returns=1)
                if not ready:
                    raise RuntimeError("Ray returned no completed train-actor initialization task")
                ref = ready[0]
                results[ref] = ray.get(ref)
            return [results[ref] for ref in refs]
        except Exception:
            self._terminate_failed_init()
            raise

    def _terminate_failed_init(self, timeout: float = 10.0) -> None:
        """Force-kill a failed train group and confirm its actor tasks
        ended."""
        probe_refs = []
        control_errors: list[str] = []

        # Queue a task that can never return normally before issuing the force
        # kill. Each ref must later fail with RayActorError, proving that Ray
        # processed the actor death instead of merely accepting a kill request.
        for actor in self._actor_handlers:
            try:
                probe_refs.append(actor.termination_probe.remote())
            except ray.exceptions.RayActorError:
                # The actor was already dead before cleanup reached it.
                continue
            except Exception as error:
                control_errors.append(f"termination probe submission ({type(error).__name__})")

        for actor in self._actor_handlers:
            try:
                ray.kill(actor, no_restart=True)
            except ray.exceptions.RayActorError:
                continue
            except Exception as error:
                control_errors.append(f"actor kill ({type(error).__name__})")

        pending = []
        ready = []
        if probe_refs:
            try:
                ready, pending = ray.wait(
                    probe_refs,
                    num_returns=len(probe_refs),
                    timeout=timeout,
                )
            except Exception as error:
                control_errors.append(f"termination wait ({type(error).__name__})")

        for ref in ready:
            try:
                ray.get(ref)
            except ray.exceptions.RayActorError:
                continue
            except Exception as error:
                control_errors.append(f"termination probe result ({type(error).__name__})")
            else:
                control_errors.append("termination probe returned normally")

        if control_errors or pending:
            detail = ", ".join(control_errors)
            if pending:
                detail = f"{detail}, " if detail else ""
                detail += f"{len(pending)} task(s) remained pending"
            raise RuntimeError(f"Failed to confirm train actor cleanup after initialization error: {detail}") from None

        self._actor_handlers = []

    def async_train(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> list:
        """Do one rollout training."""
        kwargs = {"trace_headers": trace_headers} if trace_headers else {}
        return [actor.train.remote(rollout_id, **kwargs) for actor in self._actor_handlers]

    def get_recovery_children(self) -> list[Any]:
        """Owned workers and lock; placement groups belong to the Service."""
        children = list(self._actor_handlers)
        if self._actor_lock is not None:
            children.append(self._actor_lock)
        return children

    def async_inference_call(self, method: str, *args: Any, **kwargs: Any) -> list[Any]:
        """Submit a call to every inference rank; the caller observes all
        results."""
        return [getattr(actor, method).remote(*args, **kwargs) for actor in self._actor_handlers]

    def async_compute_ref_log_prob(self, rollout_id):
        """Compute reference log prob for routing replay."""
        return [actor.compute_ref_log_prob.remote(rollout_id) for actor in self._actor_handlers]

    def async_compute_actor_log_prob(self, rollout_id):
        """Compute actor log prob for routing replay."""
        return [actor.compute_actor_log_prob.remote(rollout_id) for actor in self._actor_handlers]

    def train_fully_async(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> list:
        """Do one rollout training without ref log prob computation."""
        kwargs = {"trace_headers": trace_headers} if trace_headers else {}
        return [actor.train_async.remote(rollout_id, **kwargs) for actor in self._actor_handlers]

    def train_hybrid(self, rollout_id: int, *, trace_headers: dict[str, str] | None = None) -> list:
        """Hybrid mode: actor handles ref/actor_fwd/adv internally."""
        kwargs = {"trace_headers": trace_headers} if trace_headers else {}
        return [actor.train_hybrid.remote(rollout_id, **kwargs) for actor in self._actor_handlers]

    def save_model(self, rollout_id, force_sync=False):
        """Save actor model."""
        ray.get([actor.save_model.remote(rollout_id, force_sync=force_sync) for actor in self._actor_handlers])

    def async_update_weights(
        self, *, trace_step: int | None = None, trace_headers: dict[str, str] | None = None
    ) -> list[ray.ObjectRef]:
        trace_options = {}
        if trace_step is not None:
            trace_options["trace_step"] = trace_step
        if trace_headers:
            trace_options["trace_headers"] = trace_headers
        return [actor.update_weights.remote(**trace_options) for actor in self._actor_handlers]

    def update_weights(self) -> None:
        """Broadcast weights from rank 0 to all other ranks."""
        ray.get(self.async_update_weights())

    def async_update_weights_fully_async(
        self,
        rollout_id: int,
        rollout_only: bool = False,
        actor_fwd_only: bool = False,
        *,
        trace_headers: dict[str, str] | None = None,
    ) -> list[ray.ObjectRef]:
        trace_options = {"trace_headers": trace_headers} if trace_headers else {}
        return [
            actor.update_weights_fully_async.remote(
                rollout_id, rollout_only=rollout_only, actor_fwd_only=actor_fwd_only, **trace_options
            )
            for actor in self._actor_handlers
        ]

    def update_weights_fully_async(self, rollout_id, rollout_only=False, actor_fwd_only=False) -> None:
        """Update weights in fully async mode (sends to rollout and
        actor_fwd)."""
        ray.get(
            self.async_update_weights_fully_async(rollout_id, rollout_only=rollout_only, actor_fwd_only=actor_fwd_only)
        )

    def recv_weight_fully_async(self, rollout_id) -> None:
        ray.get([actor.recv_weight_fully_async.remote(rollout_id) for actor in self._actor_handlers])

    def onload(self):
        ray.get([actor.wake_up.remote() for actor in self._actor_handlers])

    def offload(self):
        ray.get([actor.sleep.remote() for actor in self._actor_handlers])

    def clear_memory(self):
        ray.get([actor.clear_memory.remote() for actor in self._actor_handlers])

    def set_rollout_manager(self, rollout_manager: Any):
        ray.get([actor.set_rollout_manager.remote(rollout_manager) for actor in self._actor_handlers])

    def set_genrm_manager(self, genrm_manager: Any):
        """Set the genRM manager for coordinated offload/onload.

        In colocated mode, the genRM manager is used to offload genRM engines
        before training and onload them before rollout, since they share GPU
        resources.
        """
        ray.get([actor.set_genrm_manager.remote(genrm_manager) for actor in self._actor_handlers])
