# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import threading
import time
from argparse import Namespace
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from typing import Any, Dict, Optional

import ray
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from ray import serve

from relax.components.background_loop import BackgroundLoopRunner
from relax.components.base import Base
from relax.components.recovery import ROLE_DRAINED, RecoveryGate
from relax.distributed.coordination import PeerStepBarrier, RolloutOffloadBarrier
from relax.distributed.ray.inference_sync import complete_inference_step
from relax.distributed.ray.placement_group import allocate_train_group
from relax.distributed.settlement import wait_all
from relax.engine.sft.runtime import (
    is_dpo_mode,
    is_offline_mode,
    overlaps_sft_step_tail,
    sft_partition_ids,
    sft_task_name,
)
from relax.hot_tune.sft.service import SFTControl, load_or_create_token
from relax.hot_tune.sft.state import TOPOLOGY_TARGET, artifact_inbox, control_directory
from relax.utils import tracing
from relax.utils.async_utils import get_async_loop, run
from relax.utils.opd.opd_utils import set_managed_opd_teacher_on_train_group
from relax.utils.tq.lifecycle import attach_tq_client, clear_training_partition
from relax.utils.training.data_fields import build_async_train_data_fields, build_data_fields
from relax.utils.training.intervals import should_save_checkpoint


app = FastAPI()


def _resolve_start_rollout_id(
    configured_step: Optional[int],
    backend_step: int,
    *,
    explicitly_set: bool,
) -> int:
    """Resolve the service step after the backend has loaded its checkpoint."""
    if configured_step is None:
        return backend_step
    if not explicitly_set and configured_step == 0 and backend_step > 1:
        return backend_step
    return configured_step


@serve.deployment(max_ongoing_requests=10, max_queued_requests=20)
@serve.ingress(app)
class Actor(Base):
    """Actor service for training the policy model.

    Supports two execution modes:
    - fully_async: Asynchronous training without waiting for rollout data
    - sync: Waits for rollout data before each training step
    """

    def __init__(
        self,
        healthy: Any,
        pgs: Any,
        num_gpus: int,
        config: Namespace,
        role: str,
        runtime_env: dict = None,
        resume: tuple[str, int, int] | None = None,
    ) -> None:
        super().__init__()

        self.config = config
        self._lock = threading.RLock()
        self.healthy = healthy
        self.role = role
        self._recovery = RecoveryGate(config, role)
        self.rollout_manager = None
        self._managed_lora_publication = False
        self.genrm_manager = None  # Set later via set_genrm_manager if genRM is enabled

        # Threading primitives so the training loop doesn't block the Serve/FastAPI thread
        self._stop_event = threading.Event()
        self._loop_runner = BackgroundLoopRunner()
        self._pending_sft_clear: Future[None] | None = None

        self._sft_topology = None
        self._sft_standby_executor = None
        self._sft_standby = None
        self._sft_parked_groups = {}
        self._sft_parked_memory = {}
        self._sft_retain_groups = False
        prewarm_layout = None
        directory = control_directory(config)
        topology = (getattr(config, "sft_updates", None) or {}).get("parallel_topology")
        if topology:
            if not isinstance(topology, dict):
                raise ValueError("sft_updates.parallel_topology must be a mapping")
            from relax.hot_tune.sft.megatron.parallel.topology import validate_topology_session
            from relax.hot_tune.sft.topology_switch import SFTTopologySwitch

            validate_topology_session(config)
            self._sft_topology = SFTTopologySwitch(
                directory,
                num_gpus,
                float(topology.get("timeout", 300)),
                followup_wait=float(topology.get("followup_wait", 0)),
            )
            self._topology_allocation = (num_gpus, pgs, runtime_env)
            self._sft_retain_groups = bool(topology.get("retain_workers"))
            release_standby_grads = topology.get("release_standby_grad_buffers", False)
            if type(release_standby_grads) is not bool or release_standby_grads and not self._sft_retain_groups:
                raise ValueError("release_standby_grad_buffers requires a boolean and retained SFT workers")
            if self._sft_retain_groups and (
                not config.bf16
                or not config.use_distributed_optimizer
                or config.actor_num_nodes != 1
                or config.pipeline_model_parallel_size != 1
                or config.lora_rank
                or getattr(config, "fp8", None)
                or getattr(config, "sft_async_prepack", False)
                or bool(
                    config.num_experts
                    and (not config.optimizer_cpu_offload or config.expert_tensor_parallel_size != 1)
                )
            ):
                raise ValueError(
                    "Retained worker layouts require single-node BF16 PP1 SFT with distributed optimizer. "
                    "MoE layouts also require ETP1 and CPU optimizer offload."
                )
            prewarm_layout = topology.get("prewarm_layout")
            if prewarm_layout is not None:
                from relax.hot_tune.sft.megatron.parallel.topology import resolve_sft_topology, sft_topology_layout

                if not self._sft_retain_groups:
                    raise ValueError("prewarm_layout requires retained SFT workers")
                prewarm_layout = resolve_sft_topology(config, prewarm_layout, num_gpus)
                if sft_topology_layout(prewarm_layout) == sft_topology_layout(config):
                    raise ValueError("prewarm_layout must name a different topology")
            self._sft_prestart_workers = bool(topology.get("prestart_workers")) and not self._sft_retain_groups
            if cache_root := topology.get("shard_cache_root"):
                from pathlib import Path
                from tempfile import TemporaryDirectory

                if config.actor_num_nodes != 1 or not config.bf16 or getattr(config, "fp8", None) or config.lora_rank:
                    raise ValueError("The SFT shard cache requires single-node BF16 training without FP8 or LoRA")
                self._sft_weight_cache = TemporaryDirectory(prefix="relax-sft-", dir=Path(cache_root))
                config._sft_weight_cache_root = self._sft_weight_cache.name
                config._sft_reshardable_weight_cache = bool(topology.get("reshardable_weight_cache"))

        if resume is not None:
            config.load, config.start_rollout_id, config._actor_weight_version = resume
            config.ckpt_step = None
            config.override_ckpt_iteration = None
            config.no_load_optim = config.no_load_rng = config.only_load_weight = config.finetune = False
            config.override_opt_param_scheduler = False
            config.use_checkpoint_opt_param_scheduler = True
        if self._sft_topology is None:
            self.actor_model = allocate_train_group(
                args=config, num_gpus=num_gpus, pg=pgs, runtime_env=runtime_env, role=self.role
            )
            init_timeout = {}
        else:
            self.actor_model, _ = self._allocate_sft_group(config)
            init_timeout = {"timeout": self._sft_topology.timeout}

        self.data_system_client = attach_tq_client(
            self.config.tq_config,
            role=self.role,
        )

        self._ensure_sft_standby_started()
        try:
            self.steps = self.actor_model.init_and_wait(
                config,
                role=self.role,
                with_ref=(
                    config.kl_coef != 0
                    or config.use_kl_loss
                    or (is_dpo_mode(config) and not config.dpo_reference_free)
                ),
                with_opd_teacher=self.config.opd_teacher_load,
                **init_timeout,
            )
            if resume is not None and set(self.steps) != {config.start_rollout_id}:
                self.actor_model.terminate()
                raise RuntimeError(f"Actor restored steps {self.steps}, expected {config.start_rollout_id}")
            if prewarm_layout is not None:
                self._prewarm_sft_group(prewarm_layout)
        except BaseException:
            if self._sft_standby_executor is not None:
                self._close_sft_standby()
            raise

        self._sft_control = (
            SFTControl(
                directory,
                load_or_create_token(directory, config._hot_tune.mode),
                mode=config._hot_tune.mode,
                inbox=artifact_inbox(config),
            )
            if directory is not None
            else None
        )

        assert len(set(self.steps)) == 1
        configured_step = self.config.start_rollout_id
        self.config.start_rollout_id = _resolve_start_rollout_id(
            configured_step,
            self.steps[0],
            explicitly_set=getattr(self.config, "_start_rollout_id_explicit", configured_step is not None),
        )
        if configured_step is not None and configured_step != self.config.start_rollout_id:
            self._logger.warning(
                "Checkpoint backend restored step %s; overriding auto-derived start_rollout_id=%s",
                self.config.start_rollout_id,
                configured_step,
            )
        self.step = self.config.start_rollout_id
        self._logger.info(f"Actor initialized with starting step {self.step}")

        # Wired by controller in colocate mode. In fully_async / hybrid both
        # stay ``None`` and every barrier-guarded site short-circuits.
        self._rollout_barrier: Optional[RolloutOffloadBarrier] = None
        self._peer_barrier: Optional[PeerStepBarrier] = None

    def set_rollout_manager(self, rollout_manager: Any) -> None:
        """Set the rollout manager and initialize weights."""
        self.rollout_manager = rollout_manager
        if self.config.train_backend == "megatron":
            self._managed_lora_publication = ray.get(rollout_manager.get_lora_training_config.remote()) is not None
        self.actor_model.set_rollout_manager(self.rollout_manager)

        # The backend owns sync and offload lifecycles. SFT syncs before predict.
        if (not self.config.fully_async or self.config.hybrid) and not is_offline_mode(self.config):
            self.actor_model.update_weights()

    def rebind_rollout_manager(self, rollout_manager: Any) -> None:
        """Replace the inference target while the original training workers are
        idle."""
        self.rollout_manager = rollout_manager
        if self.config.train_backend == "megatron":
            self._managed_lora_publication = ray.get(rollout_manager.get_lora_training_config.remote()) is not None
        wait_all(self.actor_model.async_inference_call("set_rollout_manager", rollout_manager))

    def recovery_update_weights_colocate(
        self, engines: list, engine_lock: Any, engine_gpu_counts: list[int], engine_gpu_offsets: list[int]
    ) -> None:
        wait_all(
            self.actor_model.async_inference_call(
                "recovery_update_weights_colocate", engines, engine_lock, engine_gpu_counts, engine_gpu_offsets
            )
        )

    def save_for_restart(self, directory: str, step: int) -> int:
        if self.step != step or not self._recovery.drained:
            raise RuntimeError("Actor must drain at the requested step before saving")
        versions = wait_all(self.actor_model.async_inference_call("save_for_restart", directory, step))
        if len(set(versions)) != 1:
            raise RuntimeError(f"Inconsistent Actor weight versions: {versions}")
        return versions[0]

    def stop_for_recovery(self) -> None:
        self.actor_model.terminate()

    def disconnect_actor(self) -> None:
        wait_all(self.actor_model.async_inference_call("disconnect_actor"))

    def reset_inference_transport(self, role: str) -> None:
        wait_all(self.actor_model.async_inference_call("reset_inference_transport", role))

    def set_barriers(
        self,
        *,
        rollout: Optional[RolloutOffloadBarrier] = None,
        peers: Optional[PeerStepBarrier] = None,
    ) -> None:
        self._rollout_barrier = rollout
        self._peer_barrier = peers

    def set_genrm_manager(self, genrm_manager: Any) -> None:
        """Set the genRM manager(s) for coordinated offload/onload.

        ``genrm_manager`` is a list of manager handles -- one per genRM
        instance (a single-instance config still passes a one-element list). In
        colocated mode, they are used to offload genRM engines before training
        and onload them before rollout, since they share GPU resources.
        """
        self.genrm_manager = genrm_manager
        self.actor_model.set_genrm_manager(self.genrm_manager)
        self._logger.info("GenRM manager(s) set on Actor for coordinated offload/onload")

    def set_teacher_manager(self, teacher_manager: Any) -> None:
        """Set the managed OPD teacher manager for coordinated
        offload/onload."""
        set_managed_opd_teacher_on_train_group(self.actor_model, teacher_manager)
        self._logger.info("Teacher manager set on Actor for coordinated offload/onload")

    def update_weights_fully_async(
        self,
        rollout_only: bool = False,
        actor_fwd_only: bool = False,
        recovery_token: dict | None = None,
        expected_rollout_actor_ids: Optional[list[str]] = None,
        sync_step: int = 0,
    ) -> None:
        from relax.utils.fault_events.receipts import emit_receipt

        sync_options = dict(rollout_only=rollout_only, actor_fwd_only=actor_fwd_only)
        if expected_rollout_actor_ids is not None:
            sync_options["expected_rollout_actor_ids"] = expected_rollout_actor_ids
        try:
            self._recovery.wait_for_maintenance(
                self.actor_model.async_inference_call("update_weights_fully_async", sync_step, **sync_options)
            )
        except Exception:
            emit_receipt(self, recovery_token, "actor_send", "failed")
            raise
        emit_receipt(self, recovery_token, "actor_send", "succeeded")

    async def run(self) -> str | None:
        await self._loop_runner.run(self._background_run, before_start=self._reset_consumption)
        return ROLE_DRAINED if self._recovery.drained else None

    def _reset_consumption(self) -> None:
        for partition_id in sft_partition_ids(self.config, self.step):
            self.data_system_client.reset_consumption(
                partition_id=partition_id,
                task_name=sft_task_name(self.config, component="actor"),
            )

    def _background_run(self) -> None:
        """The actual training loop running in a background thread.

        This is a near-direct translation of the original run() logic but uses
        thread-safe access to `self.step` and respects a stop event.
        """

        self._ensure_sft_standby_started()
        try:
            while True:
                if self._pending_sft_clear is not None and self._pending_sft_clear.done():
                    self._finish_sft_clear()
                if self._stop_event.is_set():
                    break

                with self._lock:
                    local_step = self.step

                if local_step >= self.config.num_rollout:
                    self._logger.info("All training steps finished")
                    break

                if getattr(self, "_sft_topology", None) is not None:
                    self._sft_topology.wait_followup()
                    if self._stop_event.is_set():
                        break
                    self.config = self._sft_topology.before_step(
                        self.config,
                        local_step,
                        self._finish_sft_clear,
                        self._park_sft_group
                        if getattr(self, "_sft_retain_groups", False)
                        else self.actor_model.terminate,
                        self._start_sft_group,
                    )

                if not self.config.fully_async and self.config.colocate and not self.config.debug_train_only:
                    if not self._wait_for_rollout_data():
                        continue

                fields = ()
                if self._recovery.state is not None:
                    fields = (
                        build_async_train_data_fields(self.config)
                        if self.config.fully_async and not getattr(self.config, "hybrid", False)
                        else build_data_fields(self.config, consumer="actor")
                    )
                local_step = self._recovery.admit(local_step, self.data_system_client, fields, self._stop_event)
                if local_step is None:
                    break
                self.step = local_step
                try:
                    self._run_training_step(local_step)
                except Exception as exc:
                    self._recovery.fail(exc)
                    raise
                finally:
                    self._recovery.leave()
            self._finish_sft_clear()

        except Exception as e:
            if topology := getattr(self, "_sft_topology", None):
                topology.abort_step(e)
            try:
                self._finish_sft_clear()
            except Exception:
                self._logger.exception("SFT partition cleanup also failed during shutdown")
            error_msg = f"Actor training failed at step {self.step}: {type(e).__name__}: {str(e)}"
            self._logger.exception(error_msg)
            try:
                # Acknowledge the report before waiting for the supervisor. A failed
                # report must not hide the original training exception.
                ray.get(self.healthy.report_error.remote("actor", error_msg), timeout=30)
            except Exception:
                self._logger.exception("Failed to report actor training failure")
                raise e
            if getattr(self.config, "use_health_check", False):
                # Keep run() pending until recovery stops/deletes this replica.
                # Returning here races the health checker and reports false success.
                self._stop_event.wait()
            raise
        finally:
            if getattr(self, "_sft_standby_executor", None) is not None:
                self._close_sft_standby()
            for group in getattr(self, "_sft_parked_groups", {}).values():
                if group is not self.actor_model:
                    try:
                        group.terminate()
                    except Exception:
                        self._logger.exception("Retained SFT worker cleanup failed")
            self._cleanup_sft_weight_cache()

        # A requested stop is incomplete training, but not a health failure.
        if self.step < self.config.num_rollout and not self._recovery.drained:
            raise RuntimeError("Actor stopped before all training steps finished")

    @tracing.traced(tracing.stages.actor_step, step="local_step")
    def _run_training_step(self, local_step: int) -> None:
        """Train and clear consumed data before committing the next step."""
        self._logger.info(f"Actor training step {local_step}/{self.config.num_rollout}")
        did_train = self._execute_training()
        self._logger.info(f"Actor training completed step {local_step}/{self.config.num_rollout}")
        topology = getattr(self, "_sft_topology", None)
        if topology is not None and topology.result is not None:
            ranks = self._recovery.wait(self.actor_model.async_inference_call("sft_topology_snapshot"))
            metrics = next((rank["metrics"] for rank in ranks if rank["metrics"] is not None), None)
            if metrics is not None:
                metrics["optimizer_updated"] = all(rank["optimizer_updated"] for rank in ranks)
                metrics["peak_allocated_bytes"] = max(rank["peak_allocated_bytes"] for rank in ranks)
                metrics["peak_reserved_bytes"] = max(rank["peak_reserved_bytes"] for rank in ranks)
                ready_ranks = topology.result.get("recovery_ranks", topology.result.get("ranks", ()))
                init_grad = {
                    rank["rank"]: (rank.get("init") or {}).get("hdo_cpu_grad_allocate_s", 0.0) for rank in ready_ranks
                }
                metrics["hdo_cpu_grad_allocate_s"] = max(
                    (rank.get("init") or {}).get("hdo_cpu_grad_allocate_s", 0.0) - init_grad.get(rank["rank"], 0.0)
                    for rank in ranks
                )
                ready_compile = {
                    rank["rank"]: rank["torch_compile"] for rank in ready_ranks if "torch_compile" in rank
                }
                metrics["torch_compile_by_rank"] = {
                    str(rank["rank"]): {
                        key: value - ready_compile[rank["rank"]][key] for key, value in rank["torch_compile"].items()
                    }
                    for rank in ranks
                    if rank["rank"] in ready_compile and "torch_compile" in rank
                }
            topology.after_step(local_step, metrics)

        self._finish_sft_clear()
        if did_train and overlaps_sft_step_tail(self.config):
            self._pending_sft_clear = asyncio.run_coroutine_threadsafe(
                self._clear_sft_step(local_step), get_async_loop().loop
            )
        elif did_train:
            for partition_id in sft_partition_ids(self.config, local_step):
                run(clear_training_partition(self.data_system_client, partition_id))
            self._logger.info(f"Actor cleared data for step {local_step}/{self.config.num_rollout}")
        # Heartbeat submission is best-effort; training and data errors must propagate.
        with suppress(Exception):
            self.healthy.update_heartbeat.remote("actor", local_step + 1)
        with self._lock:
            self.step = local_step + 1

    def _cleanup_sft_weight_cache(self) -> None:
        if cache := getattr(self, "_sft_weight_cache", None):
            try:
                cache.cleanup()
            except OSError:
                self._logger.exception("Failed to remove the session-local SFT weight cache")
            else:
                self._sft_weight_cache = None

    def _allocate_sft_group(self, config: Namespace, *, standby: bool = False):
        num_gpus, placement, runtime_env = self._topology_allocation
        started = time.monotonic()
        group = allocate_train_group(
            config,
            num_gpus,
            placement,
            runtime_env,
            role=self.role,
            rendezvous_timeout=self._sft_topology.timeout,
        )
        if standby and config.sft_updates["parallel_topology"].get("prewarm_image_workers"):
            try:
                ray.get(
                    group.async_inference_call("prestart_sft_image_workers", config),
                    timeout=max(0.1, self._sft_topology.timeout - (time.monotonic() - started)),
                )
            except Exception:
                group.terminate()
                raise
        return group, time.monotonic() - started

    def _queue_sft_standby(self, config: Namespace) -> None:
        if self._sft_standby_executor is not None and not self._stop_event.is_set():
            # The existing 0.4-GPU placement-bundle share also fits one set of
            # standby workers. Their models and collectives are still uninitialized.
            self._sft_standby = self._sft_standby_executor.submit(self._allocate_sft_group, config, standby=True)

    def _ensure_sft_standby_started(self) -> None:
        if getattr(self, "_sft_prestart_workers", False) and self._sft_standby_executor is None:
            # Start CPU-only preparation while rank initialization or a step is
            # using the current training group.
            self._sft_standby_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sft-standby")
            self._queue_sft_standby(self.config)

    def _close_sft_standby(self) -> None:
        future, self._sft_standby = self._sft_standby, None
        self._sft_standby_executor.shutdown(wait=True, cancel_futures=True)
        self._sft_standby_executor = None
        if future is not None and not future.cancelled():
            try:
                group, _ = future.result()
                group.terminate()
            except Exception:
                self._logger.exception("SFT standby worker cleanup failed")

    def _prewarm_sft_group(self, config: Namespace) -> None:
        from relax.distributed.ray.actor_group import TrainGroupCleanupError
        from relax.hot_tune.sft.megatron.parallel.topology import sft_topology_layout

        source, target = sft_topology_layout(self.config), sft_topology_layout(config)
        growth = max(1.0, source["tp"] / target["tp"], source["ep"] / target["ep"])
        memory = ray.get(self.actor_model.async_inference_call("park_sft_topology", False), timeout=30)
        if any(rank["free_bytes"] < rank["allocated_bytes"] * growth for rank in memory):
            self._logger.info("Skipping retained layout prewarm because GPU memory is limited")
            return
        config._sft_join_revision = 0
        try:
            group, _ = self._allocate_sft_group(config, standby=True)
            try:
                group.init_and_wait(config, self.role, timeout=self._sft_topology.timeout)
                memory = ray.get(group.async_inference_call("park_sft_topology"), timeout=30)
            except Exception:
                group.terminate()
                raise
        except TrainGroupCleanupError:
            raise
        except Exception:
            self._logger.exception("Retained layout prewarm failed")
            return
        layout = tuple(target.items())
        self._sft_parked_groups[layout] = group
        self._sft_parked_memory[layout] = memory

    def _park_sft_group(self) -> list[dict]:
        from relax.hot_tune.sft.megatron.parallel.topology import sft_topology_layout

        layout = tuple(sft_topology_layout(self.config).items())
        memory = ray.get(self.actor_model.async_inference_call("park_sft_topology"), timeout=30)
        self._sft_parked_memory[layout] = memory
        self._sft_parked_groups[layout] = self.actor_model
        return memory

    def _start_sft_group(self, config: Namespace, timings: dict) -> list[dict]:
        from relax.distributed.ray.actor_group import TrainGroupCleanupError
        from relax.hot_tune.sft.megatron.parallel.topology import sft_topology_layout

        timeout = self._sft_topology.timeout
        started = time.monotonic()
        layout = sft_topology_layout(config)
        if self._sft_retain_groups:
            key = tuple(layout.items())
            if retained := self._sft_parked_groups.pop(key, None):
                self._sft_parked_memory.pop(key, None)
                try:
                    ranks = ray.get(
                        retained.async_inference_call(
                            "resume_sft_topology", config._sft_join_revision, config._sft_executor_generation
                        ),
                        timeout=timeout,
                    )
                    if any(any(rank[f"{axis}_size"] != size for axis, size in layout.items()) for rank in ranks):
                        raise RuntimeError("Retained worker layout differs from the topology plan")
                except Exception:
                    retained.terminate()
                    raise
                self.actor_model = retained
                timings["resume_retained_workers"] = time.monotonic() - started
                return ranks
            previous = sft_topology_layout(self.config)
            previous_key = tuple(previous.items())
            if memory := self._sft_parked_memory.get(previous_key):
                free_bytes = min(rank["free_bytes"] for rank in memory)
                reclaimed_bytes = 0
                for old_key, parked in list(self._sft_parked_groups.items()):
                    if parked is not self.actor_model:
                        parked.terminate()
                        old_memory = self._sft_parked_memory.pop(old_key)
                        reclaimed_bytes += min(rank["allocated_bytes"] for rank in old_memory)
                        del self._sft_parked_groups[old_key]
                tp_growth = previous["tp"] / layout["tp"] - 1
                estimate = max(
                    rank["peak_allocated_bytes"] + int(rank["allocated_bytes"] * tp_growth) for rank in memory
                )
                timings["retained_admission"] = {
                    "free_bytes": free_bytes,
                    "evicted_allocated_bytes": reclaimed_bytes,
                    "estimated_required_bytes": estimate,
                }
                if free_bytes + reclaimed_bytes < estimate:
                    self.actor_model.terminate()
                    self._sft_parked_groups.pop(previous_key, None)
                    self._sft_parked_memory.pop(previous_key, None)
        future, self._sft_standby = self._sft_standby, None
        group = None
        if future is not None:
            try:
                group, preparation = future.result()
                timings["standby_prepare"] = preparation
            except TrainGroupCleanupError:
                raise
            except Exception:
                self._logger.exception("SFT standby workers failed to start, allocating a fresh group")
        if group is None:
            group, _ = self._allocate_sft_group(config)
        timings["schedule"] = time.monotonic() - started
        try:
            started = time.monotonic()
            group.init_and_wait(config, self.role, timeout=max(0.1, timeout - timings["schedule"]))
            timings["initialize"] = time.monotonic() - started
            ranks = ray.get(group.async_inference_call("sft_topology_snapshot"), timeout=30)
            if any(any(rank[f"{axis}_size"] != size for axis, size in layout.items()) for rank in ranks):
                raise RuntimeError("Effective Megatron rank layout differs from the topology plan")
        except Exception:
            group.terminate()
            raise
        self.actor_model = group
        self._queue_sft_standby(config)
        return ranks

    async def _clear_sft_step(self, step: int) -> None:
        started = time.perf_counter()
        results = await asyncio.gather(
            *(
                clear_training_partition(self.data_system_client, name)
                for name in sft_partition_ids(self.config, step)
            ),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        self._logger.info(f"SFT cleared step {step} in {time.perf_counter() - started:.4f}s")

    def _finish_sft_clear(self) -> None:
        pending = self._pending_sft_clear
        self._pending_sft_clear = None
        if pending is not None:
            pending.result()

    def _wait_for_rollout_data(self) -> bool:
        """Wait for rollout data to be ready in async colocate mode.

        Returns:
            True if data is ready and training can proceed,
            False if should continue waiting (caller should skip this iteration)
        """
        if self._recovery.state is not None:
            status = ray.get(self._recovery.state.snapshot.remote())
            if status["paused"]:
                if status.get("maintenance_role") == "actor":
                    return True  # Let the admission gate acknowledge the drain.
                time.sleep(0.05)
                return False
            if self.config.offload_rollout and self._rollout_barrier is not None:
                try:
                    if not self._rollout_barrier.is_offloaded_sync():
                        time.sleep(0.05)
                        return False
                except Exception:
                    if not ray.get(self._recovery.state.snapshot.remote())["paused"]:
                        raise
                    return False
            return True
        partition_list = run(self.data_system_client.async_get_partition_list())
        if not partition_list or not all(
            partition_id in partition_list for partition_id in sft_partition_ids(self.config, self.step)
        ):
            time.sleep(1)
            return False

        # Colocate: block until rollout(SGLang) has offloaded so wake_up/onload
        # of actor weights doesn't collide with SGLang's static KV pool.
        # Offline training skips the barrier. Only SFT can have a passive
        # rollout server driven by /predict, with no async GPU contention.
        if is_offline_mode(self.config):
            return True
        if self.config.offload_rollout and self._rollout_barrier is not None:
            self._rollout_barrier.wait_offloaded_sync()

        # PPO colocate: also block until critic has finished this round
        # (sleep + step increment) so critic's resident weights are off the
        # shared card before actor wakes up. Skip during critic-only warmup —
        # ``_execute_training`` handles that case explicitly.
        if (
            self._peer_barrier is not None
            and not self._peer_barrier.is_empty()
            and self.step >= getattr(self.config, "num_critic_only_steps", 0)
        ):
            self._peer_barrier.wait_completed_round_sync(self.step)

        return True

    def _execute_training(self) -> bool:
        """Execute training for the current step.

        Handles critic-only phase, training method selection (sync vs async),
        and model saving based on configuration.

        Returns:
            True when actor training ran and this service owns partition cleanup.
        """
        # Skip training during critic-only phase.
        # But we still must trigger actor.update_weights: it is the only path
        # that calls rollout_manager.onload_weights / onload_kv on SGLang.
        # Without it, SGLang's resume_memory_occupation only remaps the weight
        # region — the contents are uninitialized, so the next rollout's
        # generate produces garbage tokens. The NCCL broadcast inside
        # update_weights is what actually populates SGLang's weight memory
        # (push is idempotent since actor didn't train, but not optional).
        if self.step < self.config.num_critic_only_steps:
            if (
                getattr(self.config, "use_critic", False)
                and getattr(self.config, "offload_rollout", False)
                and (not self.config.fully_async or self.config.hybrid)
            ):
                # Wait for critic to finish this round before triggering
                # update_weights, otherwise SGLang onload collides with
                # critic still training on the same GPUs.
                if self._peer_barrier is not None:
                    self._peer_barrier.wait_completed_round_sync(self.step)
                self.actor_model.update_weights()
            return False

        with tracing.stages.train_step("actor", step=self.step) as span:
            headers = span.headers()
            trace_options = {"trace_headers": headers} if headers else {}
            if self.config.hybrid:
                refs = self.actor_model.train_hybrid(self.step, **trace_options)
            elif self.config.fully_async:
                refs = self.actor_model.train_fully_async(self.step, **trace_options)
            else:
                refs = self.actor_model.async_train(self.step, **trace_options)
            self._recovery.wait(refs)
        if self.config.train_backend == "megatron":

            def synchronize_inference() -> None:
                from relax.hot_tune.rollout import update_directory

                has_rollout = self.rollout_manager is not None
                manages_cadence = self.config.hybrid and has_rollout and update_directory(self.config) is not None
                if manages_cadence and not ray.get(self.rollout_manager.rollout_weight_sync_due.remote(self.step)):
                    self._recovery.wait(self.actor_model.async_inference_call("finish_training_metrics", self.step))
                    return
                published = complete_inference_step(
                    self.config,
                    self.actor_model,
                    self.step,
                    has_rollout=has_rollout,
                    managed=self._managed_lora_publication,
                    settle=self._recovery.wait,
                )
                if manages_cadence and published:
                    ray.get(self.rollout_manager.report_rollout_weight_sync.remote(self.step))

            synchronized = self._recovery.synchronize(synchronize_inference)
            if not synchronized:
                self._recovery.wait(
                    self.actor_model.async_inference_call("finish_training_after_skipped_sync", self.step)
                )
        if self.config.fully_async and not self.config.hybrid:
            self._maybe_save_model()
        return True

    def _maybe_save_model(self) -> None:
        """Save model checkpoint if save interval is reached."""
        if should_save_checkpoint(self.config, self.step + 1):
            self.actor_model.save_model(self.step, force_sync=self.step + 1 == self.config.num_rollout)

    @tracing.traced(tracing.stages.actor_step, step="step")
    def train(self, step: int, clear_data: bool = True) -> Dict[str, Any]:
        """Execute a single training step (for external control).

        This method is called by ServiceController/RLSP for fine-grained control.
        It supports interactive debugging by allowing step-by-step execution.

        Args:
            step: The training step number to execute
            clear_data: Whether to clear data partition after training (default: True)

        Returns:
            Dict containing training metrics and status
        """
        import time

        if getattr(self, "_sft_topology", None) is not None:
            raise RuntimeError("Parallel SFT trials require the continuous Actor training loop")
        self._logger.info(f"Actor.train called with step={step}, clear_data={clear_data}")
        self.step = step

        start_time = time.time()
        metrics = {}

        try:
            # Check if rollout data is available for this step
            partition_ids = sft_partition_ids(self.config, step)
            partition_list = run(self.data_system_client.async_get_partition_list())

            if partition_list is not None and all(partition_id in partition_list for partition_id in partition_ids):
                self._logger.info(f"Data available for step {step}, executing training")

                # Execute training
                did_train = self._execute_training()

                # Only clear partition data if clear_data is True
                if clear_data and did_train:
                    for partition_id in partition_ids:
                        run(clear_training_partition(self.data_system_client, partition_id))
                    self._logger.info(f"Cleared data partitions: {partition_ids}")
                elif clear_data:
                    self._logger.info(f"Skipped clearing partitions after skipped actor step: {partition_ids}")
                else:
                    self._logger.info(f"Keeping data partitions (clear_data=False): {partition_ids}")

                metrics["data_consumed"] = True
                metrics["elapsed_time"] = time.time() - start_time
                metrics["success"] = True
            else:
                self._logger.warning(f"No data available for step {step}, skipping training")
                metrics["data_consumed"] = False
                metrics["success"] = True
                metrics["message"] = f"No data in partitions {partition_ids}"

        except Exception as e:
            self._logger.error(f"Training failed at step {step}: {e}")
            metrics["success"] = False
            metrics["error"] = str(e)

        return metrics

    async def stop(self) -> None:
        """Signal the background training loop to stop and wait for the thread
        to join.

        This is optional but useful for graceful shutdown in tests or service
        stops.
        """
        self._stop_event.set()
        if getattr(self, "_sft_topology", None) is not None:
            self._sft_topology.notify_followup()
        if await self._loop_runner.join(timeout=5):
            self._cleanup_sft_weight_cache()

    # --- HTTP endpoints for restart / recovery (bypass Ray Serve handle) ---

    def _authorized_sft_control(self, authorization: str | None) -> SFTControl:
        if self._sft_control is None:
            raise HTTPException(404, "SFT updates are disabled for this job")
        self._sft_control.authorize(authorization)
        return self._sft_control

    @app.post("/sft/updates/plan", status_code=202)
    def http_sft_plan(
        self, body: dict, authorization: str | None = Header(None), idempotency_key: str | None = Header(None)
    ) -> dict:
        response = self._authorized_sft_control(authorization).plan(body, idempotency_key)
        if self._sft_topology is not None and body["target"] == TOPOLOGY_TARGET:
            self._sft_topology.plan(self.config, self.step, response["id"])
        return response

    @app.post("/sft/updates", status_code=202)
    def http_sft_apply(
        self, body: dict, authorization: str | None = Header(None), idempotency_key: str | None = Header(None)
    ) -> dict:
        response = self._authorized_sft_control(authorization).apply(body, idempotency_key)
        if self._sft_topology is not None:
            self._sft_topology.notify_followup()
        return response

    @app.get("/sft/updates/{identifier}")
    def http_sft_status(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).status(identifier)

    @app.post("/sft/updates/{identifier}/rollback", status_code=202)
    def http_sft_rollback(
        self,
        identifier: str,
        body: dict,
        authorization: str | None = Header(None),
        idempotency_key: str | None = Header(None),
    ) -> dict:
        response = self._authorized_sft_control(authorization).rollback(identifier, body, idempotency_key)
        if self._sft_topology is not None:
            self._sft_topology.notify_followup()
        return response

    @app.get("/sft/call-sites")
    def http_sft_call_sites(self, authorization: str | None = Header(None)) -> dict:
        control = self._authorized_sft_control(authorization)
        return control.snapshot({"targets": control.call_sites()})["targets"]

    @app.post("/sft/artifacts", status_code=202)
    def http_sft_register_artifact(self, body: dict, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).register_artifact(body)

    @app.get("/sft/artifacts/{identifier}")
    def http_sft_artifact_status(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).artifact_status(identifier)

    @app.post("/sft/profiles", status_code=202)
    def http_sft_profile(self, body: dict, authorization: str | None = Header(None)) -> dict:
        response = self._authorized_sft_control(authorization).schedule_profile(body)
        if self._sft_topology is not None:
            self._sft_topology.notify_followup()
        return response

    @app.get("/sft/profiles/{identifier}")
    def http_sft_profile_status(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).profile_status(identifier)

    @app.delete("/sft/profiles/{identifier}", status_code=202)
    def http_sft_profile_cancel(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).cancel_profile(identifier)

    @app.post("/sft/captures", status_code=202)
    def http_sft_capture(self, body: dict, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).schedule_capture(body)

    @app.get("/sft/captures/{identifier}")
    def http_sft_capture_status(self, identifier: str, authorization: str | None = Header(None)) -> dict:
        return self._authorized_sft_control(authorization).capture_status(identifier)

    @app.get("/sft/captures/{identifier}/ranks/{rank}")
    def http_sft_capture_file(
        self, identifier: str, rank: int, authorization: str | None = Header(None)
    ) -> FileResponse:
        return self._authorized_sft_control(authorization).capture_file(identifier, rank)

    @app.get("/get_step")
    def http_get_step(self) -> dict:
        return {"step": self.get_step()}

    @app.post("/set_step")
    def http_set_step(self, step: int) -> dict:
        self.set_step(step)
        return {"status": "ok"}

    @app.post("/stop_service")
    async def http_stop(self) -> dict:
        await self.stop()
        return {"status": "ok"}
