# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Own SFT training groups and switch layouts at completed step boundaries."""

import time
from argparse import Namespace
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import ray

from relax.distributed.ray.placement_group import allocate_train_group
from relax.hot_tune.sft.state import control_directory
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class SFTTrainingGroups:
    def __init__(
        self, config: Namespace, num_gpus: int, pgs: Any, runtime_env: dict | None, role: str, stop_event: Event
    ) -> None:
        self.config = config
        self.role = role
        self._stop_event = stop_event
        self.weight_cache = None
        self._standby_executor = None
        self._standby = None
        self._parked_groups = {}
        self._parked_memory = {}
        directory = control_directory(config)
        topology = config.sft_updates["parallel_topology"]
        if not isinstance(topology, dict):
            raise ValueError("sft_updates.parallel_topology must be a mapping")
        from relax.hot_tune.megatron.parallel.topology import validate_topology_session
        from relax.hot_tune.sft.topology_switch import SFTTopologySwitch

        validate_topology_session(config)
        self.switch = SFTTopologySwitch(
            directory,
            num_gpus,
            float(topology.get("timeout", 300)),
            followup_wait=float(topology.get("followup_wait", 0)),
        )
        self._topology_allocation = (num_gpus, pgs, runtime_env)
        self._retain_groups = bool(topology.get("retain_workers"))
        release_standby_grads = topology.get("release_standby_grad_buffers", False)
        if type(release_standby_grads) is not bool or release_standby_grads and not self._retain_groups:
            raise ValueError("release_standby_grad_buffers requires a boolean and retained SFT workers")
        if self._retain_groups and (
            not config.bf16
            or not config.use_distributed_optimizer
            or config.actor_num_nodes != 1
            or config.pipeline_model_parallel_size != 1
            or config.lora_rank
            or getattr(config, "fp8", None)
            or getattr(config, "sft_async_prepack", False)
            or bool(
                config.num_experts and (not config.optimizer_cpu_offload or config.expert_tensor_parallel_size != 1)
            )
        ):
            raise ValueError(
                "Retained worker layouts require single-node BF16 PP1 SFT with distributed optimizer. "
                "MoE layouts also require ETP1 and CPU optimizer offload."
            )
        prewarm_layout = topology.get("prewarm_layout")
        if prewarm_layout is not None:
            from relax.hot_tune.megatron.parallel.topology import resolve_sft_topology, sft_topology_layout

            if not self._retain_groups:
                raise ValueError("prewarm_layout requires retained SFT workers")
            prewarm_layout = resolve_sft_topology(config, prewarm_layout, num_gpus)
            if sft_topology_layout(prewarm_layout) == sft_topology_layout(config):
                raise ValueError("prewarm_layout must name a different topology")
        self._prestart_workers = bool(topology.get("prestart_workers")) and not self._retain_groups
        if cache_root := topology.get("shard_cache_root"):
            from pathlib import Path
            from tempfile import TemporaryDirectory

            if config.actor_num_nodes != 1 or not config.bf16 or getattr(config, "fp8", None) or config.lora_rank:
                raise ValueError("The SFT shard cache requires single-node BF16 training without FP8 or LoRA")
            self.weight_cache = TemporaryDirectory(prefix="relax-sft-", dir=Path(cache_root))
            config._sft_weight_cache_root = self.weight_cache.name
            config._sft_reshardable_weight_cache = bool(topology.get("reshardable_weight_cache"))

        self._prewarm_layout = prewarm_layout
        self.active, _ = self._allocate_group(config)
        self._ensure_standby_started()

    def prewarm(self) -> None:
        if self._prewarm_layout is not None:
            self._prewarm_group(self._prewarm_layout)

    def before_step(self, step: int, finish_data: Callable[[], None]) -> tuple[Namespace, Any]:
        self.config = self.switch.before_step(
            self.config,
            step,
            finish_data,
            self._park_group if self._retain_groups else self.active.terminate,
            self._start_group,
        )
        return self.config, self.active

    def after_step(self, local_step: int, wait: Callable) -> None:
        topology = self.switch
        if topology.result is None:
            return
        ranks = wait(self.active.async_inference_call("sft_topology_snapshot"))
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
            ready_compile = {rank["rank"]: rank["torch_compile"] for rank in ready_ranks if "torch_compile" in rank}
            metrics["torch_compile_by_rank"] = {
                str(rank["rank"]): {
                    key: value - ready_compile[rank["rank"]][key] for key, value in rank["torch_compile"].items()
                }
                for rank in ranks
                if rank["rank"] in ready_compile and "torch_compile" in rank
            }
        topology.after_step(local_step, metrics)

    def close(self) -> None:
        if self._standby_executor is not None:
            self._close_standby()
        for group in self._parked_groups.values():
            if group is not self.active:
                try:
                    group.terminate()
                except Exception:
                    logger.exception("Retained SFT worker cleanup failed")
        self._parked_groups.clear()
        self._parked_memory.clear()
        if cache := self.weight_cache:
            try:
                cache.cleanup()
            except OSError:
                logger.exception("Failed to remove the session-local SFT weight cache")
            else:
                self.weight_cache = None

    def _allocate_group(self, config: Namespace, *, standby: bool = False):
        num_gpus, placement, runtime_env = self._topology_allocation
        started = time.monotonic()
        group = allocate_train_group(
            config,
            num_gpus,
            placement,
            runtime_env,
            role=self.role,
            rendezvous_timeout=self.switch.timeout,
        )
        if standby and config.sft_updates["parallel_topology"].get("prewarm_image_workers"):
            try:
                ray.get(
                    group.async_inference_call("prestart_sft_image_workers", config),
                    timeout=max(0.1, self.switch.timeout - (time.monotonic() - started)),
                )
            except Exception:
                group.terminate()
                raise
        return group, time.monotonic() - started

    def _queue_standby(self, config: Namespace) -> None:
        if self._standby_executor is not None and not self._stop_event.is_set():
            # The existing 0.4-GPU placement-bundle share also fits one set of
            # standby workers. Their models and collectives are still uninitialized.
            self._standby = self._standby_executor.submit(self._allocate_group, config, standby=True)

    def _ensure_standby_started(self) -> None:
        if self._prestart_workers and self._standby_executor is None:
            # Start CPU-only preparation while rank initialization or a step is
            # using the current training group.
            self._standby_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sft-standby")
            self._queue_standby(self.config)

    def _close_standby(self) -> None:
        future, self._standby = self._standby, None
        self._standby_executor.shutdown(wait=True, cancel_futures=True)
        self._standby_executor = None
        if future is not None and not future.cancelled():
            try:
                group, _ = future.result()
                group.terminate()
            except Exception:
                logger.exception("SFT standby worker cleanup failed")

    def _prewarm_group(self, config: Namespace) -> None:
        from relax.distributed.ray.actor_group import TrainGroupCleanupError
        from relax.hot_tune.megatron.parallel.topology import sft_topology_layout

        source, target = sft_topology_layout(self.config), sft_topology_layout(config)
        growth = max(1.0, source["tp"] / target["tp"], source["ep"] / target["ep"])
        memory = ray.get(self.active.async_inference_call("park_sft_topology", False), timeout=30)
        if any(rank["free_bytes"] < rank["allocated_bytes"] * growth for rank in memory):
            logger.info("Skipping retained layout prewarm because GPU memory is limited")
            return
        config._sft_join_revision = 0
        try:
            group, _ = self._allocate_group(config, standby=True)
            try:
                group.init_and_wait(config, self.role, timeout=self.switch.timeout)
                memory = ray.get(group.async_inference_call("park_sft_topology"), timeout=30)
            except Exception:
                group.terminate()
                raise
        except TrainGroupCleanupError:
            raise
        except Exception:
            logger.exception("Retained layout prewarm failed")
            return
        layout = tuple(target.items())
        self._parked_groups[layout] = group
        self._parked_memory[layout] = memory

    def _park_group(self) -> list[dict]:
        from relax.hot_tune.megatron.parallel.topology import sft_topology_layout

        layout = tuple(sft_topology_layout(self.config).items())
        memory = ray.get(self.active.async_inference_call("park_sft_topology"), timeout=30)
        self._parked_memory[layout] = memory
        self._parked_groups[layout] = self.active
        return memory

    def _start_group(self, config: Namespace, timings: dict) -> list[dict]:
        from relax.distributed.ray.actor_group import TrainGroupCleanupError
        from relax.hot_tune.megatron.parallel.topology import sft_topology_layout

        timeout = self.switch.timeout
        started = time.monotonic()
        layout = sft_topology_layout(config)
        if self._retain_groups:
            key = tuple(layout.items())
            if retained := self._parked_groups.pop(key, None):
                self._parked_memory.pop(key, None)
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
                self.active = retained
                timings["resume_retained_workers"] = time.monotonic() - started
                return ranks
            previous = sft_topology_layout(self.config)
            previous_key = tuple(previous.items())
            if memory := self._parked_memory.get(previous_key):
                free_bytes = min(rank["free_bytes"] for rank in memory)
                reclaimed_bytes = 0
                for old_key, parked in list(self._parked_groups.items()):
                    if parked is not self.active:
                        parked.terminate()
                        old_memory = self._parked_memory.pop(old_key)
                        reclaimed_bytes += min(rank["allocated_bytes"] for rank in old_memory)
                        del self._parked_groups[old_key]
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
                    self.active.terminate()
                    self._parked_groups.pop(previous_key, None)
                    self._parked_memory.pop(previous_key, None)
        future, self._standby = self._standby, None
        group = None
        if future is not None:
            try:
                group, preparation = future.result()
                timings["standby_prepare"] = preparation
            except TrainGroupCleanupError:
                raise
            except Exception:
                logger.exception("SFT standby workers failed to start, allocating a fresh group")
        if group is None:
            group, _ = self._allocate_group(config)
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
        self.active = group
        self._queue_standby(config)
        return ranks
