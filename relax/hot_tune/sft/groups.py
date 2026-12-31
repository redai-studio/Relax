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
from relax.hot_tune.megatron.parallel.state import (
    configure_snapshot,
    remove_snapshot,
    replay_steps,
    snapshot_directory,
)
from relax.hot_tune.megatron.state import control_directory
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


class SFTTrainingGroups:
    def __init__(
        self, config: Namespace, num_gpus: int, pgs: Any, runtime_env: dict | None, role: str, stop_event: Event
    ) -> None:
        self.config = config
        self.role = role
        self._stop_event = stop_event
        self._standby_executor = None
        self._standby = None
        directory = control_directory(config)
        topology = config.sft_updates["parallel_topology"]
        if not isinstance(topology, dict):
            raise ValueError("sft_updates.parallel_topology must be a mapping")
        from relax.hot_tune.megatron.parallel.topology import validate_topology_session
        from relax.hot_tune.sft.topology_switch import SFTTopologySwitch

        configure_snapshot(config)
        validate_topology_session(config)
        self.switch = SFTTopologySwitch(
            directory,
            num_gpus,
            float(topology.get("timeout", 300)),
            followup_wait=float(topology.get("followup_wait", 0)),
        )
        self._topology_allocation = (num_gpus, pgs, runtime_env)
        self._prestart_workers = bool(topology.get("prestart_workers"))
        self._window = replay_steps(config)
        self._in_process = bool(snapshot_directory(config))
        self.active, _ = self._allocate_group(config)
        self._ensure_standby_started()

    def before_step(self, step: int, finish_data: Callable[[], None]) -> tuple[Namespace, Any]:
        if self._window and step % self._window:
            return self.config, self.active
        self.config = self.switch.before_step(
            self.config,
            step,
            finish_data,
            self._release if self._in_process else self.active.terminate,
            self._start_group,
        )
        return self.config, self.active

    def _release(self) -> None:
        # Every rank must drop the old training state before any rank starts building.
        try:
            retained = ray.get(self.active.async_inference_call("release_sft_state"), timeout=self.switch.timeout)
        except Exception:
            self.active.terminate()
            raise
        if any(retained):
            logger.warning("SFT worker references survived teardown, replacing all ranks: %s", retained)
            self.active.terminate()
            self.active = None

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
        if not self._in_process:
            return
        self._in_process = False
        if self.active is not None:
            try:
                refs = self.active.async_inference_call("remove_sft_snapshot")
                if refs:  # terminate() clears all worker handles.
                    ray.get(refs, timeout=self.switch.timeout)
                    return
            except Exception:
                logger.warning("SFT worker cleanup failed, retrying on the placement nodes")

        # Initialization or recovery can kill the entire group. Only clean up
        # at session close: replacement workers still need the snapshot for rollback.
        directory = snapshot_directory(self.config)
        try:
            from ray.util.placement_group import placement_group_table
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            size, (placement, bundles, _), _ = self._topology_allocation
            nodes = placement_group_table(placement)["bundles_to_node_id"]
            cleanup = ray.remote(num_cpus=0)(remove_snapshot)
            refs = [
                cleanup.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)).remote(directory)
                for node in {nodes[b] for b in bundles[:size]}
            ]
            ray.get(refs, timeout=self.switch.timeout)
        except Exception:
            logger.exception("Failed to clean up SFT snapshot %s", directory)

    def _allocate_group(self, config: Namespace):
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
        return group, time.monotonic() - started

    def _queue_standby(self, config: Namespace) -> None:
        if self._standby_executor is not None and not self._stop_event.is_set():
            # The existing 0.4-GPU placement-bundle share also fits one set of
            # standby workers. Their models and collectives are still uninitialized.
            self._standby = self._standby_executor.submit(self._allocate_group, config)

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

    def _start_group(self, config: Namespace, timings: dict) -> list[dict]:
        from relax.distributed.ray.actor_group import TrainGroupCleanupError

        timeout = self.switch.timeout
        started = time.monotonic()
        if self._in_process and self.active is not None:
            try:
                ranks = ray.get(self.active.async_inference_call("rebuild_sft_state", config), timeout=timeout)
            except Exception:
                # Recovery must never reuse a partially initialized distributed runtime.
                self.active.terminate()
                self.active = None
                raise
            self.active.args = config
            timings["initialize"] = time.monotonic() - started
            return ranks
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
        started = time.monotonic()
        group.init_and_wait(config, self.role, timeout=max(0.0, timeout - timings["schedule"]))
        timings["initialize"] = time.monotonic() - started
        try:
            ranks = ray.get(group.async_inference_call("sft_topology_snapshot"), timeout=30)
        except Exception:
            group.terminate()
            raise
        self.active = group
        self._queue_standby(config)
        return ranks
