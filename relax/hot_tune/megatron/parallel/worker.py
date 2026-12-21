# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Rank-local retained SFT weights, gradient buffers and topology reports."""

import os
import sys
import time
from argparse import Namespace
from typing import Any

import ray
import torch
from megatron.core import mpu

from relax.utils.logging_utils import get_logger
from relax.utils.training.tensor_backuper import TensorBackuper


logger = get_logger(__name__)


class RetainedWorker:
    def __init__(self, args: Namespace, model: list, optimizer: Any, scheduler: Any) -> None:
        self.args = args
        self.model = model
        self.optimizer = optimizer
        self.opt_param_scheduler = scheduler
        self._history_reset = False
        settings = args.sft_updates["parallel_topology"]
        started = time.monotonic()
        for child in getattr(self.optimizer, "chained_optimizers", (self.optimizer,)):
            if reserve_cpu_grads := getattr(child.optimizer, "reserve_cpu_grad_storage", None):
                reserve_cpu_grads()
        args._sft_trial.timings["hdo_cpu_grad_reserve_s"] = time.monotonic() - started

        def parameters():
            for index, chunk in enumerate(self.model):
                for name, parameter in chunk.named_parameters():
                    yield f"{index}.{name}", parameter

        self._weights = TensorBackuper.create(parameters, single_tag=None)
        self._weights.backup("initial")
        self._initial_steps = self.opt_param_scheduler.num_steps
        args._sft_trial.cold_grad_sync = True
        self._parameters = parameters
        self._release_standby_grads = bool(settings.get("release_standby_grad_buffers"))
        self._parked_grad_bytes = 0
        if self._release_standby_grads:
            self._validate_grad_buffers()
        self._storage = self._storage_identity()

    def _validate_grad_buffers(self) -> None:
        from relax.hot_tune.megatron.targets import outer_artifact_level

        if not self.args.bf16 or outer_artifact_level(self.model):
            raise ValueError("Releasing standby gradient buffers requires eager BF16 SFT")
        for chunk in self.model:
            if (
                not callable(getattr(chunk, "offload_grad_buffers", None))
                or not callable(getattr(chunk, "restore_grad_buffers", None))
                or getattr(chunk.ddp_config, "nccl_ub", False)
            ):
                raise ValueError("Releasing standby gradient buffers requires unregistered Megatron DDP buffers")
            for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers):
                grad_storage = buffer.grad_data.untyped_storage()
                if (
                    buffer.param_data is None
                    or grad_storage._cdata == buffer.param_data.untyped_storage()._cdata
                    or not grad_storage.resizable()
                    or getattr(buffer, "extra_main_grads", ())
                ):
                    raise ValueError("Releasing standby gradients requires separate resizable DDP gradient buffers")

    def _storage_identity(self) -> tuple:
        return (
            tuple((name, param.data_ptr()) for name, param in self._parameters()),
            tuple(
                (
                    buffer.param_data.data_ptr(),
                    buffer.grad_data.untyped_storage()._cdata
                    if self._release_standby_grads
                    else buffer.grad_data.data_ptr(),
                )
                for chunk in self.model
                for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers)
            ),
            id(self.optimizer),
        )

    def park(self, release_gradients: bool, started: float) -> dict:
        prefetched = time.monotonic()
        torch.cuda.synchronize()
        device_drained = time.monotonic()
        if release_gradients and self._release_standby_grads and not self._parked_grad_bytes:
            self._parked_grad_bytes = sum(
                buffer.grad_data.untyped_storage().nbytes()
                for chunk in self.model
                for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers)
            )
            for chunk in self.model:
                chunk.offload_grad_buffers(synchronize=False, empty_cache=False)
        gradients_released = time.monotonic()
        torch.cuda.empty_cache()
        cache_cleared = time.monotonic()
        history_cleared = cache_cleared
        if self.args.optimizer_cpu_offload:
            for child in getattr(self.optimizer, "chained_optimizers", (self.optimizer,)):
                inner = child.optimizer
                for cpu_optimizer in getattr(inner, "cpu_optimizers", ()):
                    if cpu_optimizer.state:
                        self._history_reset = True
                    cpu_optimizer.state.clear()
                if getattr(inner, "cpu_optimizers", ()):
                    inner.state.clear()
            history_cleared = time.monotonic()
            torch._C._host_emptyCache()
        timings = {
            "prefetch_drain": prefetched - started,
            "cuda_drain": device_drained - prefetched,
            "gradient_release": gradients_released - device_drained,
            "cuda_empty_cache": cache_cleared - gradients_released,
            "optimizer_history_clear": history_cleared - cache_cleared,
            "host_empty_cache": time.monotonic() - history_cleared,
        }
        logger.info(
            "SFT topology park rank=%s grad_bytes=%s timings_s=%s",
            self.args.rank,
            self._parked_grad_bytes,
            timings,
        )
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "rank": self.args.rank,
            "timings_s": timings,
            "parked_gradient_bytes": self._parked_grad_bytes,
            "free_bytes": free_bytes,
            "total_bytes": total_bytes,
            "allocated_bytes": torch.cuda.memory_allocated(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }

    @torch.no_grad()
    def resume(self, revision: int, generation: str, session: Any) -> dict:
        started = time.monotonic()
        self._weights.restore("initial")
        weights_restored = time.monotonic()
        self.optimizer.reload_model_params()
        master_refreshed = time.monotonic()
        restored_grad_bytes = self._parked_grad_bytes
        if restored_grad_bytes:
            for chunk in self.model:
                chunk.restore_grad_buffers(synchronize=False)
            self._parked_grad_bytes = 0
        gradients_restored = time.monotonic()
        self.opt_param_scheduler.num_steps = self._initial_steps
        self.opt_param_scheduler.step(0)
        torch.cuda.synchronize()
        device_drained = time.monotonic()
        if self._storage != self._storage_identity():
            raise RuntimeError("Retained topology parameter or DDP storage changed")
        self.args._sft_executor_generation = generation
        self.args._sft_trial.metrics = None
        self.args._sft_trial.optimizer_ok = False
        torch.cuda.reset_peak_memory_stats()
        session.rejoin_topology(revision)
        return dict(
            topology_snapshot(self.args),
            parameter_storage_reused=True,
            optimizer_reused=True,
            restored_gradient_bytes=restored_grad_bytes,
            resume_timings_s={
                "weight_restore": weights_restored - started,
                "optimizer_master_refresh": master_refreshed - weights_restored,
                "gradient_restore_enqueue": gradients_restored - master_refreshed,
                "scheduler_and_cuda_drain": device_drained - gradients_restored,
            },
            optimizer_history_reset=self._history_reset,
        )


def topology_snapshot(args: Namespace) -> dict:
    dynamo = sys.modules.get("torch._dynamo.utils")
    counters = getattr(dynamo, "counters", {})
    inductor = counters.get("inductor", {})
    return {
        "rank": args.rank,
        "pid": os.getpid(),
        "node": ray.get_runtime_context().get_node_id(),
        "device": torch.cuda.current_device(),
        "tp": mpu.get_tensor_model_parallel_rank(),
        "dp": mpu.get_data_parallel_rank(with_context_parallel=False),
        "tp_size": mpu.get_tensor_model_parallel_world_size(),
        "dp_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
        "pp": mpu.get_pipeline_model_parallel_rank(),
        "pp_size": mpu.get_pipeline_model_parallel_world_size(),
        "cp": mpu.get_context_parallel_rank(),
        "cp_size": mpu.get_context_parallel_world_size(),
        "ep": mpu.get_expert_model_parallel_rank(),
        "ep_size": mpu.get_expert_model_parallel_world_size(),
        "etp": mpu.get_expert_tensor_parallel_rank(),
        "etp_size": mpu.get_expert_tensor_parallel_world_size(),
        "expert_dp": mpu.get_expert_data_parallel_rank(),
        "expert_dp_size": mpu.get_expert_data_parallel_world_size(),
        "metrics": args._sft_trial.metrics,
        "optimizer_updated": args._sft_trial.optimizer_ok,
        "init": args._sft_trial.timings,
        "torch_compile": {
            "graphs": counters.get("stats", {}).get("unique_graphs", 0),
            "inductor_hits": inductor.get("fxgraph_cache_hit", 0),
            "inductor_misses": inductor.get("fxgraph_cache_miss", 0),
        },
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
