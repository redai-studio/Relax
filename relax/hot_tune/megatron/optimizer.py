# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Initialize CPU optimizer state only for the DDP shards used by topology
trials."""

import time
from argparse import Namespace
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any


def optimizer_init_context(args: Namespace, config: Any, model: list, timings: dict | None) -> AbstractContextManager:
    from megatron.core.distributed import DistributedDataParallel as DDP

    update_settings = getattr(args, "sft_updates", None) or {}
    resident_parallel = bool(
        update_settings.get("resident_context_parallel")
        or update_settings.get("resident_expert_parallel")
        or (update_settings.get("parallel_topology") or {}).get("retain_workers")
    )
    skip_unsharded = (
        (timings is not None or resident_parallel)
        and config.optimizer == "adam"
        and config.optimizer_cpu_offload
        and config.use_distributed_optimizer
        and all(isinstance(chunk, DDP) and not chunk.ddp_config.use_megatron_fsdp for chunk in model)
    )
    return skip_unsharded_hdo_init(
        skip_unsharded,
        direct_cpu_copy=resident_parallel or getattr(args, "_sft_reshardable_weight_cache", False),
        timings=timings,
    )


@contextmanager
def skip_unsharded_hdo_init(
    enabled: bool,
    *,
    direct_cpu_copy: bool = False,
    timings: dict | None = None,
    reusable_pinned_storage: list | None = None,
) -> Iterator[None]:
    """Build CPU masters only after Megatron has selected the local DDP
    shards."""
    if not enabled:
        yield
        return

    import megatron.core.optimizer as optimizer_module
    from megatron.core.optimizer import distrib_optimizer

    original = optimizer_module.HybridDeviceOptimizer
    # Megatron's factory constructs an HDO over full parameters. Its DDP wrapper
    # consumes param_groups and defaults, then constructs a separate HDO.
    if distrib_optimizer.HybridDeviceOptimizer is not original:
        yield
        return

    class ShardedHybridOptimizer(original):
        def _get_sub_optimizer_param_groups(self, offload_fraction):
            if not direct_cpu_copy or not self.pin_cpu_params or not self.param_update_in_fp32:
                return super()._get_sub_optimizer_param_groups(offload_fraction)
            params = [param for group in self.param_groups for param in group["params"]]
            if not all(param.is_cuda and param.is_contiguous() for param in params):
                return super()._get_sub_optimizer_param_groups(offload_fraction)
            return _build_pinned_hdo_groups(
                self.param_groups, offload_fraction * sum(p.numel() for p in params), timings, reusable_pinned_storage
            )

        def reserve_cpu_grad_storage(self):
            if not (direct_cpu_copy and self.pin_cpu_grads and self.param_update_in_fp32):
                return
            import torch

            params = [
                parameter
                for parameter in self.gpu_params_map_cpu_copy.values()
                if parameter.dtype == torch.float32 and parameter not in self.cpu_copy_map_grad
            ]
            if params:
                self._reserved_cpu_grads, _ = _allocate_pinned_hdo_masters(params)

        def _set_sub_optimizer_grads(self):
            if (
                direct_cpu_copy
                and self.pin_cpu_grads
                and self.param_update_in_fp32
                and len(self.cpu_copy_map_grad) < len(self.gpu_params_map_cpu_copy)
            ):
                import torch

                missing = [
                    cpu
                    for gpu, cpu in self.gpu_params_map_cpu_copy.items()
                    if cpu not in self.cpu_copy_map_grad
                    and cpu.dtype == torch.float32
                    and getattr(gpu, "decoupled_grad", gpu.grad) is not None
                ]
                if missing:
                    reserved = getattr(self, "_reserved_cpu_grads", {})
                    grads = {parameter: reserved.pop(parameter) for parameter in missing if parameter in reserved}
                    unreserved = [parameter for parameter in missing if parameter not in grads]
                    if unreserved:
                        started = time.monotonic()
                        allocated, _ = _allocate_pinned_hdo_masters(unreserved)
                        grads.update(allocated)
                        if timings is not None:
                            timings["hdo_cpu_grad_allocate_s"] = (
                                timings.get("hdo_cpu_grad_allocate_s", 0.0) + time.monotonic() - started
                            )
                    for parameter, gradient in grads.items():
                        parameter.grad = gradient
                    self.cpu_copy_map_grad.update(grads)
            return super()._set_sub_optimizer_grads()

        def update_fp32_param_by_new_param(self):
            if not direct_cpu_copy or not self.pin_cpu_params:
                return super().update_fp32_param_by_new_param()

            import torch

            with torch.no_grad():
                for param, master in self.param_to_fp32_param.items():
                    master.copy_(param, non_blocking=True)
                for param, master in self.gpu_params_map_cpu_copy.items():
                    if param not in self.param_to_fp32_param:
                        master.copy_(param, non_blocking=True)
            torch.cuda.current_stream().synchronize()

    class UnshardedHybridOptimizer(ShardedHybridOptimizer):
        def _init_sub_optimizers(self):
            pass

    optimizer_module.HybridDeviceOptimizer = UnshardedHybridOptimizer
    if direct_cpu_copy:
        distrib_optimizer.HybridDeviceOptimizer = ShardedHybridOptimizer
    try:
        yield
    finally:
        optimizer_module.HybridDeviceOptimizer = original
        distrib_optimizer.HybridDeviceOptimizer = original


def _build_pinned_hdo_groups(param_groups, offload_threshold, timings=None, reusable_pinned_storage=None):
    """Copy local shards directly to their pinned FP32 master storage."""
    import torch

    cpu_groups = []
    gpu_groups = []
    gpu_to_cpu = {}
    cpu_to_gpu = {}
    fp32_masters = {}
    # Sub-optimizers keep distinct tensor views, but share the underlying pinned
    # allocations. Bound the allocation size except for an indivisible shard.
    offloaded = []
    remaining = offload_threshold
    for group in param_groups:
        for param in group["params"]:
            if remaining <= 0:
                break
            offloaded.append(param)
            remaining -= param.numel()
        if remaining <= 0:
            break
    started = time.monotonic()
    masters, reused = _allocate_pinned_hdo_masters(offloaded, reusable_pinned_storage)
    allocated = time.monotonic()
    for group in param_groups:
        cpu_params = []
        gpu_params = []
        for param in group["params"]:
            master = masters.get(param)
            if master is not None:
                master.copy_(param.detach(), non_blocking=True)
                cpu_params.append(master)
                gpu_to_cpu[param] = master
                cpu_to_gpu[master] = param
            else:
                master = param if param.dtype == torch.float32 else param.detach().to(torch.float32)
                gpu_params.append(master)
            if param.dtype != torch.float32:
                fp32_masters[param] = master
        if cpu_params:
            cpu_groups.append(dict(group, params=cpu_params))
        if gpu_params:
            gpu_groups.append(dict(group, params=gpu_params))
    if gpu_to_cpu:
        torch.cuda.current_stream().synchronize()
    if timings is not None:
        timings["hdo_cpu_allocate_s"] = timings.get("hdo_cpu_allocate_s", 0.0) + allocated - started
        timings["hdo_master_copy_s"] = timings.get("hdo_master_copy_s", 0.0) + time.monotonic() - allocated
        timings["hdo_reused_allocations"] = timings.get("hdo_reused_allocations", 0) + reused
    return cpu_groups, gpu_groups, gpu_to_cpu, cpu_to_gpu, fp32_masters


def _allocate_pinned_hdo_masters(params, reusable_pinned_storage=None):
    import torch

    max_elements = 64 * 1024 * 1024
    masters = {}
    reused = 0
    available = {}
    for storage in reusable_pinned_storage or ():
        available.setdefault(storage.numel(), []).append(storage)
    start = 0
    while start < len(params):
        end = start + 1
        size = params[start].numel()
        while end < len(params) and size + params[end].numel() <= max_elements:
            size += params[end].numel()
            end += 1
        if available.get(size):
            storage = available[size].pop()
            reused += 1
        else:
            storage = torch.empty(size, dtype=torch.float32, device="cpu", pin_memory=True)
        offset = 0
        for param in params[start:end]:
            masters[param] = storage.narrow(0, offset, param.numel()).view_as(param)
            offset += param.numel()
        start = end
    return masters, reused


def training_model_provider(args: Namespace, role: str, provider: Any, timings: dict | None) -> Any:
    # Megatron normally merges experts into the dense optimizer when EP=1 and ETP=TP.
    # Keep the checkpoint's two optimizer groups stable across that boundary, before DDP
    # builds gradient buckets. In this layout EDP and the dense reduction group coincide.
    separate_experts = (
        role == "actor"
        and getattr(args, "rollout_maintenance_id", None)
        and args.num_experts
        and args.dist_ckpt_optim_fully_reshardable
        and args.expert_model_parallel_size == 1
        and (args.expert_tensor_parallel_size or args.tensor_model_parallel_size) == args.tensor_model_parallel_size
    )
    if timings is None and not separate_experts:
        return provider

    def model_provider(*provider_args, **provider_kwargs):
        provider_started = time.monotonic()
        chunk = provider(*provider_args, **provider_kwargs)
        if timings is not None:
            timings["model_provider"] = timings.get("model_provider", 0.0) + time.monotonic() - provider_started
        if separate_experts:
            for name, param in chunk.named_parameters():
                if ".experts." in name:
                    param.allreduce = False
        return chunk

    return model_provider
