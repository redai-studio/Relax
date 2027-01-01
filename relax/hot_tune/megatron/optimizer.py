# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Initialize CPU optimizer state only for the DDP shards used by topology
trials."""

from argparse import Namespace
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from relax.hot_tune.mode import maintenance_id


def optimizer_init_context(
    args: Namespace, config: Any, model: list, *, replay: bool = False
) -> AbstractContextManager:
    from megatron.core.distributed import DistributedDataParallel as DDP

    skip_unsharded = (
        getattr(args, "_sft_trial", None) is not None
        and config.optimizer == "adam"
        and config.optimizer_cpu_offload
        and config.use_distributed_optimizer
        and all(isinstance(chunk, DDP) and not chunk.ddp_config.use_megatron_fsdp for chunk in model)
    )
    return skip_unsharded_hdo_init(skip_unsharded, replay=replay)


@contextmanager
def skip_unsharded_hdo_init(enabled: bool, *, replay: bool = False) -> Iterator[None]:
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

    class UnshardedHybridOptimizer(original):
        def _init_sub_optimizers(self):
            pass

    if replay:
        split = original._get_sub_optimizer_param_groups

        def direct_masters(optimizer: Any, offload_fraction: float) -> tuple:
            groups = optimizer.param_groups
            if (
                offload_fraction != 1
                or not optimizer.param_update_in_fp32
                or not optimizer.pin_cpu_params
                or not all(p.is_cuda for group in groups for p in group["params"])
            ):
                return split(optimizer, offload_fraction)
            return _offload_masters(groups)

        original._get_sub_optimizer_param_groups = direct_masters
    optimizer_module.HybridDeviceOptimizer = UnshardedHybridOptimizer
    try:
        yield
    finally:
        optimizer_module.HybridDeviceOptimizer = original
        if replay:
            original._get_sub_optimizer_param_groups = split


def _offload_masters(groups: list[dict]) -> tuple:
    """Copy each fresh shard straight into its final pinned FP32 master."""
    import torch

    cpu_groups, copies, promoted = [], {}, {}
    for group in groups:
        if not group["params"]:
            continue
        params = []
        for shard in group["params"]:
            master = torch.empty(shard.shape, dtype=torch.float32, device="cpu", pin_memory=True)
            master.copy_(shard.detach(), non_blocking=True)
            copies[shard] = master
            if shard.dtype != torch.float32:
                promoted[shard] = master
            params.append(master)
        cpu_groups.append(dict(group, params=params))
    # CPU optimizers may inspect the masters as soon as the factory returns.
    torch.cuda.current_stream().synchronize()
    return cpu_groups, [], copies, {master: shard for shard, master in copies.items()}, promoted


def training_model_provider(args: Namespace, role: str, provider: Any) -> Any:
    # Megatron normally merges experts into the dense optimizer when EP=1 and ETP=TP.
    # Keep the checkpoint's two optimizer groups stable across that boundary, before DDP
    # builds gradient buckets. In this layout EDP and the dense reduction group coincide.
    separate_experts = (
        role == "actor"
        and maintenance_id(args)
        and args.num_experts
        and args.dist_ckpt_optim_fully_reshardable
        and args.expert_model_parallel_size == 1
        and (args.expert_tensor_parallel_size or args.tensor_model_parallel_size) == args.tensor_model_parallel_size
    )
    if not separate_experts:
        return provider

    def model_provider(*provider_args, **provider_kwargs):
        chunk = provider(*provider_args, **provider_kwargs)
        for name, param in chunk.named_parameters():
            if ".experts." in name:
                param.allreduce = False
        return chunk

    return model_provider
