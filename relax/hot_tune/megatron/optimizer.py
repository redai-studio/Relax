# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Initialize CPU optimizer state only for the DDP shards used by topology
trials."""

import time
from argparse import Namespace
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any

from relax.hot_tune.mode import maintenance_id


def optimizer_init_context(config: Any, model: list, timings: dict | None) -> AbstractContextManager:
    from megatron.core.distributed import DistributedDataParallel as DDP

    skip_unsharded = (
        timings is not None
        and config.optimizer == "adam"
        and config.optimizer_cpu_offload
        and config.use_distributed_optimizer
        and all(isinstance(chunk, DDP) and not chunk.ddp_config.use_megatron_fsdp for chunk in model)
    )
    return skip_unsharded_hdo_init(skip_unsharded)


@contextmanager
def skip_unsharded_hdo_init(enabled: bool) -> Iterator[None]:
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

    optimizer_module.HybridDeviceOptimizer = UnshardedHybridOptimizer
    try:
        yield
    finally:
        optimizer_module.HybridDeviceOptimizer = original


def training_model_provider(args: Namespace, role: str, provider: Any, timings: dict | None) -> Any:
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
