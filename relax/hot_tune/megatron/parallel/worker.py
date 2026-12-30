# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Verify the effective Megatron groups before any replacement rank starts training."""

import os
import sys
from argparse import Namespace

import ray
import torch
from megatron.core import mpu


def group_sizes() -> dict[str, int]:
    return {
        "tp": mpu.get_tensor_model_parallel_world_size(),
        "dp": mpu.get_data_parallel_world_size(with_context_parallel=False),
        "pp": mpu.get_pipeline_model_parallel_world_size(),
        "cp": mpu.get_context_parallel_world_size(),
        "ep": mpu.get_expert_model_parallel_world_size(),
        "etp": mpu.get_expert_tensor_parallel_world_size(),
    }


def verify_layout(expected: dict[str, int]) -> None:
    actual = group_sizes()
    if actual != expected:
        raise RuntimeError(f"Effective Megatron rank layout {actual} differs from the topology plan {expected}")


def topology_snapshot(args: Namespace) -> dict:
    dynamo = sys.modules.get("torch._dynamo.utils")
    counters = getattr(dynamo, "counters", {})
    inductor = counters.get("inductor", {})
    return {
        **{f"{axis}_size": size for axis, size in group_sizes().items()},
        "rank": args.rank,
        "pid": os.getpid(),
        "node": ray.get_runtime_context().get_node_id(),
        "device": torch.cuda.current_device(),
        "tp": mpu.get_tensor_model_parallel_rank(),
        "dp": mpu.get_data_parallel_rank(with_context_parallel=False),
        "pp": mpu.get_pipeline_model_parallel_rank(),
        "cp": mpu.get_context_parallel_rank(),
        "ep": mpu.get_expert_model_parallel_rank(),
        "etp": mpu.get_expert_tensor_parallel_rank(),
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
