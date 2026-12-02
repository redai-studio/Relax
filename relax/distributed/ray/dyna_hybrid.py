# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission and GPU-memory handoff for Hybrid's trainer-side rollout pool."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import Any

import requests


def validate_dyna_hybrid(args: Any, resources: dict[str, int]) -> None:
    """Keep the experimental lifecycle on the native Megatron GRPO path."""
    grace = getattr(args, "dyna_hybrid_publication_lend_grace_s", 10.0)
    if not isinstance(grace, (int, float)) or not math.isfinite(grace) or grace < 0:
        raise ValueError("Hybrid publication lend grace must be a finite nonnegative number of seconds")
    if (
        not args.hybrid
        or args.train_backend != "megatron"
        or args.advantage_estimator != "grpo"
        or not args.offload_train
        or args.offload_rollout
        or not args.use_dynamic_batch_size
        or resources.keys() != {"actor", "rollout"}
        or not resources["actor"]
        or not resources["rollout"]
        or args.rollout_num_gpus_per_engine <= 0
        or args.rollout_num_gpus_per_engine > args.num_gpus_per_node
        or any(size % args.rollout_num_gpus_per_engine for size in resources.values())
        or args.sglang_dp_size != 1
        or args.sglang_pp_size != 1
        or args.eval_interval is not None
        or any(
            getattr(args, name, None)
            for name in (
                "sglang_config",
                "prefill_num_servers",
                "rollout_external",
                "sglang_router_ip",
                "autoscaler_config",
                "use_fault_tolerance",
                "inference_recovery",
                "use_agentic_rollout",
                "rollout_engine_class_path",
                "custom_generate_function_path",
                "custom_reward_post_process_path",
                "hybrid_weights_backuper_on_gpu",
                "debug_train_only",
                "debug_rollout_only",
            )
        )
    ):
        raise ValueError(
            "Dyna Hybrid requires native Megatron GRPO with offloaded training, dynamic batches, "
            "node-local whole SGLang replicas, an internal Router, and only Actor and Rollout services"
        )


async def park_engines(group: Any) -> None:
    """Close routing and settle GPU memory release before any trainer wakes."""
    engines = group.engines
    async with asyncio.timeout(180):
        removed = await asyncio.gather(
            *(engine.unregister_from_router.remote(wait_for_removal=True) for engine in engines)
        )
        if not all(removed):
            raise RuntimeError("Dyna Hybrid Router removal was not confirmed")
        await asyncio.gather(*(engine.pause_generation.remote(timeout=30) for engine in engines))
        await asyncio.gather(*group.offload())


async def resume_engines(
    group: Any,
    version: str,
    sync_from_permanent_pool: Callable[..., Awaitable[bool]],
) -> None:
    """Restore and verify the policy before Router admission."""
    engines = group.engines
    async with asyncio.timeout(420):
        await asyncio.gather(*group.onload())
        if not await sync_from_permanent_pool(engines):
            raise RuntimeError("Dyna Hybrid could not load the published policy")
        # The seed-to-replica transport copies tensors but does not publish
        # the serving version. Stamp only after every copy was acknowledged.
        results = await asyncio.gather(*(engine.update_weight_version.remote(str(version)) for engine in engines))
        if not all(result.get("success") for result in results):
            raise RuntimeError("Dyna Hybrid could not publish the copied policy version")
        versions = await asyncio.gather(*(engine.get_weight_version.remote() for engine in engines))
        if any(str(actual) != str(version) for actual in versions):
            raise RuntimeError(f"Dyna Hybrid expected rollout version {version}, received {versions}")
        registered = await asyncio.gather(*(engine.register_to_router.remote() for engine in engines))
        if not all(registered):
            raise RuntimeError("Dyna Hybrid Router registration failed")
        urls = set(await asyncio.gather(*(engine.get_url.remote() for engine in engines)))
        await _wait_for_healthy_workers(f"http://{group.router_ip}:{group.router_port}", urls)


async def _wait_for_healthy_workers(router: str, urls: set[str]) -> None:
    def healthy_workers() -> set[str]:
        response = requests.get(f"{router}/workers", timeout=5)
        response.raise_for_status()
        return {row["url"].rstrip("/") for row in response.json()["workers"] if row.get("is_healthy") is True}

    async with asyncio.timeout(60):
        while not urls.issubset(await asyncio.to_thread(healthy_workers)):
            await asyncio.sleep(0.25)
