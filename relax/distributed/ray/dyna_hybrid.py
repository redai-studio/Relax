# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission and GPU-memory handoff for Hybrid's trainer-side rollout pool."""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any

import ray
import requests

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def validate_dyna_hybrid(args: Any, resources: dict[str, int]) -> None:
    """Keep the experimental lifecycle on the native Megatron GRPO path."""
    if not (args.fully_async and args.enable_weights_backuper and args.compute_advantages_and_returns):
        raise ValueError(
            "Dyna Hybrid requires fully_async, enable_weights_backuper and "
            "compute_advantages_and_returns in the final config"
        )
    if getattr(args, "lora_rank", 0) > 0 and getattr(args, "lora_adapter_mode", False):
        raise ValueError("Dyna Hybrid does not support --lora-adapter-mode on temporary rollout replicas")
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


class DynaHybridRolloutMixin:
    """RolloutManager RPCs and state for the trainer-side GPU pool."""

    def _init_dyna_hybrid(self, args: Any) -> None:
        self._dyna_hybrid_group = getattr(args, "_dyna_hybrid_group", None)
        if self._dyna_hybrid_group is not None:
            args._dyna_hybrid_group = None
        self._dyna_hybrid_active = False

    def _dyna_hybrid_groups(self) -> list:
        group = getattr(self, "_dyna_hybrid_group", None)
        return [] if group is None else [group]

    def _groups_for_status(self, server: Any) -> list:
        groups = list(server.engine_groups)
        temporary = self._dyna_hybrid_groups()
        if temporary and server is self._get_server("default"):
            groups.extend(temporary)
        return groups

    def _dyna_hybrid_worker_type(self, group: Any) -> str:
        if group is getattr(self, "_dyna_hybrid_group", None):
            return "dyna_hybrid"
        return group.worker_type

    def _dyna_hybrid_engine_status(self, group: Any, engine: Any) -> str:
        if engine is None:
            return "dead"
        if group is getattr(self, "_dyna_hybrid_group", None) and not self._dyna_hybrid_active:
            return "parked"
        return "active"

    def _set_dyna_hybrid_publication_pause(self, is_updating: bool) -> None:
        if getattr(self.args, "dyna_hybrid_rollout", False) and getattr(
            self.args, "dyna_hybrid_pause_dispatch_during_publication", False
        ):
            from relax.engine.rollout.sglang_rollout import set_hybrid_publication_pause
            from relax.utils.async_utils import run

            run(set_hybrid_publication_pause(self.args, is_updating))

    async def dyna_hybrid_prepare_training(self, step: int) -> None:
        started = time.monotonic()
        while await self.dyna_hybrid_needs_rollout(step):
            await asyncio.sleep(0.2)
        logger.info("Dyna Hybrid train_%s data ready after %.2fs", step, time.monotonic() - started)
        await self.dyna_hybrid_park(step, f"train_{step}")

    async def dyna_hybrid_needs_rollout(self, step: int) -> bool:
        return not await self.data_system_client.async_check_production_completed(f"train_{step}")

    async def dyna_hybrid_park(self, step: int, target: str) -> None:
        if not self._dyna_hybrid_active:
            return
        started = time.monotonic()
        logger.info("Hybrid GPU phase step=%s phase=rollout_park", step)
        await self._set_dyna_hybrid_request_capacity(
            self.args.rollout_num_gpus // self.args.rollout_num_gpus_per_engine
        )
        await park_engines(self._dyna_hybrid_group)
        self._dyna_hybrid_active = False
        logger.info("Dyna Hybrid parked before %s in %.2fs", target, time.monotonic() - started)

    async def dyna_hybrid_resume(self, next_step: int) -> bool:
        started = time.monotonic()
        group = self._dyna_hybrid_group
        if self._dyna_hybrid_active:
            return True
        if not await self.dyna_hybrid_needs_rollout(next_step):
            logger.info("Dyna Hybrid stays parked because train_%s is already ready", next_step)
            return False
        version = await self._get_current_weight_version()
        if version is None or version == "default":
            raise RuntimeError("Dyna Hybrid cannot identify the published rollout weights")
        logger.info("Hybrid GPU phase step=%s phase=rollout_resume", next_step)
        sync_weights = self._sync_weights_from_seed_engine
        if getattr(self.args, "dyna_hybrid_parallel_seed_sync", False):
            sync_weights = partial(sync_weights, expected_seed_version=str(version))
        await resume_engines(group, version, sync_weights)
        self._dyna_hybrid_active = True
        permanent_replicas = self.args.rollout_num_gpus // self.args.rollout_num_gpus_per_engine
        await self._set_dyna_hybrid_request_capacity(permanent_replicas + len(group.engines))
        logger.info("Dyna Hybrid admitted version %s in %.2fs", version, time.monotonic() - started)
        logger.info("Hybrid GPU phase step=%s phase=rollout_serving", next_step)
        return True

    async def _set_dyna_hybrid_request_capacity(self, replicas: int) -> None:
        from relax.engine.rollout.sglang_rollout import set_dyna_hybrid_replica_count
        from relax.utils.async_utils import run

        await asyncio.to_thread(run, set_dyna_hybrid_replica_count(self.args, replicas))


def start_dyna_hybrid_group(
    args: Any,
    group_type: Callable,
    engine_offset: int,
    router_ip: str,
    router_port: int,
    started_groups: list,
    init_handles: list,
    port_cursors: dict,
) -> dict:
    temporary_pg = getattr(args, "_dyna_hybrid_pg", None)
    if temporary_pg is not None:
        gpus_per_engine = args.rollout_num_gpus_per_engine
        group = group_type(
            args=args,
            pg=temporary_pg,
            all_engines=[None] * (len(temporary_pg[2]) // gpus_per_engine),
            num_gpus_per_engine=gpus_per_engine,
            num_new_engines=0,
            rank_offset=engine_offset,
            sglang_overrides={"enable_memory_saver": True},
            router_ip=router_ip,
            router_port=router_port,
            skip_dcs_registration=True,
            skip_router_registration=True,
        )
        started_groups.append(group)
        handles, port_cursors = group.start_engines(port_cursors)
        init_handles.extend(handles)
        args._dyna_hybrid_group = group

    return port_cursors


def park_initial_dyna_hybrid_group(args: Any) -> None:
    temporary_pg = getattr(args, "_dyna_hybrid_pg", None)
    if temporary_pg is not None:
        ray.get(args._dyna_hybrid_group.offload())
        logger.info("Dyna Hybrid initialized and offloaded on %s training GPUs", len(temporary_pg[2]))


async def validated_seed_pool(seeds: list, validate: Callable, version: str) -> list:
    validated = await asyncio.gather(*(validate(seed) for seed in seeds))
    return [
        (seed, item[1])
        for seed, item in zip(seeds, validated, strict=True)
        if item is not None and str(item[0]) == version
    ]
