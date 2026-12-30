# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from relax.hot_tune import operators


if TYPE_CHECKING:
    from relax.hot_tune.mode import HotTuneConfig


def shares_rollout_gpus(args: Namespace) -> bool:
    # Hybrid sets colocate for the training roles only. Rollout has separate GPUs.
    return (
        getattr(args, "colocate", False)
        and not getattr(args, "hybrid", False)
        and not getattr(args, "fully_async", False)
    )


def uses_weight_sync(args: Namespace) -> bool:
    """Only the separated Megatron path calls sync_rollout_update."""
    return (
        not getattr(args, "debug_rollout_only", False)
        and not shares_rollout_gpus(args)
        and args.train_backend == "megatron"
        and (args.hybrid or args.fully_async)
    )


def requires_weight_publication(args: Namespace) -> bool:
    """Hybrid admission depends on Actor publication, even when the engines stay resident."""
    return getattr(args, "hybrid", False) and update_directory(args) is not None and uses_weight_sync(args)


def requires_weight_reload(args: Namespace) -> bool:
    return getattr(args, "offload_rollout", False) and requires_weight_publication(args)


def uses_colocate_pool(args: Namespace) -> bool:
    return (
        shares_rollout_gpus(args)
        and bool(getattr(args, "_genrm_instances_resolved", None))
        and not operators.enabled(args, "rollout")
        and args._hot_tune.mode == "benchmark"
    )


def update_directory(args: Namespace) -> Path | None:
    settings = getattr(args, "_hot_tune", None)
    return settings.rollout if settings else None


def replay_settings(directory: Path) -> dict:
    """Reconstruct the active chain only.

    Rolled-back and failed candidates are not on it.
    """
    from relax.hot_tune.state import JobUpdateState

    state = JobUpdateState(directory).read()
    if not state or state.get("closed") or state.get("switching"):
        raise RuntimeError("Cannot restore a closed or switching Rollout session")
    return replay_chain(directory, state["active_update"])


def replay_chain(directory: Path, identifier: str | None) -> dict:
    from relax.hot_tune.state import read_json, request_file

    from .targets import (
        CONCURRENCY_TARGET,
        ENGINE_TARGET,
        GDN_TARGET,
        REFILL_TARGET,
        SYNC_TARGET,
        TP_TARGET,
    )

    settings = {}
    while identifier:
        receipt = read_json(request_file(directory, identifier, "receipt"))
        if receipt.get("dp_ranks"):
            raise RuntimeError("Promote or roll back the active DP canary before stopping Rollout")
        target, candidate = receipt["target"], receipt["candidate"]
        if target == TP_TARGET:
            settings.setdefault("rollout_num_gpus_per_engine", candidate["tp"])
        elif target == ENGINE_TARGET:
            for key, value in candidate.items():
                # Walk newest first. A rebuild supersedes older scheduler values, but a
                # newer scheduler value still needs the underlying launch capacity.
                if key in settings.get("_rollout_engine_overrides", {}):
                    continue
                scheduler = receipt.get("scheduler_update") and key != "max_running_requests"
                name = "_rollout_scheduler_overrides" if scheduler else "_rollout_engine_overrides"
                settings.setdefault(name, {}).setdefault(key, value)
        elif target == CONCURRENCY_TARGET:
            settings.setdefault("sglang_server_concurrency", candidate["request_concurrency"])
        elif target == REFILL_TARGET:
            settings.setdefault("over_sampling_batch_size", candidate["over_sampling_batch_size"])
        elif target == SYNC_TARGET:
            settings.setdefault("_restart_sync_interval", candidate["update_weights_interval"])
        elif target == GDN_TARGET:
            raise RuntimeError("Roll back the active GDN operator before stopping Rollout")
        elif target.startswith(("method.", "kernel.")):
            raise RuntimeError("Roll back the active method before stopping Rollout")
        else:
            raise RuntimeError(f"Cannot restore Rollout target {target}")
        identifier = receipt.get("previous_update")
    return settings


def read_update_token(directory: Path) -> str:
    from relax.hot_tune.state import read_json

    if directory is None:
        raise RuntimeError("Scheduler updates require a rollout update directory")
    credentials = read_json(directory / "http-token.json")
    if credentials is None:
        raise RuntimeError("The rollout update token was not initialized")
    return credentials["token"]


def prepare_rollout_updates(args: Namespace, pg: tuple) -> Path | None:
    directory = update_directory(args)
    if directory is not None:
        from relax.hot_tune.rollout.parallelism import validate_parallelism

        if uses_colocate_pool(args):
            from relax.hot_tune.rollout.colocate import validate_pool

            validate_pool(args, pg)
            # Size the HTTP transport for the whole pool. Dispatch limits each batch to its live replicas.
            args._rollout_http_num_gpus = len(pg[2])
        else:
            args._rollout_engine_blocker = validate_parallelism(args, pg)
            args._rollout_update_pool = True
            settings = args._hot_tune
            if args._rollout_engine_blocker:
                args._rollout_tp_widths = ()
            elif not settings.scheduler_updates:
                from .parallelism import placement_widths

                args._rollout_tp_widths = placement_widths(pg, args.rollout_num_gpus, args.num_gpus_per_node)
        if args._hot_tune.scheduler_updates:
            from relax.hot_tune.control import load_or_create_token

            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            load_or_create_token(directory, args._hot_tune.mode)
    return directory


def engine_group_size(args: Namespace, width: int) -> int:
    """Keep independent spans for rolling TP changes when placement allows
    it."""
    total = args.rollout_num_gpus
    candidates = getattr(args, "_rollout_tp_widths", ())
    return max((size for size in candidates if size < total and size % width == 0), default=total)


def scheduler_options(args: Namespace, server_args: dict) -> dict:
    """Reserve the configured pool before SGLang sizes its buffers."""
    settings = args._hot_tune if getattr(args, "_rollout_update_pool", False) else None
    running_limit = None
    if settings and settings.running_capacity:
        if overrides := getattr(args, "_rollout_scheduler_overrides", None):
            settings = replace(settings, scheduler_overrides=tuple(overrides.items()))
        running_limit = server_args["max_running_requests"]
        server_args["max_running_requests"] = max(running_limit, settings.running_capacity)
    return {"hot_tune": settings, "running_limit": running_limit} if settings and settings.scheduler_updates else {}


def tuning_scheduler(hot_tune: "HotTuneConfig", running_limit: int | None, entrypoint: Callable | None) -> Callable:
    if running_limit is not None:
        from relax.hot_tune.rollout.sglang_limits import run_scheduler_with_running_limit

        return partial(
            run_scheduler_with_running_limit,
            initial=running_limit,
            benchmark=hot_tune.mode == "benchmark",
            overrides=hot_tune.scheduler_overrides,
            directory=hot_tune.rollout,
            scheduler_entrypoint=entrypoint,
        )
    from relax.hot_tune.rollout.sglang_gdn import run_scheduler_with_operator_update

    return partial(
        run_scheduler_with_operator_update,
        directory=hot_tune.rollout,
        methods="rollout" in hot_tune.operator_roles,
        scheduler_entrypoint=entrypoint,
    )
