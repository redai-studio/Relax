# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace
from pathlib import Path

from relax.hot_tune import operators


def shares_rollout_gpus(args: Namespace) -> bool:
    # Hybrid sets colocate for the training roles only. Rollout has separate GPUs.
    return (
        getattr(args, "colocate", False)
        and not getattr(args, "hybrid", False)
        and not getattr(args, "fully_async", False)
    )


def uses_colocate_pool(args: Namespace) -> bool:
    # The GenRM handoff owns TP8 slots. Fixed engine method updates keep the original placement.
    return shares_rollout_gpus(args) and not operators.enabled(args, "rollout")


def update_directory(args: Namespace) -> Path | None:
    settings = getattr(args, "_hot_tune", None)
    return settings.rollout if settings else None


def replay_settings(directory: Path) -> dict:
    """Reconstruct the active chain only.

    Rolled-back and failed candidates are not on it.
    """
    from relax.hot_tune.state import JobUpdateState, read_json, request_file

    from .targets import (
        CONCURRENCY_TARGET,
        ENGINE_TARGET,
        GDN_TARGET,
        REFILL_TARGET,
        ROUTER_TARGET,
        SYNC_TARGET,
        TP_TARGET,
    )

    state = JobUpdateState(directory).read()
    if not state or state.get("closed") or state.get("switching"):
        raise RuntimeError("Cannot restore a closed or switching Rollout session")
    identifier = state["active_update"]
    settings = {}
    while identifier:
        receipt = read_json(request_file(directory, identifier, "receipt"))
        target, candidate = receipt["target"], receipt["candidate"]
        if target == TP_TARGET:
            settings.setdefault("rollout_num_gpus_per_engine", candidate["tp"])
        elif target == ENGINE_TARGET:
            for key, value in candidate.items():
                settings.setdefault(f"sglang_{key}", value)
        elif target == CONCURRENCY_TARGET:
            settings.setdefault("sglang_server_concurrency", candidate["request_concurrency"])
        elif target == REFILL_TARGET:
            settings.setdefault("over_sampling_batch_size", candidate["over_sampling_batch_size"])
        elif target == SYNC_TARGET:
            settings.setdefault("_restart_sync_interval", candidate["update_weights_interval"])
        elif target == ROUTER_TARGET:
            settings.setdefault("_restart_router_percent", candidate["percent"])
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
