# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path
from typing import Any

from relax.hot_tune.protocol import RECONFIGURE_TARGET
from relax.hot_tune.state import read_json, request_file


TOPOLOGY_TARGET = "megatron.parallel_topology"
GROUP_TARGETS = (TOPOLOGY_TARGET, RECONFIGURE_TARGET)


def prepare_profile_restart(directory: Path, *, plan: bool = False) -> bool:
    """Under the job lock, retire only completed commands before replacing
    workers."""
    profiles = directory / "profiles"
    pending = profiles / "pending.json"
    if profile := read_json(pending):
        receipt = read_json(request_file(profiles, profile["id"], "receipt"))
        if not receipt or receipt["phase"] in ("queued", "running"):
            return False
        if not plan:
            pending.unlink()
    return True


def topology_source(directory: Path, request: dict[str, Any]) -> dict[str, Any] | None:
    """Return the training group plan request associated with a queued operation."""
    action = request["action"]
    if action == "plan":
        source = request
    elif action == "apply":
        source = read_json(request_file(directory, request["plan_id"], "request"))
    elif action == "rollback":
        applied = read_json(request_file(directory, request["update_id"], "request"))
        source = (
            read_json(request_file(directory, applied["plan_id"], "request"))
            if applied and applied["action"] == "apply"
            else None
        )
    else:
        return None
    return source if source and source.get("target") in GROUP_TARGETS else None


def control_directory(config: Any) -> Path | None:
    settings = getattr(config, "sft_updates", None)
    migration = "Register the artifact and apply it through the online SFT update API."
    for key in ("sft_operator_updates", "sft_fixed_artifact"):
        if getattr(config, key, None) is not None:
            raise ValueError(f"{key} is no longer supported. {migration}")
    if settings is None:
        return None
    if "initial_runtime_artifacts" in settings:
        raise ValueError(f"sft_updates.initial_runtime_artifacts is no longer supported. {migration}")
    for key in ("resident_context_parallel", "resident_expert_parallel"):
        if key in settings:
            raise ValueError(f"sft_updates.{key} is no longer supported. Use parallel_topology to restart the group.")
    topology = settings.get("parallel_topology")
    if isinstance(topology, dict):
        for key in (
            "retain_workers",
            "prewarm_layout",
            "release_standby_grad_buffers",
            "shard_cache_root",
            "reshardable_weight_cache",
        ):
            if key in topology:
                raise ValueError(
                    f"sft_updates.parallel_topology.{key} is no longer supported. Restart from HF weights."
                )
    directory = Path(settings["directory"])
    if not directory.is_absolute():
        directory = Path(config.custom_config_path).parent / directory
    return directory.resolve()


def artifact_inbox(config: Any) -> Path | None:
    settings = getattr(config, "sft_updates", None) or {}
    inbox = settings.get("trusted_artifact_inbox")
    if inbox is None:
        return None
    path = Path(inbox)
    if not path.is_absolute():
        path = Path(config.custom_config_path).parent / path
    return path.resolve()
