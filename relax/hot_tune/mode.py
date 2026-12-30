# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Job-scoped admission for online training updates."""

from argparse import Namespace
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory

from relax.utils.logging_utils import get_logger

from .megatron.state import artifact_inbox, control_directory
from .rollout import uses_weight_sync
from .rollout.targets import GDN_TARGET


logger = get_logger(__name__)
RUNTIME_REFUSAL = "RUNTIME_GUARANTEE_UNAVAILABLE"


class HotTuneMode(str, Enum):
    RUNTIME = "runtime"
    BENCHMARK = "benchmark"


@dataclass(frozen=True)
class HotTuneConfig:
    mode: HotTuneMode
    directory: Path
    rollout: Path | None = None
    operator_roles: tuple[str, ...] = ()
    diagnostics: bool = False
    nsys_ranks: tuple[int, ...] = ()
    rollout_target: str | None = None
    running_capacity: int = 0
    scheduler_overrides: tuple[tuple[str, int | str], ...] = ()
    concurrency_limit: int | None = None
    refill_minimum: int | None = None
    sync_limit: int | None = None
    maintenance_id: str | None = None
    actor_replay: bool = False
    sft_directory: Path | None = None
    sft_inbox: Path | None = None
    sft_topology: bool = False

    @property
    def scheduler_updates(self) -> bool:
        return self.rollout_target == GDN_TARGET or "rollout" in self.operator_roles or bool(self.running_capacity)

    @property
    def actor_directory(self) -> Path | None:
        return self.directory / "operators" / "actor" if "actor" in self.operator_roles else None


def maintenance_id(config: Namespace) -> str | None:
    settings = getattr(config, "_hot_tune", None)
    return settings.maintenance_id if settings else None


def actor_replay(config: Namespace) -> bool:
    return getattr(getattr(config, "_hot_tune", None), "actor_replay", False)


def resolve_mode(config: Namespace) -> HotTuneMode | None:
    settings = getattr(config, "hot_tune", None)
    if settings is None and getattr(config, "sft_updates", None) is None:
        return None
    if not isinstance(settings, dict) or settings.get("mode") not in ("runtime", "benchmark"):
        raise ValueError("Set hot_tune.mode explicitly to runtime or benchmark in --custom-config-path")
    if getattr(config, "use_fault_tolerance", False) or getattr(config, "use_health_check", False):
        raise ValueError("Hot-Tuning is incompatible with --use-fault-tolerance and --use-health-check")
    return HotTuneMode(settings["mode"])


def configure_hot_tune(config: Namespace) -> TemporaryDirectory | None:
    """Configure the job and return any snapshot directory owned by the controller."""
    mode = resolve_mode(config)
    config._hot_tune = None
    if mode is None:
        return None
    options = config.hot_tune
    unknown = options.keys() - {
        "mode",
        "directory",
        "operator_roles",
        "diagnostics",
        "nsys_ranks",
        "rollout",
        "maintenance_id",
        "actor_replay",
    }
    if unknown:
        raise ValueError(f"Unknown hot_tune options: {sorted(unknown)}")
    roles = options.get("operator_roles", [])
    if not isinstance(roles, list) or any(role not in ("actor", "actor_fwd", "rollout") for role in roles):
        raise ValueError("hot_tune.operator_roles must list actor, actor_fwd or rollout")
    roles = tuple("actor" if role == "actor_fwd" else role for role in roles)
    diagnostics = options.get("diagnostics", False)
    if type(diagnostics) is not bool or (diagnostics and "actor" not in roles):
        raise ValueError("hot_tune.diagnostics requires the actor operator role")
    maintenance = options.get("maintenance_id")
    replay = options.get("actor_replay", False)
    if type(replay) is not bool or (replay and (mode != HotTuneMode.BENCHMARK or not maintenance)):
        raise ValueError("hot_tune.actor_replay requires benchmark mode and maintenance_id")
    if replay:
        if not (config.hybrid or config.colocate) or config.train_backend != "megatron":
            raise ValueError("Actor replay requires Megatron hybrid or colocated training")
        if not config.hf_checkpoint or config.load not in (None, config.hf_checkpoint) or config.start_rollout_id:
            raise ValueError("Actor replay requires a fresh HF start at step zero")
        if not config.bf16 or config.fp8_param_gather or getattr(config, "use_megatron_fsdp", False):
            raise ValueError("Actor replay needs BF16 DDP without FP8 parameter storage")
    if maintenance is not None and (not isinstance(maintenance, str) or not maintenance.strip()):
        raise ValueError("hot_tune.maintenance_id must be a nonempty job name")
    rollout = options.get("rollout", {})
    if not isinstance(rollout, dict) or rollout.keys() - {"target", "running_capacity"}:
        raise ValueError("hot_tune.rollout accepts target or running_capacity")
    target = rollout.get("target")
    capacity = rollout.get("running_capacity", 0)
    if target not in (None, GDN_TARGET) or type(capacity) is not int or capacity < 0:
        raise ValueError("Invalid hot_tune.rollout target or running_capacity")
    if sum((bool(target), bool(capacity), "rollout" in roles)) > 1:
        raise ValueError("Choose one rollout operator, router policy or preallocated request pool")
    if mode == HotTuneMode.RUNTIME and ("rollout" in roles or maintenance or target or diagnostics):
        raise ValueError(f"{RUNTIME_REFUSAL}: operator updates, diagnostics and maintenance require benchmark")

    updates = getattr(config, "sft_updates", None) or {}
    if "resident_reset" in updates:
        reset = updates["resident_reset"]
        if mode != HotTuneMode.BENCHMARK or getattr(config, "loss_type", None) != "sft":
            raise ValueError("sft_updates.resident_reset requires benchmark SFT")
        if (
            not isinstance(reset, dict)
            or reset.keys() - {"steps", "target"}
            or type(reset.get("steps")) is not int
            or reset["steps"] < 1
            or (
                "target" in reset
                and (
                    not isinstance(reset["target"], str)
                    or not reset["target"]
                    or reset["target"] == "sft.resident_reset"
                )
            )
        ):
            raise ValueError("resident_reset requires positive steps and an optional candidate target")
    sft = control_directory(config)
    if mode == HotTuneMode.RUNTIME and sft:
        unsupported = updates.keys() - {"directory", "poll_every", "rollback_depth", "initial_packing"}
        if unsupported:
            raise ValueError(f"{RUNTIME_REFUSAL}: SFT options require benchmark: {sorted(unsupported)}")
    nsys_ranks = ()
    if "nsys_ranks" in options:
        from .megatron.nsys import validate_ranks

        if sft or not diagnostics or getattr(config, "advantage_estimator", None) != "grpo":
            raise ValueError("hot_tune.nsys_ranks requires GRPO Actor diagnostics. Use sft_updates.nsys_ranks for SFT")
        nsys_ranks = validate_ranks(options["nsys_ranks"])
    use_rollout = "rollout" in options or "rollout" in roles
    if sft and (use_rollout or maintenance):
        raise ValueError("SFT cannot enable GRPO rollout updates or role maintenance")
    root = options.get("directory")
    if root is not None:
        if not isinstance(root, str) or not root.strip():
            raise ValueError("hot_tune.directory must be a nonempty path")
        directory = Path(root)
        if not directory.is_absolute():
            directory = Path(config.custom_config_path).parent / directory
        directory = directory.resolve()
    elif sft:
        directory = sft
    else:
        raise ValueError("GRPO Hot-Tuning requires hot_tune.directory")
    if not (sft or use_rollout or roles or maintenance):
        raise ValueError("Select rollout, operator_roles or maintenance_id in hot_tune")
    hybrid_sync = (
        mode == HotTuneMode.RUNTIME and use_rollout and getattr(config, "hybrid", False) and uses_weight_sync(config)
    )
    config._hot_tune = HotTuneConfig(
        mode=mode,
        directory=directory,
        rollout=directory / "rollout" if use_rollout else None,
        operator_roles=roles,
        diagnostics=diagnostics,
        nsys_ranks=nsys_ranks,
        rollout_target=target,
        running_capacity=capacity,
        concurrency_limit=getattr(config, "sglang_server_concurrency", None),
        refill_minimum=config.rollout_batch_size if hybrid_sync else None,
        sync_limit=max(1, config.max_staleness)
        if hybrid_sync and not getattr(config, "offload_rollout", False)
        else None,
        maintenance_id=maintenance,
        actor_replay=replay,
        sft_directory=sft,
        sft_inbox=artifact_inbox(config),
        sft_topology=bool(updates.get("parallel_topology")),
    )
    if mode == HotTuneMode.BENCHMARK:
        logger.warning("Hot-Tuning benchmark mode: results may be incorrect. Restart training from scratch.")
    if replay:
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = TemporaryDirectory(prefix="actor-init-", dir=directory)
        config._replay_root = snapshot.name
        return snapshot
    return None
