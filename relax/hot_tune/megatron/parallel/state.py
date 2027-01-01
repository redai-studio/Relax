# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-rank measurements for full-group Actor trials."""

import math
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


def replay_steps(args: Namespace) -> int:
    updates = getattr(args, "sft_updates", None) or {}
    topology = updates.get("parallel_topology") or {}
    return topology.get("replay_steps", 0)


def configure_snapshot(args: Namespace) -> None:
    """Choose one job ID before dispatch, including on workers with separate mounts."""
    topology = args.sft_updates["parallel_topology"]
    root = topology.get("snapshot_directory", None if topology.get("prestart_workers") else "/dev/shm")
    args._sft_snapshot_directory = None
    if not replay_steps(args) or root is None:
        return
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("snapshot_directory must be an absolute path or null to reload HF weights")
    args._sft_snapshot_directory = str(Path(root) / f"sft-init-{uuid4().hex}")


def snapshot_directory(args: Namespace) -> str | None:
    return getattr(args, "_actor_replay_directory", None) or getattr(args, "_sft_snapshot_directory", None)


def remove_snapshot(directory: str) -> None:
    """Several nodes may be cleaning the same shared directory."""
    path = Path(directory)
    for name in ("weights", "index.json", "owner"):
        (path / name).unlink(missing_ok=True)
    try:
        path.rmdir()
    except FileNotFoundError:
        pass


@dataclass
class ParallelTrial:
    timings: dict | None = None
    metrics: dict | None = None
    optimizer_ok: bool | None = None

    @classmethod
    def from_args(cls, args: Namespace) -> "ParallelTrial | None":
        settings = getattr(args, "sft_updates", None) or {}
        if settings.get("parallel_topology") or getattr(args, "_actor_replay_directory", None):
            return cls(timings={})
        return None

    def begin_step(self) -> None:
        self.metrics = None
        self.optimizer_ok = None

    def record_update(self, successful: bool) -> None:
        self.optimizer_ok = successful and self.optimizer_ok is not False

    def record(self, values: dict) -> None:
        self.metrics = {
            key: value for key, value in values.items() if isinstance(value, (float, int)) and math.isfinite(value)
        }
