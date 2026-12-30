# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-rank measurements for full-group Actor trials."""

import math
from argparse import Namespace
from dataclasses import dataclass


def replay_steps(args: Namespace) -> int:
    updates = getattr(args, "sft_updates", None) or {}
    topology = updates.get("parallel_topology") or {}
    return topology.get("replay_steps", 0)


def snapshot_directory(args: Namespace) -> str | None:
    if directory := getattr(args, "_actor_replay_directory", None):
        return directory
    if replay_steps(args):
        return args.sft_updates["parallel_topology"].get("snapshot_directory")
    return None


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
