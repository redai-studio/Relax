# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-rank measurements for full-group and resident parallel trials."""

import math
from argparse import Namespace
from dataclasses import dataclass


@dataclass
class ParallelTrial:
    timings: dict | None = None
    metrics: dict | None = None
    optimizer_ok: bool = False
    cp_microbatches: int = 0
    cold_grad_sync: bool = False

    @classmethod
    def from_args(cls, args: Namespace) -> "ParallelTrial | None":
        settings = getattr(args, "sft_updates", None) or {}
        if settings.get("parallel_topology"):
            return cls(timings={})
        if settings.get("resident_context_parallel") or settings.get("resident_expert_parallel"):
            return cls()
        return None

    def begin_step(self) -> None:
        self.metrics = None
        self.optimizer_ok = True
        self.cp_microbatches = 0

    def record(self, values: dict) -> None:
        self.metrics = {
            key: value for key, value in values.items() if isinstance(value, (float, int)) and math.isfinite(value)
        }


def init_timings(args: Namespace) -> dict | None:
    trial = getattr(args, "_sft_trial", None)
    return trial.timings if trial else None
