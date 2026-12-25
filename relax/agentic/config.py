# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Agentic settings from the agentic section of --custom-config-path."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgenticConfig:
    task_cpu_budget: int = 0
    task_cpu_pools: dict[str, int] | None = None

    @classmethod
    def from_args(cls, args: Any) -> "AgenticConfig":
        config = getattr(args, "agentic", {})
        if not isinstance(config, dict):
            raise ValueError("agentic must be a YAML mapping")
        return cls(**config)
