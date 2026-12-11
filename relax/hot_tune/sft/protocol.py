# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared contracts for resident SFT update targets and their executor."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class UpdatePlan:
    level: int
    artifacts: tuple[str, ...]
    reason: str = ""
    preserves_weights: bool = True
    preserves_gradients: bool = True
    preserves_optimizer: bool = True
    supported: bool = True
    requires_trial: bool = False
    artifact_sha256: str | None = None
    rebuilds_training_state: bool = False

    @property
    def preserves_storage(self) -> bool:
        return self.preserves_weights and self.preserves_gradients and self.preserves_optimizer


@dataclass(frozen=True)
class PreparedUpdate:
    identity: str
    commit: Callable[[], None]
    rollback: Callable[[], None]
    witness: Callable[[], dict[str, Any]]
    rollback_on_unverified: bool = False


class Target(Protocol):
    def plan(self, candidate: Any) -> UpdatePlan: ...

    def prepare(self, candidate: Any) -> PreparedUpdate: ...
