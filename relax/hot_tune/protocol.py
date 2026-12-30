# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared contracts for resident Megatron update targets and their executor."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


RECONFIGURE_TARGET = "role.reconfigure"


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
    verify_rollback: Callable[[], bool] | None = None

    def rollback_checked(self) -> None:
        self.rollback()
        if self.verify_rollback is not None and self.verify_rollback() is not True:
            raise RuntimeError("Update did not restore the previous implementation")

    def execution_witness(self) -> dict[str, Any]:
        value = self.witness()
        if not isinstance(value, dict):
            raise TypeError("Expected an execution witness dictionary")
        return dict(value, executed=value.get("executed") is True, identity=self.identity, pid=os.getpid())


class Target(Protocol):
    def plan(self, candidate: Any) -> UpdatePlan: ...

    def prepare(self, candidate: Any) -> PreparedUpdate: ...
