# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Track published policy weights across Rollout service replacements."""

from typing import Any

import ray


class JudgeWeightState:
    """Run-owned publication state.

    Only a completed update can mark it ready.
    """

    def __init__(self) -> None:
        self.epoch = 0
        self.version: str | None = None
        self.ready = False

    def begin_update(self) -> int:
        self.epoch += 1
        self.ready = False
        return self.epoch

    def publish(self, epoch: int, version: str, expected: set[str], recipients: list[str]) -> None:
        if epoch <= 0 or epoch != self.epoch or self.ready or not version:
            raise RuntimeError("Invalid rollout judge weight publication")
        if not expected or not expected.issubset(recipients):
            raise RuntimeError("Rollout Judge weights did not reach every policy engine")
        self.version = version
        self.ready = True

    def snapshot(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "version": self.version, "ready": self.ready}


_STATE_NAMESPACE = "relax-rollout-judge"


def create_judge_weight_state(state_name: str) -> Any:
    return (
        ray.remote(JudgeWeightState)
        .options(name=state_name, namespace=_STATE_NAMESPACE, num_cpus=0, get_if_exists=True)
        .remote()
    )


def get_judge_weight_state(state_name: str) -> Any:
    return ray.get_actor(state_name, namespace=_STATE_NAMESPACE)
