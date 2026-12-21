# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from relax.hot_tune.trial import SFTTrialRejected
from relax.utils.replay import capture_hooks


if TYPE_CHECKING:
    from .session import SFTUpdateSession


@dataclass
class MeasuredStep:
    elapsed: float | None = None
    optimizer_updated: bool = False
    loss: float | None = None
    grad_norm: float | None = None


class StepObservation:
    """Observe baseline and candidate through the same pre-update optimizer
    hook."""

    def __init__(self, group: dist.ProcessGroup, trial: dict | None):
        self.group = group
        self.trial = trial
        self.result = MeasuredStep()

    def optimizer_step(
        self, optimizer: Any, keys: list[str] | None, values: list[float] | None, *, sample_count: int | None = None
    ) -> tuple:
        from relax.backends.megatron.loss import normalize_reduced_loss_metrics

        # Only the pipeline tail computes reduced loss. Reuse the pre-step
        # vote so every stage makes the same accept/reject decision.
        loss = None
        if values is not None and keys is not None:
            denominator = values[0] if sample_count is None else sample_count
            loss = normalize_reduced_loss_metrics(keys, [denominator, *values[1:]])["loss"]
        original = optimizer.get_grad_norm
        previous = vars(optimizer).get("get_grad_norm")

        def observed_norm():
            norm = original()
            grad = float(norm) if norm is not None else math.nan
            reports = [None] * dist.get_world_size(self.group)
            dist.all_gather_object(
                reports,
                (loss, grad if math.isfinite(grad) else None),
                group=self.group,
            )
            losses = [value for value, _ in reports if value is not None]
            if not losses:
                raise RuntimeError("No pipeline stage reported trial loss")
            reduced = losses[0]
            reports = [(reduced if value is None else value, norm) for value, norm in reports]
            reports = [(value if math.isfinite(value) else None, norm) for value, norm in reports]
            self.result.loss, self.result.grad_norm = reports[self.group.rank()]
            if self.trial is not None:
                loss_low, loss_high = self.trial["policy"]["loss_bounds"]
                grad_low, grad_high = self.trial["policy"]["grad_norm_bounds"]
                if not all(
                    value is not None
                    and loss_low <= value <= loss_high
                    and norm_value is not None
                    and grad_low <= norm_value <= grad_high
                    for value, norm_value in reports
                ):
                    self.trial["rejected_metrics"] = [
                        {"loss": value, "grad_norm": norm_value} for value, norm_value in reports
                    ]
                    raise SFTTrialRejected("Loss or grad norm left the pre-commit trial bounds")
            return norm

        optimizer.get_grad_norm = observed_norm
        try:
            result = optimizer.step()
            self.result.optimizer_updated = bool(result[0])
            return result
        finally:
            if previous is None:
                del optimizer.get_grad_norm
            else:
                optimizer.get_grad_norm = previous


def run_measured_step(
    session: "SFTUpdateSession", optimizer: Any, train: Callable[..., None], *, rewindable: bool
) -> MeasuredStep | None:
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    if not rewindable or type(optimizer) is not ChainedOptimizer:
        if session.trial is not None:
            session.reject_trial("A runtime trial requires a rewindable single update with Megatron ChainedOptimizer")
        train()
        return None

    observation = StepObservation(session.group, session.trial)
    if session.trial is not None:
        tracker = get_cuda_rng_tracker()
        tracked_rng = tracker.get_states()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()

    try:
        torch.cuda.synchronize()
        started = time.monotonic()
        train(observation=observation)
        torch.cuda.synchronize()
        observation.result.elapsed = time.monotonic() - started
        return observation.result
    except SFTTrialRejected as exc:
        if session.trial is None:
            raise
        capture_hooks.end_step_for()
        session.reject_trial(str(exc))
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        tracker.set_states(tracked_rng)
        capture = session.capture
        if capture is not None and capture.request is not None:
            capture.batches.clear()
            capture.error = None
            capture.request["active_revision"] = session.revision
    train()
    return None
