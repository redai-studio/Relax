# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission of training rollout during evaluation of the same policy."""

import asyncio
from contextvars import ContextVar
from typing import Any

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_NATIVE = "relax.engine.rollout.sglang_rollout.generate_rollout"


def eval_rollout_start_ratio(args: Any) -> float:
    """Keep serial evaluation for ordinary RL unless explicitly enabled."""
    ratio = getattr(args, "eval_rollout_start_ratio", None)
    agentic = getattr(args, "use_agentic_rollout", False)
    if ratio is None and not agentic:
        return 1.0
    if ratio is not None and not 0 <= ratio <= 1:
        raise ValueError(f"--eval-rollout-start-ratio must be in [0, 1], got {ratio}")
    # Validate explicit ratios even before an epoch-based run resolves its step count.
    # Only these modes publish through the same-policy evaluation barrier.
    supported = (
        getattr(args, "train_backend", "megatron") == "megatron"
        and (
            getattr(args, "hybrid", False)
            or (getattr(args, "colocate", False) and not getattr(args, "fully_async", False))
        )
        and (
            agentic
            or (
                getattr(args, "rollout_function_path", _NATIVE) == _NATIVE
                and getattr(args, "eval_function_path", _NATIVE) == _NATIVE
            )
        )
    )
    if not supported:
        if ratio is not None:
            raise ValueError(
                f"--eval-rollout-start-ratio={ratio} requires Megatron Colocate or Hybrid "
                "with built-in RL or Agentic rollout"
            )
        return 1.0
    if getattr(args, "eval_interval", None) is None or not getattr(args, "num_rollout", None):
        return 1.0
    return 0.0 if ratio is None else ratio


def overlaps_eval(args: Any) -> bool:
    return eval_rollout_start_ratio(args) < 1


def requires_eval_barrier(args: Any) -> bool:
    """An explicit serial gate also depends on successful Actor publication."""
    return overlaps_eval(args) or (
        getattr(args, "eval_rollout_start_ratio", None) == 1
        and getattr(args, "eval_interval", None) is not None
        and bool(getattr(args, "num_rollout", None))
    )


def wait_for_scheduled_eval(args: Any, rollout_id: int) -> bool:
    """Stop Hybrid prefetch at gated evaluation steps."""
    if not (
        getattr(args, "hybrid", False)
        and getattr(args, "eval_rollout_start_ratio", None)
        and getattr(args, "eval_interval", None)
        and getattr(args, "eval_prompt_data", None) is not None
        and not getattr(args, "debug_rollout_only", False)
        and rollout_id + 1 < args.num_rollout
    ):
        return False
    from relax.utils.misc import should_run_periodic_action

    return should_run_periodic_action(rollout_id, args.eval_interval, getattr(args, "num_rollout_per_epoch", None))


class EvalProgress:
    """Count samples on the generation loop and wake RolloutManager once."""

    def __init__(self, ratio: float, datasets: int) -> None:
        self.ratio = ratio
        self.remaining_datasets = datasets
        self.total = self.completed = 0
        self.loop = asyncio.get_running_loop()
        self.ready = asyncio.Event()
        self.error: BaseException | None = None
        self.released = False

    def register(self, size: int) -> None:
        self.total += size
        self.remaining_datasets -= 1
        self._maybe_release()

    def advance(self, count: int = 1) -> None:
        self.completed += count
        self._maybe_release()

    def _maybe_release(self) -> None:
        if (
            not self.released
            and not self.remaining_datasets
            and self.total
            and self.completed / self.total >= self.ratio
        ):
            self.released = True
            logger.info(
                "Admitting rollout after %d/%d eval samples (ratio=%s)", self.completed, self.total, self.ratio
            )
            self.loop.call_soon_threadsafe(self.ready.set)


# asyncio.to_thread and run_coroutine_threadsafe carry this evaluation's context
# into the generation loop without sharing it with concurrent training calls.
eval_progress: ContextVar[EvalProgress | None] = ContextVar("eval_progress", default=None)
