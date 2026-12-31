# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-call tracing for ordinary rollout samples."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from relax.utils.agentic_obs.writers import best_effort
from relax.utils.logging_utils import get_logger
from relax.utils.tracing._runtime import enabled, iteration_attributes, model_name, stages
from relax.utils.tracing._sample_data import _export_id, _iter_samples


if TYPE_CHECKING:
    from argparse import Namespace

    from relax.utils.types import Sample


_F = TypeVar("_F", bound=Callable[..., Any])
logger = get_logger(__name__)


def trace_rollout_sample(*, args_arg: str, sample_arg: str) -> Callable[[_F], _F]:
    """Record one generate_and_rm call, including cached and reward-only
    paths."""

    def decorate(function: _F) -> _F:
        signature = inspect.signature(function)
        for name in (args_arg, sample_arg):
            parameter = signature.parameters.get(name)
            if parameter is None or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                logger.warning(f"trace_rollout_sample parameter {name!r} is not a named parameter, skipped")
                return function

        @wraps(function)
        async def call(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return await function(*args, **kwargs)
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            sample = bound.arguments.get(sample_arg)
            if sample is None:
                return await function(*args, **kwargs)
            trace = _start_sample(
                bound.arguments.get(args_arg), sample, evaluation=bound.arguments.get("evaluation", False)
            )
            if trace is None:
                return await function(*args, **kwargs)
            with trace.span:
                token = _CURRENT_SAMPLE.set(trace)
                results, error = [], None
                try:
                    result = await function(*args, **kwargs)
                    results = list(_iter_samples(result))
                    return result
                except BaseException as exc:
                    error = exc
                    raise
                finally:
                    trace.span.freeze_end()
                    _CURRENT_SAMPLE.reset(token)
                    trace.finish(results, error)

        return cast("_F", call)

    return decorate


@best_effort
def record_sample_mode(mode: Literal["generate", "resume_generate", "resume_reward", "reuse"]) -> None:
    """Record the processing mode selected by generate_and_rm."""
    trace = _CURRENT_SAMPLE.get()
    if trace is not None:
        trace.record_mode(mode)


class _SampleTrace:
    def __init__(self, args: Namespace, sample: Sample, *, evaluation: bool) -> None:
        if not isinstance(sample.metadata, dict):
            sample.metadata = {}
        self.sample = sample
        self.reward_key = getattr(args, "reward_key", None)
        if evaluation:
            self.reward_key = getattr(args, "eval_reward_key", None) or self.reward_key
        group = sample.group_index
        index = sample.index
        self.span = stages.rollout_sample(
            sample_index=index,
            group_index=group,
            type="sglang",
            model_name=model_name(args),
            purpose="evaluation" if evaluation else "training",
            inherit_step=True,
            attributes={"rl.model.version": None},
        )
        if sample.prompt is not None:
            self.span.data("rl.sample.input", sample.prompt)

    def record_mode(self, mode: str) -> None:
        if mode == "generate":
            step = iteration_attributes().get("rl.step.id")
            if step is not None:
                self.sample.metadata.setdefault("_rl_generation_start_step", step)
        self.span.set("rl.sample.generation.mode", mode)

    @best_effort
    def finish(self, results: list[Sample], error: BaseException | None) -> None:
        start_step = self.sample.metadata.get("_rl_generation_start_step")
        self.span.set("rl.sample.generation.start_step", start_step)
        samples = results or [self.sample]
        responses = []
        for result in samples:
            if result.response is None:
                continue
            response = {
                "export_id": _export_id(result),
                "messages": [{"role": "assistant", "content": result.response}],
                "status": result.status.value,
            }
            if result.reward is not None:
                response["reward"] = result.reward
                response["reward_key"] = self.reward_key
            responses.append(response)
        if responses:
            self.span.data("rl.sample.response", responses)
        statuses = {result.status.value for result in samples}
        if error is not None:
            status = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
        elif "aborted" in statuses:
            status = "aborted"
        elif len(statuses) == 1:
            status = next(iter(statuses))
        else:
            status = "mixed" if statuses else "unknown"
        self.span.set("rl.sample.status", status)
        versions = list(
            dict.fromkeys(str(v) for result in samples for v in result.weight_versions if v not in (None, ""))
        )
        if versions:
            self.span.set("rl.model.versions", versions)


_CURRENT_SAMPLE: ContextVar[_SampleTrace | None] = ContextVar("rl_rollout_sample", default=None)


@best_effort
def _start_sample(args: Namespace, sample: Sample, *, evaluation: bool) -> _SampleTrace | None:
    return _SampleTrace(args, sample, evaluation=evaluation)
