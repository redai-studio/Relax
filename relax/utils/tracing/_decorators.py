# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tracing decorators."""

from __future__ import annotations

import inspect
from argparse import Namespace
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

from relax.engine.filters.base_types import DynamicFilterOutput
from relax.utils.agentic_obs.writers import best_effort
from relax.utils.logging_utils import get_logger
from relax.utils.tracing._runtime import Stage, enabled, stages
from relax.utils.tracing._sample_data import _export_id, _iter_samples


if TYPE_CHECKING:
    from relax.utils.types import Sample


_FilterResult = TypeVar("_FilterResult")
_F = TypeVar("_F", bound=Callable[..., Any])
logger = get_logger(__name__)
_REWARD_ACTIVE: ContextVar[bool] = ContextVar("rl_reward_active", default=False)


def trace_reward(*, args_arg: str, sample_arg: str) -> Callable[[_F], _F]:
    """Trace an async scoring call; nested scoring belongs to its outer
    call."""

    def decorate(function: _F) -> _F:
        signature = inspect.signature(function)
        for name in (args_arg, sample_arg):
            parameter = signature.parameters.get(name)
            if parameter is None or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                logger.warning(f"trace_reward parameter {name!r} is not a named parameter, skipped")
                return function

        @wraps(function)
        async def call(*args: Any, **kwargs: Any) -> Any:
            if not enabled() or _REWARD_ACTIVE.get():
                return await function(*args, **kwargs)
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            sample = bound.arguments.get(sample_arg)
            if sample is None or isinstance(sample, (list, tuple)) and not sample:
                return await function(*args, **kwargs)
            config = bound.arguments.get(args_arg)
            reward_key = getattr(config, "reward_key", None)
            if bound.arguments.get("evaluation", kwargs.get("evaluation", False)):
                reward_key = getattr(config, "eval_reward_key", None) or reward_key
            with stages.reward_score() as span:
                token = _REWARD_ACTIVE.set(True)
                result, error = None, None
                try:
                    result = await function(*args, **kwargs)
                    return result
                except BaseException as exc:
                    error = exc
                    raise
                finally:
                    span.freeze_end()
                    _REWARD_ACTIVE.reset(token)
                    _record_reward_results(span, sample, result, reward_key, error)

        return cast(_F, call)

    return decorate


@best_effort
def _record_reward_results(
    span: Stage, samples: Any, rewards: Any, reward_key: str | None, error: BaseException | None
) -> None:
    if not isinstance(samples, (list, tuple)):
        samples, rewards = [samples], [rewards]
    if error is None and not rewards:
        error = RuntimeError("empty reward result")

    rows = []
    for position, item in enumerate(_iter_samples(samples)):
        row = {"export_id": _export_id(item)}
        index = getattr(item, "index", None)
        if index is not None:
            row["sample_index"] = index
        rows.append(row)

        if error is not None:
            row.update(status="error", reason=f"{type(error).__name__}: {error}")
            continue
        if position >= len(rewards) or rewards[position] is None:
            row.update(status="invalid", reason="scorer returned no result for sample")
            continue

        reward = rewards[position]
        row["reward"] = reward
        row["reward_key"] = reward_key
        score = reward
        if reward_key:
            score = reward.get(reward_key) if isinstance(reward, dict) else None
        if score is None:
            row.update(status="invalid", reason=f"no score for reward_key: {reward_key}")
            continue
        row.update(status="valid", score=score)
    if error is None and len(rows) != len(rewards):
        span.set("relax.reward.result_length_conflict", True)
    span.data("rl.reward.results", rows)


def trace_filter_function(function: Callable[..., _FilterResult]) -> Callable[..., _FilterResult]:
    """Trace the ``dynamic_sampling_filter`` reloadable function.

    Listed in ``reload_utils.RELOADABLE_FUNCTIONS`` with config attribute
    ``dynamic_sampling_filter_path``. Apply after loading; spans start on
    invocation and the original result is returned unchanged.
    """

    @wraps(function)
    def call(args: Namespace, samples: list[Sample], *rest: Any, **kwargs: Any) -> _FilterResult:
        if not enabled():
            return function(args, samples, *rest, **kwargs)
        with stages.data_filter(filter_name=args.dynamic_sampling_filter_path) as span:
            result = function(args, samples, *rest, **kwargs)
            span.freeze_end()
            _record_filter_results(span, samples, result)
            return result

    return call


def trace_transfer(*, samples_arg: str, partition_arg: str) -> Callable[[_F], _F]:
    """Trace async transfers with explicit sample and partition bindings."""

    def decorate(function: _F) -> _F:
        signature = inspect.signature(function)
        for name in (samples_arg, partition_arg):
            parameter = signature.parameters.get(name)
            if parameter is None or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                logger.warning(f"trace_transfer parameter {name!r} is not a named parameter, skipped")
                return function

        @wraps(function)
        async def call(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return await function(*args, **kwargs)
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            batch_samples = bound.arguments.get(samples_arg)
            partition = bound.arguments.get(partition_arg)
            if not batch_samples or partition is None:
                return await function(*args, **kwargs)
            data = {"export_ids": [_export_id(sample) for sample in _iter_samples(batch_samples)]}
            with stages.data_transfer(
                target=f"train_{partition}",
                target_step_id=str(partition),
            ) as span:
                try:
                    return await function(*args, **kwargs)
                finally:
                    span.freeze_end()
                    span.data("rl.transfer.data", data)

        return cast(_F, call)

    return decorate


@best_effort
def _record_filter_results(span: Stage, samples: list[Sample], result: Any) -> None:
    keep, reason = (
        (bool(result.keep), result.reason) if isinstance(result, DynamicFilterOutput) else (bool(result), None)
    )
    rows = []
    for sample in _iter_samples(samples):
        row = {"export_id": _export_id(sample), "keep": keep, "reason": reason, "decision": "keep" if keep else "drop"}
        index = getattr(sample, "index", None)
        if index is not None:
            row["sample_index"] = index
        rows.append(row)
    span.data("rl.filter.results", rows)
