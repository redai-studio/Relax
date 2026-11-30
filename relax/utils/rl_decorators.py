# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tracing decorators."""

from __future__ import annotations

import inspect
from argparse import Namespace
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, TypeVar, cast

from relax.engine.filters.base_types import DynamicFilterOutput
from relax.utils.agentic_obs.writers import best_effort
from relax.utils.logging_utils import get_logger
from relax.utils.rl_trace_hooks import _iter_samples, export_id
from relax.utils.rl_tracing import Stage, enabled, stages


if TYPE_CHECKING:
    from relax.utils.types import Sample


_FilterResult = TypeVar("_FilterResult")
_F = TypeVar("_F", bound=Callable[..., Any])
logger = get_logger(__name__)


def trace_filter_function(function: Callable[..., _FilterResult]) -> Callable[..., _FilterResult]:
    """Trace the ``dynamic_sampling_filter`` reloadable function.

    Listed in ``reload_utils.RELOADABLE_FUNCTIONS`` with config attribute
    ``dynamic_sampling_filter_path``. Apply after loading; spans start on
    invocation and the original result is returned unchanged.
    """

    @wraps(function)
    def call(args: Namespace, samples: list[Sample], *rest: Any, **kwargs: Any) -> _FilterResult:
        if not enabled(args):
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
            data = {"export_ids": [export_id(sample) for sample in _iter_samples(batch_samples)]}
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
        row = {"export_id": export_id(sample), "keep": keep, "reason": reason, "decision": "keep" if keep else "drop"}
        index = getattr(sample, "index", None)
        if index is not None:
            row["sample_index"] = index
        rows.append(row)
    span.data("rl.filter.results", rows)
