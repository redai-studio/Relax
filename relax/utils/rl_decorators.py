# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tracing decorators for configured reloadable functions."""

from __future__ import annotations

from argparse import Namespace
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, TypeVar

from relax.engine.filters.base_types import DynamicFilterOutput
from relax.utils.agentic_obs.writers import best_effort
from relax.utils.rl_trace_hooks import export_id
from relax.utils.rl_tracing import Stage, enabled, stages


if TYPE_CHECKING:
    from relax.utils.types import Sample


_FilterResult = TypeVar("_FilterResult")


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
        values = list(samples)
        with stages.data_filter(filter_name=args.dynamic_sampling_filter_path) as span:
            result = function(args, samples, *rest, **kwargs)
            span.freeze_end()
            _record_filter_results(span, values, result)
            return result

    return call


@best_effort
def _record_filter_results(span: Stage, samples: list[Sample], result: Any) -> None:
    keep, reason = (
        (bool(result.keep), result.reason) if isinstance(result, DynamicFilterOutput) else (bool(result), None)
    )
    rows = []
    for sample in samples:
        row = {"export_id": export_id(sample), "keep": keep, "reason": reason, "decision": "keep" if keep else "drop"}
        index = getattr(sample, "index", None)
        if index is not None:
            row["sample_index"] = index
        rows.append(row)
    span.data("rl.filter.results", rows)
