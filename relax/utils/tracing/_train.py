# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Trace rank-local training requests and their results.

Rank-local stages retain their native timing. Actor results associate fetched
training samples with optimizer update decisions using CPU metadata only.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Iterator, TypeVar, cast

from relax.utils.agentic_obs.writers import best_effort
from relax.utils.logging_utils import get_logger
from relax.utils.tracing._runtime import Stage, enabled, model_name, stages


_F = TypeVar("_F", bound=Callable[..., Any])
logger = get_logger(__name__)


def trace_log_probs(*, prefix_arg: str) -> Callable[[Callable], Callable]:
    def decorate(function: Callable) -> Callable:
        signature = inspect.signature(function)

        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return function(*args, **kwargs)
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            role = {"ref_": "reference", "teacher_": "teacher"}.get(bound.arguments.get(prefix_arg), "actor")
            with stages.log_probs(role) as span, span.as_otel_parent():
                return function(*args, **kwargs)

        return call

    return decorate


_TRAIN_RANK_ACTIVE: ContextVar[bool] = ContextVar("rl_train_rank_active", default=False)


def trace_train_rank(function: Callable) -> Callable:
    @wraps(function)
    def call(owner: Any, rollout_id: int, *args: Any, trace_headers: dict | None = None, **kwargs: Any) -> Any:
        if not trace_headers or not enabled():
            return function(owner, rollout_id, *args, **kwargs)

        with (
            stages.train_rank(
                owner.role,
                step=rollout_id,
                execution_side="training",
                parent_headers=trace_headers,
            ) as rank,
            rank.as_otel_parent(),
        ):
            token = _TRAIN_RANK_ACTIVE.set(True)
            try:
                return function(owner, rollout_id, *args, **kwargs)
            finally:
                rank.freeze_end()
                _TRAIN_RANK_ACTIVE.reset(token)

    return call


_TRAIN_RESULTS: ContextVar[dict[str, Any] | None] = ContextVar("rl_train_results", default=None)


def trace_model_train(*, step_arg: str, model_arg: str, get_args: Callable[[], Any]) -> Callable[[_F], _F]:
    def decorate(function: _F) -> _F:
        signature = inspect.signature(function)
        for name in (step_arg, model_arg):
            parameter = signature.parameters.get(name)
            if parameter is None or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                logger.warning("trace_model_train parameter %r is not a named parameter, skipped", name)
                return function

        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            if not _TRAIN_RANK_ACTIVE.get():
                return function(*args, **kwargs)

            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            step = bound.arguments[step_arg]
            role = getattr(bound.arguments[model_arg][0], "role", "actor")
            train_results = {"updates": [], "uses": {}} if role == "actor" else None
            with (
                stages.train(role, step=step, model_name=model_name(get_args(), role)) as span,
                span.as_otel_parent(),
            ):
                token = _TRAIN_RESULTS.set(train_results)
                try:
                    return function(*args, **kwargs)
                finally:
                    span.freeze_end()
                    _TRAIN_RESULTS.reset(token)
                    if train_results is not None:
                        _record_train_results(span, train_results)

        return cast("_F", call)

    return decorate


_UPDATE: ContextVar[dict[str, Any] | None] = ContextVar("rl_update", default=None)


@contextmanager
def record_update(args: Any, rollout_id: int, step_id: int, role: str) -> Iterator[None]:
    train_results = _TRAIN_RESULTS.get()
    if train_results is None:
        yield
        return
    update_id = f"{getattr(args, 'agentic_obs_train_generation_id', 'generation')}:{role}:{rollout_id}:{step_id}"
    update = {"update_id": update_id}
    window = {"exports": [], "update": update}
    token = _UPDATE.set(window)
    try:
        yield
    except BaseException as error:
        if "status" not in update:
            update.update(status="failed", reason=str(error))
        raise
    finally:
        _UPDATE.reset(token)
        if "status" in update:
            train_results["updates"].append(update)
        for export in window["exports"]:
            ((identity_key, identity),) = export.items()
            train_results["uses"][(identity_key, identity, update_id)] = {
                **export,
                "update_id": update_id,
            }


@best_effort
def record_samples(identities: Iterable[dict[str, str]]) -> None:
    """Consume identities only while collecting samples for an actor update."""
    window = _UPDATE.get()
    if window is None:
        return
    try:
        window["exports"].extend(identities)
    except Exception as error:
        _record_capture_error(str(error))
        logger.warning("RL OTel sample capture failed: %s", error)


@best_effort
def record_optimizer_result(successful: bool, reason: str | None = None) -> None:
    window = _UPDATE.get()
    if window is None:
        return
    update = window["update"]
    update["status"] = "committed" if successful else "skipped"
    update["reason"] = reason


@best_effort
def _record_capture_error(reason: str) -> None:
    current = _TRAIN_RESULTS.get()
    if current is not None:
        current.setdefault("capture_errors", []).append(reason)


@best_effort
def _record_train_results(operation: Stage, train_results: dict) -> None:
    result = {"updates": train_results["updates"], "uses": list(train_results["uses"].values())}
    if result["updates"] or train_results["uses"]:
        operation.data("rl.train.results", result)
    if train_results.get("capture_errors"):
        operation.data("relax.observation.partial", {"errors": train_results["capture_errors"]})
