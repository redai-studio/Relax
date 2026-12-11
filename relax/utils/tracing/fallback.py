# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""No-op Relax adapters for installations without RL Lens."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, TypeVar


_T = TypeVar("_T")


def _noop(*args: Any, **kwargs: Any) -> None:
    pass


def _identity(function: _T) -> _T:
    return function


def _decorator(*args: Any, **kwargs: Any) -> Callable[[_T], _T]:
    return _identity


def _context(*args: Any, **kwargs: Any) -> AbstractContextManager[None]:
    return nullcontext()


def _attributes(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {}


class _Span:
    """Keep inline span calls usable without retaining tracing state."""

    span = None
    start_time = 0

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._end_time: int | None = None

    def __enter__(self) -> _Span:
        return self

    def __exit__(self, exc_type: Any, error: Any, traceback: Any) -> None:
        pass

    def freeze_end(self, end_time: int | None = None) -> int:
        if self._end_time is None:
            self._end_time = self.start_time if end_time is None else end_time
        return self._end_time

    set = data = add_link = mark_error = end = _noop
    headers = child_attributes = _attributes
    context = _noop


def _span(*args: Any, **kwargs: Any) -> _Span:
    return _Span()


class _Stages:
    """Only the stage factories used by Relax are needed on this path."""

    rollout_step = rollout_generate = rollout_sample = agent_run = staticmethod(_span)
    reward_score = data_filter = data_transfer = staticmethod(_span)
    log_probs = advantage_compute = staticmethod(_span)
    actor_step = train_step = train_rank = train = staticmethod(_span)
    weight_sync = actor_publish_weights = staticmethod(_span)


stages = _Stages()


def enabled() -> bool:
    return False


def run_id() -> str:
    return ""


def get_runtime_envs() -> dict[str, str]:
    # Native engine telemetry still uses standard OTel configuration without RL Lens.
    return {name: value for name, value in os.environ.items() if name.startswith(("OTEL_", "NEMO_LENS_"))}


def stage(name: str, **options: Any) -> _Span:
    return _Span(name)


def inject_context(
    headers: dict[str, str] | None = None, *, parent: Any = None, provided: dict[str, str] | None = None
) -> dict[str, str]:
    return headers if headers is not None else {}


def process_role() -> str:
    return "framework"


initialize_run = record_job_setup = flush = _noop
set_process_role = set_process_attribute = process_group = _noop
current_headers = _attributes
process_attributes = _attributes
iteration_context = _context
trace_iteration = _identity
traced = _decorator


class SessionTrace:
    """Keep Session lifecycle calls inert, including failure recording."""

    sample_span = agent_span = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @property
    def failure(self) -> None:
        return None

    start = record_config = record_step = record_execution_end = _noop
    record_failure = record_states = record_exports = finish = _noop

    def inject_context(
        self, headers: dict[str, str] | None = None, provided: dict[str, str] | None = None
    ) -> dict[str, str]:
        return headers if headers is not None else {}
