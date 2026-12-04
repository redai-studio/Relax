# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Batch operations and their actual member calls or confirmed results."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable

from relax.utils.agentic_obs.writers import best_effort
from relax.utils.rl_sample_trace import admit_sample
from relax.utils.rl_tracing import (
    current_stage,
    enabled,
    inference_context,
    iteration_context,
    stages,
)


_GENERATION_BATCH: ContextVar[GenerationBatch | None] = ContextVar("rl_generation_batch", default=None)


def trace_iteration(function: Callable) -> Callable:
    signature = inspect.signature(function)

    @wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        iteration = signature.bind_partial(*args, **kwargs).arguments.get("rollout_id")
        with iteration_context(iteration):
            return function(*args, **kwargs)

    @wraps(function)
    async def async_call(*args: Any, **kwargs: Any) -> Any:
        iteration = signature.bind_partial(*args, **kwargs).arguments.get("rollout_id")
        with iteration_context(iteration):
            return await function(*args, **kwargs)

    return async_call if inspect.iscoroutinefunction(function) else call


def export_id(sample: Any) -> str:
    value = getattr(sample, "sample_export_id", -1)
    if value is not None and value >= 0:
        return str(value)
    # Custom generators may export multiple rows with the same sample.index.
    if not isinstance(sample.metadata, dict):
        sample.metadata = {}
    return sample.metadata.setdefault("_rl_export_id", uuid.uuid4().hex)


def _iter_samples(value: Any) -> Iterator[Any]:
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_samples(item)
    else:
        yield value


@best_effort
def _publish_source(samples: list[Any], observation: Any) -> None:
    carrier = observation.context()
    if carrier is not None:
        for sample in samples:
            if not isinstance(sample.metadata, dict):
                sample.metadata = {}
            sample.metadata["_rl_source"] = carrier


class GenerationBatch:
    """Observe admitted tasks without waiting for their reward/transfer
    tails."""

    def __init__(self, args: Any, evaluation: bool) -> None:
        self.args = args
        self.evaluation = evaluation
        self.observation = current_stage()
        self.members: dict[int, Any] = {}
        self.pending: set[int] = set()
        self.owners: dict[int, asyncio.Task] = {}
        self.end_time: int | None = None
        self.sealed = False
        self.sample_observations: dict[int, Any] = {}

    @best_effort
    def track(self, task: asyncio.Task, samples: Any) -> None:
        identities = []
        for sample in _iter_samples(samples):
            # The existing completed-result fast path performs no generation.
            if getattr(getattr(sample, "status", None), "name", None) in ("COMPLETED", "TRUNCATED"):
                continue
            identity = id(sample)
            if identity not in self.members:
                self.members[identity] = sample
                self.pending.add(identity)
            identities.append(identity)
            # A child replaces its group task as owner. A failing gather must
            # not close siblings that are still generating.
            self.owners[identity] = task
        for identity in identities:
            if identity not in self.sample_observations:
                self.sample_observations[identity] = admit_sample(
                    self.args, self.members[identity], self.observation, evaluation=self.evaluation
                )

        @best_effort
        def done(finished: asyncio.Task) -> None:
            remaining = [i for i in identities if i in self.pending and self.owners.get(i) is finished]
            if remaining:
                error = asyncio.CancelledError() if finished.cancelled() else finished.exception()
                for identity in remaining:
                    # Only a pre-dispatch failure/cancellation/abort reaches
                    # this fallback; successful generation finishes below.
                    self.finish(self.members[identity], [], error)

        task.add_done_callback(done)

    @best_effort
    def finish(self, sample: Any, results: list[Any], error: BaseException | None) -> None:
        identity = id(sample)
        if identity not in self.pending:
            return
        self.end_time = time.time_ns()
        self.pending.remove(identity)
        self.owners.pop(identity, None)
        observation = self.sample_observations.pop(identity, None)
        if observation is not None:
            observation.finish(sample, results, error, end_time=self.end_time)
        self.close_if_finished()

    @best_effort
    def close_if_finished(self) -> None:
        if self.sealed and not self.pending:
            self.members.clear()
            self.owners.clear()


@contextmanager
def generation_batch(args: Any, *, evaluation: bool = False) -> Iterator[None]:
    batch = GenerationBatch(args, evaluation) if enabled(args) else None
    token = _GENERATION_BATCH.set(batch)
    try:
        yield
    finally:
        if batch is not None:
            batch.sealed = True
            batch.close_if_finished()
        _GENERATION_BATCH.reset(token)


def track_generation_task(task: asyncio.Task, samples: Any) -> asyncio.Task:
    batch = _GENERATION_BATCH.get()
    if batch is not None:
        batch.track(task, samples)
    return task


def seal_generation_batch() -> None:
    batch = _GENERATION_BATCH.get()
    if batch is not None:
        batch.sealed = True
        batch.close_if_finished()


def trace_generation_window(function: Callable) -> Callable:
    @wraps(function)
    async def call(args: Any, *rest: Any, **kwargs: Any) -> Any:
        with generation_batch(args, evaluation=True):
            return await function(args, *rest, **kwargs)

    return call


def trace_generation(function: Callable) -> Callable:
    @wraps(function)
    async def call(state: Any, args: Any, sample: Any, *rest: Any, **kwargs: Any) -> Any:
        if not enabled(args):
            return await function(state, args, sample, *rest, **kwargs)
        batch = _GENERATION_BATCH.get()
        if batch is not None:
            results = []
            error = None
            try:
                detail = batch.sample_observations.get(id(sample))
                with inference_context(detail.span if detail is not None else None):
                    result = await function(state, args, sample, *rest, **kwargs)
                results = list(_iter_samples(result))
                return result
            except BaseException as exc:
                error = exc
                raise
            finally:
                batch.finish(sample, results, error)
        detail = admit_sample(args, sample, current_stage(), evaluation=kwargs.get("evaluation", False))
        results, error = [], None
        try:
            with inference_context(detail.span if detail is not None else None):
                result = await function(state, args, sample, *rest, **kwargs)
            results = list(_iter_samples(result))
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            if detail is not None:
                detail.finish(sample, results, error, end_time=time.time_ns())

    return call


def callable_name(function: Any) -> str:
    function = getattr(function, "func", function)
    module = getattr(function, "__module__", type(function).__module__)
    name = getattr(function, "__qualname__", type(function).__qualname__)
    return f"{module}.{name}"


def _main_rank() -> bool:
    from relax.backends.megatron.initialize import is_megatron_main_rank

    return is_megatron_main_rank()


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
            from relax.utils.rl_train_trace import _native_parent

            with stages.log_probs(role) as span, _native_parent(span):
                return function(*args, **kwargs)

        return call

    return decorate


def trace_train(function: Callable) -> Callable:
    @wraps(function)
    def call(
        rollout_id: int,
        model: Any,
        optimizer: Any,
        opt_param_scheduler: Any,
        data_iterator: Any,
        num_microbatches: Any,
    ) -> Any:
        from megatron.training import get_args

        from relax.utils.rl_train_trace import window

        args = get_args()
        role = getattr(model[0], "role", "actor")
        with window(args, role, rollout_id, data=getattr(data_iterator[0], "rollout_data", {})):
            return function(rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches)

    return call


def optimizer_result(rollout_id: int, step_id: int, successful: bool, reason: str | None = None) -> None:
    from relax.utils.rl_train_trace import optimizer_result as record

    record(successful, reason)
