# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Vendor-independent bounded group execution with cancellation and drain."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
from typing import TYPE_CHECKING, Any

from .contracts import (
    EvaluationContext,
    GroupOutcome,
    GroupRequest,
    JudgeContractError,
    JudgeOutcome,
    JudgeProviderTimeoutError,
    JudgeRequest,
    canonical_json,
)


if TYPE_CHECKING:
    from collections.abc import Coroutine, Mapping

    from .providers import GroupPolicy, JudgeProvider


class _Incomplete(Exception):
    pass


async def _drain(tasks: list[asyncio.Task[Any]]) -> tuple[list[Any], bool]:
    """Repeated caller cancellation must not abandon child cleanup."""
    future = asyncio.gather(*tasks, return_exceptions=True)
    interrupted = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            interrupted = True
    return list(future.result()), interrupted


class BridgeRuntime:
    """No automatic retries or sampling; policy errors and unknown failures
    remain fatal.

    Providers own their subprocess/transport cleanup. Cancellation is complete
    only after every affected provider call has exited, including its finally
    blocks. Optional provider/policy close methods run once when this runtime
    closes. Pending-call admission/backpressure belongs to the integration
    backend; these semaphores limit executing groups/candidates, not queued
    callers. Set provider_timeout_seconds to stop a provider call after a
    finite amount of execution time, excluding time spent waiting for
    admission. The timeout is reported after cooperative cleanup finishes.
    """

    def __init__(
        self,
        providers: Mapping[str, JudgeProvider],
        policy: GroupPolicy,
        candidate_concurrency: int,
        group_concurrency: int = 1,
        *,
        provider_timeout_seconds: float | None = None,
    ) -> None:
        for value in (candidate_concurrency, group_concurrency):
            if type(value) is not int or value < 1:
                raise ValueError("concurrency limits must be positive integers")
        if not providers or any(
            type(key) is not str or not key.strip() or not callable(getattr(value, "evaluate", None))
            for key, value in providers.items()
        ):
            raise ValueError("runtime requires named providers")
        if not callable(getattr(policy, "aggregate", None)):
            raise TypeError("group policy must implement aggregate")
        if provider_timeout_seconds is not None and (
            isinstance(provider_timeout_seconds, bool)
            or not isinstance(provider_timeout_seconds, (int, float))
            or not math.isfinite(provider_timeout_seconds)
            or provider_timeout_seconds <= 0
        ):
            raise ValueError("provider_timeout_seconds must be positive and finite")
        self._provider_timeout_seconds = provider_timeout_seconds
        self._providers = dict(providers)
        self._policy = policy
        self._candidates = asyncio.Semaphore(candidate_concurrency)
        self._groups = asyncio.Semaphore(group_concurrency)
        self._tasks: set[asyncio.Task[GroupOutcome]] = set()
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    async def evaluate(self, group: GroupRequest, context: EvaluationContext | None = None) -> GroupOutcome:
        if self._closed:
            raise RuntimeError("judge runtime is closed")
        if not isinstance(group, GroupRequest):
            raise JudgeContractError("expected GroupRequest")
        if any(request.provider_id not in self._providers for request in group.requests):
            raise JudgeContractError("group requests an unregistered provider")
        if context is not None and not isinstance(context, EvaluationContext):
            raise JudgeContractError("expected EvaluationContext")
        task = asyncio.create_task(self._evaluate(group, context or EvaluationContext()))
        self._tasks.add(task)
        try:
            return await task
        finally:
            self._tasks.discard(task)

    async def _candidate(self, request: JudgeRequest, context: EvaluationContext) -> JudgeOutcome:
        async with self._candidates:
            evaluation = self._providers[request.provider_id].evaluate(request, context)
            if self._provider_timeout_seconds is None:
                value = await evaluation
            else:
                value = await self._with_provider_timeout(evaluation, self._provider_timeout_seconds)
            if not isinstance(value, JudgeOutcome) or value.request_fingerprint != request.fingerprint:
                raise JudgeContractError("judge outcome does not match its request")
            if value.status == "incomplete":
                raise _Incomplete(value.reason)
            return value

    @staticmethod
    async def _with_provider_timeout(evaluation: Coroutine[Any, Any, JudgeOutcome], timeout: float) -> JudgeOutcome:
        task = asyncio.create_task(evaluation)
        owner_error: asyncio.CancelledError | None = None
        try:
            done, _ = await asyncio.wait((task,), timeout=timeout)
        except asyncio.CancelledError as error:
            owner_error = error
        else:
            if done:
                return task.result()

        task.cancel()
        (value,), interrupted = await _drain([task])
        if isinstance(value, BaseException) and not isinstance(value, asyncio.CancelledError):
            raise value
        if owner_error is not None:
            raise owner_error
        if interrupted:
            raise asyncio.CancelledError
        raise JudgeProviderTimeoutError(f"judge provider exceeded its {timeout:g}s execution timeout")

    async def _evaluate(self, group: GroupRequest, context: EvaluationContext) -> GroupOutcome:
        async with self._groups:
            tasks = [asyncio.create_task(self._candidate(request, context)) for request in group.requests]
            owner_error: BaseException | None = None
            first_failure: BaseException | None = None
            try:
                pending = set(tasks)
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    failures = [task.exception() for task in done if not task.cancelled()]
                    if any(error is not None for error in failures) or any(task.cancelled() for task in done):
                        first_failure = next(
                            (error for error in failures if error is not None and not isinstance(error, _Incomplete)),
                            None,
                        )
                        break
            except BaseException as error:
                owner_error = error
            for task in tasks:
                if not task.done():
                    task.cancel()
            values, interrupted = await _drain(tasks)
            # Preserve the failure that started cleanup. A sibling's cleanup error
            # still wins if the group only reported an incomplete judgment.
            if first_failure is not None:
                raise first_failure
            fatal = [
                value
                for value in values
                if isinstance(value, BaseException) and not isinstance(value, (_Incomplete, asyncio.CancelledError))
            ]
            if fatal:
                raise fatal[0]
            if owner_error is not None:
                raise owner_error
            if interrupted:
                raise asyncio.CancelledError
            incomplete = [value for value in values if isinstance(value, _Incomplete)]
            if incomplete:
                return GroupOutcome("rejected", reason=str(incomplete[0]))
            if any(isinstance(value, asyncio.CancelledError) for value in values):
                raise JudgeContractError("provider cancelled without runtime cancellation")
            result = await self._aggregate(group, tuple(values), context)
            if not isinstance(result, GroupOutcome):
                raise JudgeContractError("policy must return GroupOutcome")
            if result.status == "rejected":
                return result
            by_id = {item["candidate_id"]: item for item in result.results}
            expected = [request.candidate_id for request in group.requests]
            if (
                len(result.results) != group.expected_size
                or len(by_id) != group.expected_size
                or set(by_id) != set(expected)
            ):
                raise JudgeContractError("policy results must cover each candidate exactly once")
            # Return detached payloads in request order even when a policy reorders results.
            ordered = tuple(json.loads(canonical_json(by_id[candidate_id])) for candidate_id in expected)
            return GroupOutcome("accepted", ordered)

    async def _aggregate(
        self, group: GroupRequest, outcomes: tuple[JudgeOutcome, ...], context: EvaluationContext
    ) -> GroupOutcome:
        task = asyncio.create_task(self._policy.aggregate(group, outcomes, context))
        owner_error: BaseException | None = None
        try:
            await asyncio.wait([task])
        except BaseException as error:
            owner_error = error
            task.cancel()
        values, interrupted = await _drain([task])
        value = values[0]
        if isinstance(value, BaseException) and not isinstance(value, asyncio.CancelledError):
            raise value
        if owner_error is not None:
            raise owner_error
        if interrupted:
            raise asyncio.CancelledError
        if isinstance(value, asyncio.CancelledError):
            raise JudgeContractError("group policy cancelled without runtime cancellation")
        return value

    async def close(self) -> None:
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._shutdown())
        values, interrupted = await _drain([self._close_task])
        if isinstance(values[0], BaseException):
            raise values[0]
        if interrupted:
            raise asyncio.CancelledError

    async def _shutdown(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        values, _ = await _drain(tasks)
        errors = [
            value
            for value in values
            if isinstance(value, BaseException) and not isinstance(value, asyncio.CancelledError)
        ]
        seen: set[int] = set()
        for component in [*self._providers.values(), self._policy]:
            if id(component) in seen:
                continue
            seen.add(id(component))
            close = getattr(component, "close", None)
            if close is not None:
                try:
                    result = close()
                    if inspect.isawaitable(result):
                        await result
                except BaseException as error:
                    errors.append(error)
        if errors:
            raise errors[0]
