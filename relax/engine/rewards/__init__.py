# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import inspect
import random
import threading
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import aiohttp
import ray

from relax.core.node_group_affinity import with_control_plane_affinity
from relax.engine.judges import GroupOutcome, JudgeContractError
from relax.utils.async_utils import finish_before_cancellation
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.tracing.decorators import trace_reward
from relax.utils.types import Sample

from .async_eval import (
    collect_eval_rewards,
    defer_eval_reward,
    eval_judge_errors,
    eval_reward_deferral_enabled,
    raw_score_errors,
)
from .dapo_genrm import async_compute_score_genrm
from .math_utils import extract_answer as extract_boxed_answer
from .registry import get_reward_spec, list_reward_types, register_reward, resolve_rm_type


logger = get_logger(__name__)
_shared_session: aiohttp.ClientSession | None = None
_MAX_CONTEXT_VALUE_LENGTH = 64
_MAX_GROUP_CONTEXT_SAMPLES = 4
_MAX_GROUP_CONTEXT_LENGTH = 2048


class RewardExecutionError(RuntimeError):
    """Error raised when a custom reward fails for a sample or batch."""

    def __init__(self, *, custom_rm_path: str, sample_context: str, cause: Exception) -> None:
        self.custom_rm_path = custom_rm_path
        self.sample_context = sample_context
        self.cause = cause
        super().__init__(
            f"Custom reward {custom_rm_path!r} failed for {sample_context}: {type(cause).__name__}: {cause}"
        )

    def __reduce__(self) -> tuple:
        # BaseException otherwise restores this keyword-only constructor with
        # positional args, losing the original failure across Ray workers.
        return (
            _restore_reward_execution_error,
            (self.custom_rm_path, self.sample_context, self.cause),
            self.__dict__,
        )


def _restore_reward_execution_error(
    custom_rm_path: str, sample_context: str, cause: Exception
) -> RewardExecutionError:
    error = RewardExecutionError(custom_rm_path=custom_rm_path, sample_context=sample_context, cause=cause)
    error.__cause__ = cause
    return error


def _bounded_repr(value: Any) -> str:
    value_repr = repr(value)
    if len(value_repr) <= _MAX_CONTEXT_VALUE_LENGTH:
        return value_repr
    return f"{value_repr[: _MAX_CONTEXT_VALUE_LENGTH - 3]}..."


def _is_async_callable(function: Callable[..., Any]) -> bool:
    try:
        unwrapped = inspect.unwrap(function)
    except ValueError:
        unwrapped = function
    if inspect.iscoroutinefunction(unwrapped):
        return True

    call = getattr(unwrapped, "__call__", None)  # noqa: B004
    if call is None:
        return False
    try:
        call = inspect.unwrap(call)
    except ValueError:
        pass
    return inspect.iscoroutinefunction(call)


def _custom_reward_kwargs(function: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pass the evaluation flag only to custom rewards that accept it."""
    if "evaluation" not in kwargs:
        return kwargs
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        parameters = ()
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        or (
            parameter.name == "evaluation"
            and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        for parameter in parameters
    ):
        return kwargs
    return {key: value for key, value in kwargs.items() if key != "evaluation"}


def _custom_reward_result(args: Any, sample: Sample | list[Sample], result: Any, *, evaluation: bool) -> Any:
    if not isinstance(result, GroupOutcome):
        return result
    if not isinstance(sample, list) or not args.group_rm:
        raise JudgeContractError("GroupOutcome requires a custom group reward (--group-rm)")
    if result.status == "rejected":
        raise RuntimeError(f"Judge rejected group: {result.reason}")
    if len(result.results) != len(sample) or len({item["candidate_id"] for item in result.results}) != len(sample):
        raise JudgeContractError("Judge results must cover every sample exactly once")

    reward_key = (getattr(args, "eval_reward_key", None) if evaluation else None) or args.reward_key
    field = reward_key or "reward"
    rewards = []
    for item in result.results:
        payload = item["payload"]
        if type(payload.get(field)) not in (int, float):
            raise JudgeContractError(f"Judge result for {item['candidate_id']!r} requires a numeric {field!r}")
        rewards.append(payload if reward_key else payload[field])
    return rewards


def _sample_context(sample: Sample | list[Sample]) -> str:
    if isinstance(sample, list):
        displayed_samples = sample[:_MAX_GROUP_CONTEXT_SAMPLES]
        sample_contexts = "; ".join(
            f"sample[{sample_index}]=({_sample_context(group_sample)})"
            for sample_index, group_sample in enumerate(displayed_samples)
        )
        omitted_count = len(sample) - len(displayed_samples)
        omitted_context = f", omitted_samples={omitted_count}" if omitted_count > 0 else ""
        context = f"batch_size={len(sample)}, samples=[{sample_contexts}]{omitted_context}"
        if len(context) > _MAX_GROUP_CONTEXT_LENGTH:
            return f"{context[: _MAX_GROUP_CONTEXT_LENGTH - 3]}..."
        return context
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    request_id = metadata.get("request_id")
    context = [
        f"session_id={_bounded_repr(sample.session_id)}",
        f"index={_bounded_repr(sample.index)}",
        f"group_index={_bounded_repr(sample.group_index)}",
    ]
    if request_id is not None:
        context.append(f"request_id={_bounded_repr(request_id)}")
    return ", ".join(context)


def _get_shared_session() -> aiohttp.ClientSession:
    global _shared_session
    if _shared_session is None or _shared_session.closed:
        connector = aiohttp.TCPConnector(
            limit=64,
            enable_cleanup_closed=True,
        )
        timeout = aiohttp.ClientTimeout(total=120)
        _shared_session = aiohttp.ClientSession(connector=connector, timeout=timeout)
    return _shared_session


# ---------------------------------------------------------------------------
# RewardWorker: Ray Actor for process-isolated reward computation
# ---------------------------------------------------------------------------
# Solves three problems at once:
# 1. CPU-intensive reward functions no longer block the async event loop.
# 2. Built-in scorers (e.g. math_verify) run serially on the actor's main thread.
# 3. Synchronous custom scorers can opt into a threaded actor for overlapping judge I/O.
# ---------------------------------------------------------------------------


@ray.remote(num_cpus=0.25)
class RewardWorker:
    """Worker that executes synchronous reward functions in a dedicated
    process.

    Built-in rewards are dispatched by ``rm_type``. Custom reward functions are
    loaded by import path once per worker and then reused for subsequent calls.
    """

    def __init__(self) -> None:
        self._custom_reward_functions: dict[str, Callable[..., Any]] = {}
        self._reload_condition = threading.Condition()
        self._active_calls = 0
        self._pending_reloads = 0

    @contextmanager
    def _use_custom_reward(self, path: str) -> Iterator[Callable[..., Any]]:
        with self._reload_condition:
            self._reload_condition.wait_for(lambda: self._pending_reloads == 0)
            function = self._custom_reward_functions.get(path)
            if function is None:
                function = load_function(path)
                if not callable(function):
                    raise TypeError(f"Custom reward {path!r} is not callable.")
                self._custom_reward_functions[path] = function
            self._active_calls += 1
        try:
            yield function
        finally:
            with self._reload_condition:
                self._active_calls -= 1
                if not self._active_calls:
                    self._reload_condition.notify_all()

    def reload_custom_reward(self, path: str) -> None:
        """Reload and cache a custom reward function in this worker process."""
        from relax.utils.reload_utils import reload_function

        # importlib.reload mutates module globals that running scorers may still read.
        with self._reload_condition:
            self._pending_reloads += 1
            try:
                self._reload_condition.wait_for(lambda: self._active_calls == 0)
                function = reload_function(path)
                if function is None or not callable(function):
                    raise RuntimeError(f"Failed to reload custom reward {path!r} in RewardWorker.")
                self._custom_reward_functions[path] = function
            finally:
                self._pending_reloads -= 1
                self._reload_condition.notify_all()

    def compute_custom(
        self,
        path: str,
        args: Any,
        sample: Sample | list[Sample],
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Execute a synchronous custom reward payload."""
        # Context variables from the submitting process do not reach this worker.
        eval_recovery = (kwargs or {}).get("evaluation", False) and getattr(args, "inference_recovery", False)
        with self._use_custom_reward(path) as function, raw_score_errors() if eval_recovery else nullcontext():
            result = function(args, sample, **_custom_reward_kwargs(function, kwargs or {}))
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if close is not None:
                close()
            raise TypeError(f"Custom reward {path!r} returned an awaitable; declare it with async def.")
        return result

    def compute(self, rm_type: str, response: str, label, metadata: dict | None = None):
        """Dispatch to the registered synchronous reward function.

        Returns the same value the original function would return.
        """
        spec = get_reward_spec(rm_type)
        if spec is None or spec.mode != "sync":
            raise NotImplementedError(
                f"RewardWorker: unknown rm_type={rm_type!r}. Available: {list_reward_types('sync')}"
            )
        fn = spec.resolve()
        if spec.pass_metadata:
            return fn(response, label, metadata=metadata)
        return fn(response, label)


# ---------------------------------------------------------------------------
# RewardExecutor: manages the worker pool and per-process concurrency
# ---------------------------------------------------------------------------


class RewardExecutor:
    """Manage a reward worker pool and its concurrency limit.

    Default helpers share a per-process singleton; background judges own
    independent instances.
    """

    _instance: "RewardExecutor | None" = None

    def __init__(self, max_concurrency: int = 64, num_workers: int = 16, *, worker_name_prefix: str = "reward_worker"):
        self._max_concurrency = max_concurrency
        self._num_workers = num_workers
        self._worker_name_prefix = worker_name_prefix
        self._semaphore: asyncio.Semaphore | None = None
        self._workers: list = []
        self._worker_pools: dict[int, deque[ray.actor.ActorHandle]] = {}
        self._custom_pool_widths: dict[str, set[int]] = {}
        self._starting_workers: dict[int, dict[int, ray.actor.ActorHandle]] = {}
        self._worker_init_lock = None
        self._custom_reward_functions: dict[str, Callable[..., Any]] = {}
        self._custom_reward_is_async: dict[str, bool] = {}
        self._submission_cleanup_tasks: set[asyncio.Task] = set()

    # -- singleton access -----------------------------------------------------

    @classmethod
    def get_or_create(cls, max_concurrency: int = 64, num_workers: int = 16) -> "RewardExecutor":
        if cls._instance is None:
            cls._instance = cls(max_concurrency=max_concurrency, num_workers=num_workers)
        return cls._instance

    @classmethod
    def reload_custom_reward(cls, path: str) -> None:
        """Refresh a custom reward in the default executor and its workers."""
        executor = cls._instance
        if executor is None:
            return
        executor.refresh_custom_reward(path)

    # -- lazy init (must happen inside an event loop) -------------------------

    def _ensure_semaphore(self):
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)

    async def _ensure_workers(self, args: Any = None, *, builtin: bool = False) -> deque[ray.actor.ActorHandle]:
        concurrency = 1
        if not builtin and (path := getattr(args, "custom_rm_path", None)):
            concurrency = getattr(args, "reward_worker_max_concurrency", 1)
            self._custom_pool_widths.setdefault(path, set()).add(concurrency)
        if concurrency in self._worker_pools:
            return self._worker_pools[concurrency]
        if self._worker_init_lock is None:
            self._worker_init_lock = asyncio.Lock()
        async with self._worker_init_lock:
            if concurrency in self._worker_pools:
                return self._worker_pools[concurrency]
            options = with_control_plane_affinity(args, {"scheduling_strategy": "SPREAD", "get_if_exists": True})
            prefix = self._worker_name_prefix
            if concurrency > 1:
                # Ray reuses named actors even if their requested options differ. Keep built-ins on the main thread.
                prefix = f"{prefix}_threads_{concurrency}"
                options["max_concurrency"] = concurrency
            starting = self._starting_workers.setdefault(concurrency, {})

            def submit_batch(start: int, stop: int) -> None:
                for i in range(start, stop):
                    if i not in starting:
                        # Named lookups return weak handles. Retain the original across startup failures.
                        starting[i] = RewardWorker.options(name=f"{prefix}_{i}", **options).remote()

            startup_concurrency = getattr(args, "reward_worker_startup_concurrency", 16)
            batch_size = startup_concurrency or max(self._num_workers, 1)
            for start in range(0, self._num_workers, batch_size):
                stop = min(start + batch_size, self._num_workers)
                # Finish submission before a cancelled caller releases the init lock.
                await finish_before_cancellation(asyncio.to_thread(submit_batch, start, stop), "reward-worker-submit")
                if stop < self._num_workers:
                    # Actor handles exist before their constructors run. Only a ready batch admits the next.
                    results = await asyncio.gather(
                        *(starting[i].__ray_ready__.remote() for i in range(start, stop)),
                        return_exceptions=True,
                    )
                    for i, result in enumerate(results, start):
                        if isinstance(result, ray.exceptions.ActorDiedError):
                            del starting[i]
                    for result in results:
                        if isinstance(result, BaseException):
                            raise result
            workers = deque(starting[i] for i in range(self._num_workers))
            self._workers.extend(workers)
            self._worker_pools[concurrency] = workers
            del self._starting_workers[concurrency]
            logger.info(
                "RewardExecutor: created %d RewardWorker actors (calls per worker=%d, caller limit=%d)",
                self._num_workers,
                concurrency,
                self._max_concurrency,
            )
            return workers

    async def _next_worker(self, args: Any, *, builtin: bool = False) -> ray.actor.ActorHandle:
        workers = await self._ensure_workers(args, builtin=builtin)
        worker = workers[0]
        workers.rotate(-1)
        return worker

    def _load_custom_reward(self, path: str) -> Callable[..., Any]:
        function = self._custom_reward_functions.get(path)
        if function is None:
            function = load_function(path)
            if not callable(function):
                raise TypeError(f"Custom reward {path!r} is not callable.")
            self._custom_reward_functions[path] = function
            self._custom_reward_is_async[path] = _is_async_callable(function)
        return function

    def refresh_custom_reward(self, path: str) -> None:
        """Refresh a custom reward in this instance and its workers."""
        self._custom_reward_functions.pop(path, None)
        self._custom_reward_is_async.pop(path, None)

        # Refresh every worker of the custom pool, including cold workers. A separate
        # built-in pool should not import the business scorer just because it was reloaded.
        refs = [
            worker.reload_custom_reward.remote(path)
            for width in tuple(self._custom_pool_widths.get(path, ()))
            for worker in tuple(self._worker_pools.get(width, ()))
        ]
        if refs:
            ray.get(refs)

    def close_workers(self) -> None:
        """Release this instance's workers after scoring has stopped."""
        for worker in self._workers:
            ray.kill(worker)
        self._workers.clear()
        self._worker_pools.clear()
        self._custom_pool_widths.clear()
        # A partially built pool may contain named actors owned by another caller.
        self._starting_workers.clear()

    @staticmethod
    def _cancel_worker_call(ref, *, custom_rm_path: str) -> None:
        try:
            ray.cancel(ref, force=False)
        except Exception as exc:
            logger.warning("Failed to request cancellation for custom reward %r: %s", custom_rm_path, exc)

    @classmethod
    async def _cancel_after_submission(cls, submission_task: asyncio.Task, *, custom_rm_path: str) -> None:
        try:
            ref = await submission_task
        except Exception as exc:
            logger.warning(
                "Custom reward %r submission failed while handling cancellation: %s",
                custom_rm_path,
                exc,
            )
            return
        cls._cancel_worker_call(ref, custom_rm_path=custom_rm_path)

    async def _submit_worker_call(self, submit: Callable[[], Any], *, custom_rm_path: str) -> Any:
        submission_task = asyncio.create_task(asyncio.to_thread(submit))
        try:
            return await asyncio.shield(submission_task)
        except asyncio.CancelledError:
            cleanup_task = asyncio.create_task(
                self._cancel_after_submission(submission_task, custom_rm_path=custom_rm_path)
            )
            self._submission_cleanup_tasks.add(cleanup_task)
            cleanup_task.add_done_callback(self._submission_cleanup_tasks.discard)
            raise

    async def _execute_custom(
        self,
        args: Any,
        sample: Sample | list[Sample],
        kwargs: dict[str, Any],
    ) -> Any:
        path = args.custom_rm_path
        sample_context = _sample_context(sample)
        try:
            function = self._load_custom_reward(path)
            if self._custom_reward_is_async[path]:
                result = await function(args, sample, **_custom_reward_kwargs(function, kwargs))
            else:
                worker = await self._next_worker(args)
                ref = await self._submit_worker_call(
                    lambda: worker.compute_custom.remote(path, args, sample, kwargs),
                    custom_rm_path=path,
                )
                try:
                    result = await ref
                except asyncio.CancelledError:
                    self._cancel_worker_call(ref, custom_rm_path=path)
                    raise
            return _custom_reward_result(args, sample, result, evaluation=kwargs.get("evaluation", False))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise RewardExecutionError(
                custom_rm_path=path,
                sample_context=sample_context,
                cause=exc,
            ) from exc

    # -- public API -----------------------------------------------------------

    async def execute_batch(
        self, args: Any, samples: list[Sample], **kwargs: Any
    ) -> list[int | float | dict[str, Any]]:
        """Score a complete custom batch or fan out built-in rewards."""
        if args.custom_rm_path is not None and not kwargs.get("ignore_custom", False):
            return await self._execute_custom_with_concurrency(args, samples, **kwargs)
        return await asyncio.gather(*(self.execute(args, sample, **kwargs) for sample in samples))

    async def _execute_custom_with_concurrency(self, args, sample: Sample | list[Sample], **kwargs):
        """Execute one custom reward call with concurrency control."""
        if eval_reward_deferral_enabled():
            try:
                function = self._load_custom_reward(args.custom_rm_path)
            except Exception as exc:
                raise RewardExecutionError(
                    custom_rm_path=args.custom_rm_path, sample_context=_sample_context(sample), cause=exc
                ) from exc
            if getattr(function, "supports_async_eval", False) and defer_eval_reward(sample, kwargs):
                return [None] * len(sample) if isinstance(sample, list) else None
        self._ensure_semaphore()
        async with self._semaphore:
            # Keep inline custom scoring intact: nested RM calls must return
            # real scores, even while the surrounding eval collects judges.
            with collect_eval_rewards(args, enabled=False):
                return await self._execute_custom(args, sample, kwargs)

    async def execute(self, args, sample: Sample, *, _resolved_route=None, **kwargs):
        """Execute a single reward computation with concurrency control.

        - Custom rm paths bypass the format-aware router: async customs are
          awaited in the caller process; sync customs use ``compute_custom``.
        - Non-custom paths keep ``resolve_rm_type`` / registry dispatch.
        - Async rm_types (remote_rm, dapo-genrm) run in the event loop.
        - Sync rm_types are dispatched to the Ray worker pool.
        """
        if args.custom_rm_path is not None and not kwargs.get("ignore_custom", False):
            return await self._execute_custom_with_concurrency(args, sample, **kwargs)

        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        route = _resolved_route or resolve_rm_type(
            metadata_rm_type=metadata.get("rm_type"),
            args_rm_type=args.rm_type,
            label=sample.label,
            infer=args.rm_type_infer,
            fallback=args.rm_type_fallback,
            sample_index=getattr(sample, "index", None),
        )
        # Managed GenRM may share/offload policy GPUs; only independent
        # HTTP judges are safe to detach automatically. Capture before taking
        # a training-pool permit, and pin the resolved route for later scoring.
        if route.rm_type == "remote_rm" and defer_eval_reward(sample, kwargs, route=route):
            return None

        self._ensure_semaphore()
        evaluation = bool(kwargs.get("evaluation", False))
        async with self._semaphore:
            if route.zero_reward:
                # Fallback "zero": no dispatch. Reuse the dummy reward so the
                # 0.0 is reward-key aware and cannot mix dict/scalar shapes.
                return await _dummy_reward(args, evaluation=evaluation)

            rm_type = route.rm_type
            response = sample.response
            label = sample.label
            if route.boxed:
                response = extract_boxed_answer(response) or ""

            # --- async rm types: run in event loop -----------------------
            spec = get_reward_spec(rm_type) if rm_type else None
            if spec is not None and spec.mode == "async":
                function = spec.resolve()
                async_kwargs = (
                    _custom_reward_kwargs(function, {"evaluation": evaluation}) if "evaluation" in kwargs else {}
                )
                return await function(args, sample, **async_kwargs)

            # --- sync rm types: dispatch to worker pool ------------------
            # Default to sync path for any non-empty rm_type not registered
            # as async; unknown types keep failing inside the worker.
            if rm_type:
                worker = await self._next_worker(args, builtin=True)
                ref = worker.compute.remote(rm_type, response, label, metadata=metadata)
                return await ref

            # --- no rm_type specified -----------------------------------------
            raise NotImplementedError("Rule-based RM type is not specified.")


# ---------------------------------------------------------------------------
# Public API (backward-compatible)
# ---------------------------------------------------------------------------


def _get_reward_executor(args):
    max_concurrency = args.reward_max_concurrency
    if max_concurrency is None:
        max_concurrency = 64
    num_workers = args.reward_num_workers
    return RewardExecutor.get_or_create(
        max_concurrency=max_concurrency,
        num_workers=num_workers,
    )


async def _dummy_reward(args, *, evaluation: bool = False):
    # No-op reward. Paired with --custom-reward-post-process-path when real
    # scoring is deferred to a post-rollout batch pass, and reused by
    # --rm-type-fallback zero. Returns a dict containing the active reward
    # key(s) so downstream sample.reward[reward_key] / get_reward_value()
    # accesses do not KeyError or TypeError before post-process runs.
    reward_key = getattr(args, "reward_key", None)
    eval_reward_key = getattr(args, "eval_reward_key", None) if evaluation else None
    keys = tuple(dict.fromkeys(key for key in (reward_key, eval_reward_key) if key))
    if keys:
        return dict.fromkeys(keys, 0.0)
    return 0.0


async def _dummy_reward_handler(args, sample: Sample, *, evaluation: bool = False):
    return await _dummy_reward(args, evaluation=evaluation)


async def remote_rm(args, sample: Sample, max_retries: int = 10):
    payload = {
        "prompt": sample.prompt,
        "response": sample.response,
        "label": sample.label,
    }
    session = _get_shared_session()
    for attempt in range(max_retries):
        try:
            async with session.post(args.rm_url, json=payload) as resp:
                resp.raise_for_status()
                return await resp.json()
        except Exception as e:
            if attempt + 1 >= max_retries:
                logger.warning(f"remote_rm failed after {attempt + 1} attempts: {e}")
                raise
            backoff = min(2**attempt, 30) + random.random()
            logger.info(f"remote_rm: {type(e).__name__}, retrying in {backoff:.1f}s ({attempt + 1}/{max_retries})")
            await asyncio.sleep(backoff)


# Async rm_types run in the event loop (not dispatched to the worker pool).
register_reward("remote_rm", remote_rm, mode="async")
register_reward("dapo-genrm", async_compute_score_genrm, mode="async")
# `dummy` returns 0 without any computation. Use it when the real reward is
# produced elsewhere (e.g., --custom-reward-post-process-path does batched
# GenRM scoring after all rollout finishes).
register_reward("dummy", _dummy_reward_handler, mode="async")


@trace_reward(args_arg="args", sample_arg="sample")
async def async_rm(args, sample: Sample, **kwargs):
    """Single-sample reward computation.

    Delegates to RewardExecutor which handles concurrency control and process
    isolation for CPU-bound / thread-unsafe reward functions.
    """
    with eval_judge_errors(kwargs.get("evaluation", False) and getattr(args, "inference_recovery", False)):
        return await _get_reward_executor(args).execute(args, sample, **kwargs)


@trace_reward(args_arg="args", sample_arg="samples")
async def batched_async_rm(
    args,
    samples: list[Sample],
    **kwargs,
) -> list[int | float | dict[str, Any]]:
    """Score multiple samples.

    Custom rewards receive the complete sample payload in one invocation.
    Built-in rewards are evaluated independently for each sample.
    """
    with eval_judge_errors(kwargs.get("evaluation", False) and getattr(args, "inference_recovery", False)):
        return await _get_reward_executor(args).execute_batch(args, samples, **kwargs)
