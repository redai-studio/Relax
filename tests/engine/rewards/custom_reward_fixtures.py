# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import asyncio
import functools
import os
import threading
import time
from typing import Any

import ray


_sync_load_attribute_count = 0
_module_reload_count = globals().get("_module_reload_count", 0) + 1
_reward_pair = threading.Barrier(2)


def sync_paired_reward(args: Any, sample: Any) -> dict[str, int]:
    # Each actor has its own barrier. Both calls must enter the same process to score.
    _reward_pair.wait(timeout=args.judge_timeout)
    return {"pid": os.getpid(), "score": sample.index}


def sync_pid_reward(args: Any, sample: Any, **kwargs: Any) -> dict[str, int]:
    del kwargs
    if getattr(args, "reward_delay", 0):
        time.sleep(args.reward_delay)
    return {"pid": os.getpid(), "index": sample.index}


async def async_pid_reward(args: Any, sample: Any, **kwargs: Any) -> dict[str, int]:
    del args, kwargs
    return {"pid": os.getpid(), "index": sample.index}


def _evaluation_result(sample: Any, evaluation: bool | None) -> Any:
    if isinstance(sample, list):
        return [_evaluation_result(item, evaluation) for item in sample]
    return {"index": sample.index, "evaluation": evaluation}


def sync_evaluation_reward(args: Any, sample: Any, *, evaluation: bool = False) -> Any:
    del args
    return _evaluation_result(sample, evaluation)


async def async_evaluation_reward(args: Any, sample: Any, *, evaluation: bool = False) -> Any:
    return sync_evaluation_reward(args, sample, evaluation=evaluation)


def sync_evaluation_kwargs_reward(args: Any, sample: Any, **kwargs: Any) -> Any:
    del args
    return _evaluation_result(sample, kwargs["evaluation"])


async def async_evaluation_kwargs_reward(args: Any, sample: Any, **kwargs: Any) -> Any:
    return sync_evaluation_kwargs_reward(args, sample, **kwargs)


def sync_legacy_reward(args: Any, sample: Any) -> Any:
    del args
    return _evaluation_result(sample, None)


async def async_legacy_reward(args: Any, sample: Any) -> Any:
    return sync_legacy_reward(args, sample)


async def async_batch_pid_reward(args: Any, samples: list[Any], **kwargs: Any) -> list[dict[str, int]]:
    del args, kwargs
    pid = os.getpid()
    return [{"pid": pid, "index": sample.index, "batch_size": len(samples)} for sample in samples]


async def async_reload_count_reward(args: Any, sample: Any, **kwargs: Any) -> dict[str, int]:
    del args, kwargs
    return {"pid": os.getpid(), "index": sample.index, "reload_count": _module_reload_count}


class AsyncPidReward:
    async def __call__(self, args: Any, sample: Any, **kwargs: Any) -> dict[str, int]:
        del args, kwargs
        return {"pid": os.getpid(), "index": sample.index}


async_callable_pid_reward = AsyncPidReward()


def _wrapped_async_pid_reward(function):
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any):
        return function(*args, **kwargs)

    return wrapper


wrapped_async_pid_reward = _wrapped_async_pid_reward(async_pid_reward)


def sync_conditional_reward(args: Any, sample: Any, **kwargs: Any) -> int:
    del kwargs
    if args.fail_reward:
        raise ValueError(f"bad sample index={sample.index}")
    return sample.index


@ray.remote(num_cpus=0)
class RewardGate:
    """Observe every arrival without imposing a concurrency limit."""

    def __init__(self, target: int, timeout: float) -> None:
        self.target = target
        self.timeout = timeout
        self.ready = asyncio.Event()
        self.released = asyncio.Event()
        self.current = self.maximum = self.calls = 0
        self.worker_pids: set[int] = set()

    async def hold(self, worker_pid: int) -> None:
        self.worker_pids.add(worker_pid)
        self.calls += 1
        self.current += 1
        self.maximum = max(self.maximum, self.current)
        if self.current == self.target:
            self.ready.set()
        try:
            await asyncio.wait_for(self.released.wait(), timeout=self.timeout)
        finally:
            self.current -= 1

    async def wait_ready(self) -> None:
        await asyncio.wait_for(self.ready.wait(), timeout=self.timeout)

    def release(self) -> None:
        self.released.set()

    def counts(self) -> tuple[int, int, int]:
        return self.current, self.maximum, self.calls

    def worker_count(self) -> int:
        return len(self.worker_pids)


def sync_concurrency_reward(args: Any, sample: Any, **kwargs: Any) -> float:
    del sample, kwargs
    assert threading.current_thread() is threading.main_thread(), (
        "Default sync rewards require the worker main thread."
    )
    ray.get(args.reward_gate.hold.remote(os.getpid()), timeout=args.judge_timeout)
    return 1.0


def sync_batch_conditional_reward(args: Any, samples: list[Any], **kwargs: Any) -> list[dict[str, int]]:
    del kwargs
    if args.fail_reward:
        raise ValueError("batch reward failed")
    pid = os.getpid()
    return [{"pid": pid, "index": sample.index, "batch_size": len(samples)} for sample in samples]


def sync_batch_concurrency_reward(args: Any, samples: list[Any], **kwargs: Any) -> list[float]:
    score = sync_concurrency_reward(args, samples, **kwargs)
    return [score] * len(samples)


def sync_reload_count_reward(args: Any, sample: Any, **kwargs: Any) -> dict[str, int]:
    del args, kwargs
    return {"pid": os.getpid(), "index": sample.index, "reload_count": _module_reload_count}


def _sync_load_count_reward(args: Any, sample: Any, **kwargs: Any) -> dict[str, int]:
    del kwargs
    if getattr(args, "reward_delay", 0):
        time.sleep(args.reward_delay)
    return {"pid": os.getpid(), "index": sample.index, "load_count": _sync_load_attribute_count}


def __getattr__(name: str) -> Any:
    # load_function resolves this dynamic attribute once in each process. The
    # reward result exposes the count so the test can distinguish loading from
    # repeated reward invocations.
    global _sync_load_attribute_count
    if name == "sync_load_count_reward":
        _sync_load_attribute_count += 1
        return _sync_load_count_reward
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
