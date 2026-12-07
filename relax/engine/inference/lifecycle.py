# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission and weight-update fences, independent of GPU libraries."""

import asyncio
from collections.abc import Awaitable
from functools import wraps
from typing import Any, Callable
from uuid import uuid4


class AdmissionLedger:
    """One actor-loop ledger; drains yield so completions always make
    progress."""

    def __init__(self, confirm_idle: Callable[[set[str]], Awaitable[None]]) -> None:
        self.confirm_idle = confirm_idle
        self.ended_streams: dict[str, str] = {}
        self.fences: set[str] = set()
        self.permits: set[str] = set()
        self.unfinished_requests: dict[str, tuple[str, tuple[str, ...]]] = {}
        self.changed = asyncio.Condition()

    def admit(self) -> str:
        token = uuid4().hex
        self.permits.add(token)
        return token

    async def complete(self, token: str) -> None:
        async with self.changed:
            self.permits.discard(token)
            self.unfinished_requests.pop(token, None)
            self.ended_streams.pop(token, None)
            self.changed.notify_all()

    async def retain_unfinished(self, token: str, model_id: str, rids: tuple[str, ...]) -> None:
        async with self.changed:
            if token in self.permits:
                self.unfinished_requests[token] = model_id, rids
                self.changed.notify_all()

    async def end_error_stream(self, token: str, model_id: str) -> None:
        async with self.changed:
            if token in self.permits:
                self.ended_streams[token] = model_id
                self.changed.notify_all()

    async def wait_for_active_requests(self, timeout: float) -> None:
        """Wait for dispatchers to settle before shutting down the backend."""
        async with self.changed:
            await asyncio.wait_for(
                self.changed.wait_for(lambda: self.permits <= self.unfinished_requests.keys()), timeout=timeout
            )

    async def drain(self, fence: str, timeout: float) -> None:
        # A failure or cancellation deliberately leaves the fence closed.
        self.fences.add(fence)
        async with self.changed:
            await asyncio.wait_for(
                self.changed.wait_for(lambda: self.permits <= self.ended_streams.keys()), timeout=timeout
            )
            if self.ended_streams:
                # A batch error can end the stream before earlier prompts stop.
                await asyncio.wait_for(self.confirm_idle(set(self.ended_streams.values())), timeout=timeout)
                self.permits.difference_update(self.ended_streams)
                for token in self.ended_streams:
                    self.unfinished_requests.pop(token, None)
                self.ended_streams.clear()
                self.changed.notify_all()


def committed_policy_weight_version(actor: Any) -> str:
    """Read the transport's committed version after its actual sync returns."""
    if getattr(actor, "_use_dcs_hybrid_weight_sync", False):
        return str(actor.checkpoint_engine_client.backend.weight_version)
    if hasattr(actor, "policy_version"):
        return str(actor.policy_version)
    return str(actor.weight_updater.weight_version)


def managed_weight_update(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Fence rank-zero backend updates only when using the managed rollout
    handle.

    A failed update keeps admission closed until the task is recovered. Legacy
    handles and their existing lifecycle are unaffected.
    """

    @wraps(fn)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        from relax.distributed.ray.inference_handle import ManagedRolloutHandle

        handle = getattr(self, "rollout_manager", None)
        manager = handle.inference_manager if isinstance(handle, ManagedRolloutHandle) else None
        if (
            manager is None
            or getattr(self.args, "debug_train_only", False)
            or getattr(self.args, "debug_rollout_only", False)
        ):
            return fn(self, *args, **kwargs)
        import ray
        import torch.distributed as dist

        from relax.utils.distributed_utils import get_gloo_group

        group = get_gloo_group() if dist.is_initialized() else None

        def rank_zero(action: Callable[[], Any]) -> Any:
            outcome = [None, None]
            if self.args.rank == 0:
                try:
                    outcome[0] = action()
                except Exception as exc:
                    outcome[1] = type(exc).__name__
            if group is not None:
                dist.broadcast_object_list(outcome, src=0, group=group)
            if outcome[1] is not None:
                raise RuntimeError(f"Inference weight-update fence failed: {outcome[1]}")
            return outcome[0]

        source = "dcs" if getattr(self, "_use_dcs_hybrid_weight_sync", False) else "backend"
        token = rank_zero(lambda: ray.get(manager.begin_weight_update.remote(source)))
        local_error = None
        result = None
        try:
            kwargs["weight_token"] = token
            result = fn(self, *args, **kwargs)
        except Exception as exc:
            local_error = exc
        if group is not None:
            failures = [None] * dist.get_world_size(group=group)
            failure = f"{type(local_error).__name__}: {local_error}" if local_error is not None else None
            dist.all_gather_object(failures, failure, group=group)
            if any(item is not None for item in failures):
                failed_ranks = [rank for rank, item in enumerate(failures) if item is not None]
                raise RuntimeError(
                    f"Policy weight synchronization failed on ranks {failed_ranks}: {failures}"
                ) from local_error
        elif local_error is not None:
            raise local_error
        rank_zero(lambda: ray.get(manager.end_weight_update.remote(token, committed_policy_weight_version(self))))
        return result

    return wrapped


def run_on_training_rank_zero(function: Callable[[], Any], *, phase: str) -> Any:
    """Share a control operation's result before any rank can raise."""
    import torch.distributed as dist

    from relax.utils.distributed_utils import get_gloo_group

    group = get_gloo_group()
    outcome = [None]
    if dist.get_rank(group) == 0:
        try:
            outcome[0] = {"value": function(), "error": None}
        except Exception as error:
            outcome[0] = {"value": None, "error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(outcome, src=0, group=group)
    if outcome[0]["error"] is not None:
        raise RuntimeError(f"{phase} failed: {outcome[0]['error']}")
    return outcome[0]["value"]
