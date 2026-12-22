# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Leader-follower prefill staggering for homogeneous GRPO prompt groups (V4
P1-F).

When all responses of a prompt group share the same first-turn prefix and are
pinned to one engine via manual group routing, submitting all G requests in the
same instant can cause redundant prefill before the radix prefix cache warms.

Safety guarantees:
1. Followers wait *before* acquiring the inference permit (semaphore) so they
   never hold concurrency slots while waiting for the leader.
2. Two-stage bounded wait:
   - Pre-dispatch watchdog bounds waiting until the leader actually starts its
     engine request (guards against leader queueing/preprocessing stalls).
   - Stagger timer starts only when the leader actually dispatches the request,
     releasing followers on timeout or early leader completion without waiting
     for full leader decode.
3. Any leader error, cancellation, abort, or early exit immediately wakes all
   followers so the group can never deadlock.
4. Per-slot sampling seeds, logprobs, cancellation, retry, and reward semantics
   remain unchanged.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class PrefillStaggerConfig:
    """Configuration for 1+(G-1) leader-follower group prefill staggering."""

    enabled: bool = False
    stagger_timeout_s: float = 0.5
    pre_dispatch_timeout_s: float = 2.0
    min_prompt_tokens: int = 0

    def __post_init__(self) -> None:
        if self.stagger_timeout_s < 0.0:
            raise ValueError("stagger_timeout_s must be >= 0")
        if self.pre_dispatch_timeout_s <= 0.0:
            raise ValueError("pre_dispatch_timeout_s must be > 0")
        if self.min_prompt_tokens < 0:
            raise ValueError("min_prompt_tokens must be >= 0")

    @classmethod
    def from_args(cls, args: Any) -> "PrefillStaggerConfig":
        return cls(
            enabled=bool(getattr(args, "rollout_group_prefill_stagger", False)),
            stagger_timeout_s=float(getattr(args, "rollout_group_prefill_stagger_timeout", 0.5)),
            pre_dispatch_timeout_s=float(getattr(args, "rollout_group_prefill_pre_dispatch_timeout", 2.0)),
            min_prompt_tokens=int(getattr(args, "rollout_group_prefill_min_prompt_tokens", 0)),
        )


def _get_preencoded_ids(sample: Any) -> list[int] | None:
    prompt_ids = getattr(sample, "prompt_token_ids", None)
    if prompt_ids is not None:
        return list(prompt_ids)
    metadata = getattr(sample, "metadata", None)
    if isinstance(metadata, dict):
        meta_ids = metadata.get("prompt_token_ids")
        if isinstance(meta_ids, list) and meta_ids:
            return meta_ids
    return None


def _sample_prompt_identity(sample: Any) -> Any:
    prompt_ids = _get_preencoded_ids(sample)
    if prompt_ids is not None:
        return ("ids", tuple(prompt_ids))
    return ("prompt", getattr(sample, "prompt", None))


def _sample_has_unexpanded_multimodal_inputs(sample: Any) -> bool:
    """Return True when a sample carries raw multimodal payloads whose visual
    placeholder tokens have not yet been expanded into ``prompt_token_ids``."""
    if _get_preencoded_ids(sample) is not None or getattr(sample, "tokens", None):
        return False
    mm_inputs = getattr(sample, "multimodal_inputs", None)
    if isinstance(mm_inputs, dict):
        return any(bool(v) for v in mm_inputs.values())
    return bool(mm_inputs)


def _sample_prompt_token_count(sample: Any, *, tokenizer: Any = None) -> int | None:
    prompt_ids = _get_preencoded_ids(sample)
    if prompt_ids is not None:
        return len(prompt_ids)
    tokens = getattr(sample, "tokens", None)
    resp_len = int(getattr(sample, "response_length", 0) or 0)
    if tokens:
        return max(0, len(tokens) - resp_len)
    prompt = getattr(sample, "prompt", None)
    if tokenizer is not None and isinstance(prompt, str) and prompt:
        try:
            encoded = tokenizer.encode(prompt, add_special_tokens=False)
            return len(encoded)
        except Exception:
            return None
    return None


def _is_multi_engine_without_manual_routing(
    args: Any,
    routing_policies: Sequence[str | None] | None,
) -> bool:
    """Detect multi-engine rollouts where prefill is not pinned to one
    engine."""
    if routing_policies is None:
        return False
    # router_routing_policies() returns (policy,) or (prefill_policy, decode_policy)
    # under P/D disaggregation. Only prefill-stage manual affinity guarantees prefix reuse.
    prefill_policy = routing_policies[0] if routing_policies else None
    if prefill_policy == "manual":
        return False
    external_addrs = getattr(args, "rollout_external_engine_addrs", None)
    if external_addrs and len(external_addrs) > 1:
        return True
    prefill_servers = int(getattr(args, "prefill_num_servers", 0) or 0)
    if prefill_servers > 1:
        return True
    rollout_gpus = int(getattr(args, "rollout_num_gpus", 0) or 0)
    gpus_per_engine = int(getattr(args, "rollout_num_gpus_per_engine", 0) or 0)
    if rollout_gpus > 0 and gpus_per_engine > 0 and rollout_gpus // gpus_per_engine > 1:
        return True
    return False


def is_eligible_for_prefill_stagger(
    config: PrefillStaggerConfig,
    group: Sequence[Any],
    *,
    evaluation: bool = False,
    args: Any = None,
    routing_policies: Sequence[str | None] | None = None,
    tokenizer: Any = None,
) -> bool:
    """Only enable staggering for homogeneous first-turn training groups."""
    if not config.enabled or evaluation or len(group) <= 1:
        return False

    if args is not None:
        # Custom generators may not delegate to _generate(), where leader dispatch is signalled.
        if getattr(args, "custom_generate_function_path", None):
            return False
        if _is_multi_engine_without_manual_routing(args, routing_policies):
            return False

    first_id = _sample_prompt_identity(group[0])
    for sample in group:
        if getattr(sample, "generate_function_path", None):
            return False
        if int(getattr(sample, "response_length", 0) or 0) > 0:
            return False
        status = getattr(sample, "status", None)
        status_name = getattr(status, "name", str(status)) if status is not None else ""
        if status_name in ("COMPLETED", "TRUNCATED"):
            return False
        if _sample_prompt_identity(sample) != first_id:
            return False

    if config.min_prompt_tokens > 0 and not _sample_has_unexpanded_multimodal_inputs(group[0]):
        prompt_tokens = _sample_prompt_token_count(group[0], tokenizer=tokenizer)
        if prompt_tokens is None or prompt_tokens < config.min_prompt_tokens:
            return False

    return True


@dataclass(frozen=True)
class StaggerRole:
    """Context-bound role for one request inside a staggered prompt group."""

    coordinator: "GroupPrefillCoordinator"
    is_leader: bool


_ACTIVE_STAGGER_ROLE: ContextVar[StaggerRole | None] = ContextVar("relax_prefill_stagger_role", default=None)


def get_active_stagger_role() -> StaggerRole | None:
    return _ACTIVE_STAGGER_ROLE.get()


def bind_stagger_role(role: StaggerRole | None):
    return _ACTIVE_STAGGER_ROLE.set(role)


def reset_stagger_role(token: Any) -> None:
    _ACTIVE_STAGGER_ROLE.reset(token)


class GroupPrefillCoordinator:
    """Coordinates 1 leader + (G-1) followers for a single prompt group."""

    def __init__(
        self,
        config: PrefillStaggerConfig,
        *,
        abort_check: Callable[[], bool] | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.config = config
        self._abort_check = abort_check
        self._clock = clock

        self._created_at = self._clock()
        self._dispatched_event = asyncio.Event()
        self._release_event = asyncio.Event()

        self.leader_dispatched_at: float | None = None
        self.release_reason: str | None = None
        self.follower_wait_times: list[float] = []

    def mark_leader_dispatched(self) -> None:
        """Called by the leader immediately before issuing its engine POST."""
        if not self._dispatched_event.is_set():
            self.leader_dispatched_at = self._clock()
            self._dispatched_event.set()
            if self.config.stagger_timeout_s <= 0.0:
                self._release("zero_stagger")

    def mark_leader_finished(self, *, failed: bool = False, cancelled: bool = False) -> None:
        """Called in leader's finally block to guarantee followers always
        wake."""
        if cancelled:
            self._release("leader_cancelled")
        elif failed:
            self._release("leader_failed")
        else:
            self._release("leader_completed")

    def mark_aborted(self) -> None:
        """Immediately wake all waiting followers on rollout abort."""
        self._release("aborted")

    def _release(self, reason: str) -> None:
        if not self._dispatched_event.is_set():
            self._dispatched_event.set()
        if not self._release_event.is_set():
            self.release_reason = reason
            self._release_event.set()

    async def wait_for_leader(self) -> str:
        """Called by each follower *before* acquiring the inference semaphore.

        Returns the release reason string for diagnostics.
        """
        t_start = self._clock()
        try:
            if self._abort_check is not None and self._abort_check():
                self._release("aborted")
                return self.release_reason or "aborted"

            if self._release_event.is_set():
                return self.release_reason or "already_released"

            # Stage 1: wait for the leader to actually dispatch its request,
            # guarded by the pre-dispatch watchdog so queuing stalls cannot hang
            # followers.
            if not self._dispatched_event.is_set():
                remaining_pre = self.config.pre_dispatch_timeout_s - (self._clock() - self._created_at)
                if remaining_pre <= 0.0:
                    self._release("pre_dispatch_watchdog")
                    return self.release_reason or "pre_dispatch_watchdog"
                try:
                    await asyncio.wait_for(self._dispatched_event.wait(), timeout=remaining_pre)
                except asyncio.TimeoutError:
                    self._release("pre_dispatch_watchdog")
                    return self.release_reason or "pre_dispatch_watchdog"

            if self._release_event.is_set():
                return self.release_reason or "released"

            if self._abort_check is not None and self._abort_check():
                self._release("aborted")
                return self.release_reason or "aborted"

            # Stage 2: stagger timer starts strictly from leader_dispatched_at.
            dispatched_at = self.leader_dispatched_at if self.leader_dispatched_at is not None else self._clock()
            remaining_stagger = self.config.stagger_timeout_s - (self._clock() - dispatched_at)
            if remaining_stagger <= 0.0:
                self._release("stagger_timeout")
                return self.release_reason or "stagger_timeout"

            try:
                await asyncio.wait_for(self._release_event.wait(), timeout=remaining_stagger)
            except asyncio.TimeoutError:
                self._release("stagger_timeout")
            return self.release_reason or "stagger_timeout"
        finally:
            self.follower_wait_times.append(max(0.0, self._clock() - t_start))

    def summary(self) -> dict[str, Any]:
        return {
            "release_reason": self.release_reason,
            "leader_dispatched": self.leader_dispatched_at is not None,
            "followers_waited": len(self.follower_wait_times),
            "follower_wait_mean_s": (
                sum(self.follower_wait_times) / len(self.follower_wait_times) if self.follower_wait_times else 0.0
            ),
            "follower_wait_max_s": max(self.follower_wait_times, default=0.0),
        }
