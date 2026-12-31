# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Reward computation over the original exported Sample references."""

from __future__ import annotations

import asyncio
import copy
import inspect
import time
from contextlib import AbstractAsyncContextManager, nullcontext
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

from relax.agentic import format_agentic_status
from relax.agentic.pipeline.runtime import RuntimeGroupStream, finish_before_cancellation
from relax.agentic.profile import mark_sample_agentic_event
from relax.engine.filters.base_types import MetricGatherer, call_dynamic_filter, unpack_dynamic_filter_result
from relax.engine.rewards import async_rm, batched_async_rm
from relax.utils import tracing
from relax.utils.logging_utils import get_logger
from relax.utils.tracing.advantage import record_custom_advantage_results


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Callable, Iterable

    from relax.agentic.pipeline import GroupExport, SessionExport
    from relax.utils.types import Sample


logger = get_logger(__name__)


class RewardDomain:
    """Compute every reward field on the exported Sample refs.

    Ordinary RM and group RM are alternative producers of ``Sample.reward``.
    Custom advantage is an optional post-process, and the group filter observes
    the final ordered Sample list.
    """

    def __init__(
        self,
        args: Namespace,
        rollout_mode: Literal["train", "eval"],
        group_filter: Callable[[list[Sample]], Any] | None,
    ) -> None:
        self.args = args
        self.group_rm = args.group_rm
        self._evaluation = rollout_mode == "eval"

        custom_advantage_path = args.agentic_custom_advantage_path if rollout_mode == "train" else None
        pre_filter_path = None if self._evaluation else getattr(args, "agentic_pre_reward_filter_path", None)
        if pre_filter_path and (self.group_rm or custom_advantage_path):
            raise ValueError("The agentic pre-reward filter requires ordinary per-sample rewards")
        self.pre_reward_filter = None
        self.custom_advantage_func = None
        if pre_filter_path or custom_advantage_path:
            from relax.utils.utils import load_function

            if pre_filter_path:
                self.pre_reward_filter = load_function(pre_filter_path)
            if custom_advantage_path:
                self.custom_advantage_func = load_function(custom_advantage_path)
        self._group_filter = group_filter if rollout_mode == "train" else None
        # Why the last group filter rejected, for the observability stage record.
        # Set by finalize_group; see the invariant documented there.
        self.last_filter_drop_reason: str | None = None
        self._metric_gatherer = MetricGatherer()
        self._pre_filter_raw_reward_sum = 0.0
        self._pre_filter_raw_reward_count = 0
        self._scored_session_ids: set[str] = set()
        self._progress_callback: Callable[[], None] = lambda: None

    @property
    def scored_session_count(self) -> int:
        return len(self._scored_session_ids)

    def set_progress_callback(self, callback: Callable[[], None]) -> None:
        self._progress_callback = callback

    def finish_step_progress(self, samples: Iterable[Sample]) -> None:
        self._scored_session_ids.difference_update(
            sample.session_id for sample in samples if sample.session_id is not None
        )

    def note_scored_sessions(self, stream: RuntimeGroupStream) -> None:
        self._add_scored_sessions(result.session_id for result in stream.session_results)

    def discard_group_progress(self, stream: RuntimeGroupStream) -> None:
        previous_count = len(self._scored_session_ids)
        self._scored_session_ids.difference_update(result.session_id for result in stream.session_results)
        if len(self._scored_session_ids) != previous_count:
            self._progress_callback()

    async def check_before_reward(self, group: GroupExport) -> tuple[bool, str | None]:
        """Check a complete group before scheduling its per-sample rewards."""
        result = self.pre_reward_filter(self.args, group.samples)
        if inspect.isawaitable(result):
            result = await result
        keep, reason = unpack_dynamic_filter_result(result)
        if not keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason)
            logger.info(format_agentic_status(f"Filtered 1 group before reward: {reason}"))
        return keep, reason

    async def score_sessions(
        self,
        stream: RuntimeGroupStream,
        *,
        observe_reward: Callable[[list[Sample]], AbstractAsyncContextManager] | None = None,
    ) -> None:
        """Start ordinary RM as each Session export becomes available.

        A controlled Session drop ends this helper immediately, allowing the
        sibling Runtime gather in ``_run_group()`` to trigger Group cleanup.
        """
        tasks = tuple(
            asyncio.create_task(
                self._score_session(result.session_id, result.completion, observe_reward),
                name=f"agentic-session-reward:{result.session_id}",
            )
            for result in stream.session_results
        )
        pending = set(tasks)
        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                # Read the whole completion batch so a controlled drop cannot hide an RM failure.
                if None in [task.result() for task in done]:
                    return
        finally:
            for task in tasks:
                task.cancel()
            await finish_before_cancellation(
                asyncio.gather(*tasks, return_exceptions=True), "agentic-session-reward-cleanup"
            )

    async def score_group(
        self,
        group: GroupExport,
        *,
        observe_reward: Callable[[list[Sample]], AbstractAsyncContextManager] | None = None,
    ) -> None:
        """Run group RM after every Session export in the Group is complete."""
        async with observe_reward(group.samples) if observe_reward else nullcontext():
            samples = group.samples
            reward_start_at = time.time()
            for sample in samples:
                mark_sample_agentic_event(sample, "reward_arrive_at", reward_start_at)
                mark_sample_agentic_event(sample, "reward_start_at", reward_start_at)
            rewards = await batched_async_rm(self.args, samples, evaluation=self._evaluation)
            reward_end_at = time.time()
            for sample, reward in zip(samples, rewards, strict=True):
                sample.reward = reward
                mark_sample_agentic_event(sample, "reward_end_at", reward_end_at)

    def observe_pre_filter_raw_reward(self, group: GroupExport) -> None:
        if self._evaluation:
            return
        for sample in group.samples:
            if sample.reward is None:
                continue
            try:
                value = sample.get_reward_value(self.args)
            except (KeyError, TypeError):
                # Custom filters can consume rewards outside the scalar RM contract.
                continue
            if isinstance(value, Real):
                self._pre_filter_raw_reward_sum += float(value)
                self._pre_filter_raw_reward_count += 1

    async def apply_custom_advantage(self, group: GroupExport) -> bool:
        """Write per-export custom advantage values or reject the whole
        Group."""
        with tracing.stages.advantage_compute(estimator=self.args.agentic_custom_advantage_path) as span:
            payload = [
                {export.name: copy.deepcopy(export.sample.metadata) for export in session.exports}
                for session in group.sessions
            ]
            result = self.custom_advantage_func(payload)
            if asyncio.iscoroutine(result):
                result = await result
            accepted = result is not None
            if not accepted:
                self._log_filtered_group()
            else:
                for session_result, session in zip(result, group.sessions, strict=True):
                    for export in session.exports:
                        value = session_result[export.name]
                        if not isinstance(value, list):
                            export.sample.custom_advantage = float(value)
                            continue
                        expanded = [0.0] * export.sample.response_length
                        for turn_value, (start, end) in zip(value, export.sample.custom_advantage, strict=True):
                            expanded[start:end] = [float(turn_value)] * (end - start)
                        export.sample.custom_advantage = expanded
            span.freeze_end()
            record_custom_advantage_results(span, group, accepted)
            return accepted

    def finalize_group(self, group: GroupExport) -> GroupExport | None:
        """Apply the final global filter and expose complete Sample refs."""
        samples = group.samples
        finalize_start_at = time.time()
        for sample in samples:
            mark_sample_agentic_event(sample, "group_finalize_start_at", finalize_start_at)
        self.last_filter_drop_reason = None
        try:
            # Normalize the configured filter once, preserving its drop reason.
            filter_output = call_dynamic_filter(self._group_filter, samples)
            if not filter_output.keep:
                self._metric_gatherer.on_dynamic_filter_drop(filter_output.reason)
                self._log_filtered_group()
                # Read by the caller's stage recorder. Safe as a plain attribute
                # because this method is synchronous: nothing can interleave
                # between it returning None and the caller reading the reason.
                self.last_filter_drop_reason = filter_output.reason
                return None
            self._metric_gatherer.on_group_accepted()
            return group
        finally:
            finalize_end_at = time.time()
            for sample in samples:
                mark_sample_agentic_event(sample, "group_finalize_end_at", finalize_end_at)

    def collect_metrics(self) -> dict[str, int | float]:
        """Drain completed logical Group selection decisions since the last
        report."""
        metrics = self._metric_gatherer.collect()
        self._metric_gatherer = MetricGatherer()
        if self._pre_filter_raw_reward_count:
            metrics["rollout/pre_filter/raw_reward"] = (
                self._pre_filter_raw_reward_sum / self._pre_filter_raw_reward_count
            )
        self._pre_filter_raw_reward_sum = 0.0
        self._pre_filter_raw_reward_count = 0
        return metrics

    async def _score_session(
        self,
        session_id: str,
        completion: asyncio.Future[SessionExport | None],
        observe_reward: Callable[[list[Sample]], AbstractAsyncContextManager] | None = None,
    ) -> SessionExport | None:
        """Score every JSONL Sample exported by one completed Session."""
        outcome = await asyncio.shield(completion)
        if outcome is None:
            return None
        reward_arrive_at = time.time()
        for export in outcome.exports:
            mark_sample_agentic_event(export.sample, "reward_arrive_at", reward_arrive_at)
        tasks = [asyncio.create_task(self._score_sample(export.sample, observe_reward)) for export in outcome.exports]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await finish_before_cancellation(
                asyncio.gather(*tasks, return_exceptions=True), "agentic-export-reward-cleanup"
            )
        self._add_scored_sessions((session_id,))
        return outcome

    async def _score_sample(
        self,
        sample: Sample,
        observe_reward: Callable[[list[Sample]], AbstractAsyncContextManager] | None = None,
    ) -> None:
        """Reuse an exported reward or submit one ordinary RM call."""
        async with observe_reward([sample]) if observe_reward else nullcontext():
            if sample.reward is None:
                mark_sample_agentic_event(sample, "reward_start_at")
                try:
                    sample.reward = await async_rm(self.args, sample, evaluation=self._evaluation)
                finally:
                    mark_sample_agentic_event(sample, "reward_end_at")

    def _add_scored_sessions(self, session_ids: Iterable[str]) -> None:
        previous_count = len(self._scored_session_ids)
        self._scored_session_ids.update(session_ids)
        if len(self._scored_session_ids) != previous_count:
            self._progress_callback()

    def _log_filtered_group(self) -> None:
        logger.info(format_agentic_status("Filtered 1 group"))
