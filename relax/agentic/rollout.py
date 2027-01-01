# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Resident agentic rollout control flow.

Prepare, Runtime, Reward, and Transfer own their domain state. The Pipeline
owns lifecycle tasks and expresses one rollout step as collect -> close check
-> lease -> wait.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from tqdm import tqdm

from relax.agentic import format_agentic_event, has_agentic_eval, overlaps_agentic_eval
from relax.agentic.pipeline import (
    GroupExport,
    GroupInput,
    RuntimeGroupError,
)
from relax.agentic.pipeline.prepare import PrepareDomain
from relax.agentic.pipeline.reward import RewardDomain
from relax.agentic.pipeline.runtime import (
    RuntimeDomain,
    RuntimeGroupStream,
    agentic_eval_concurrency_from_args,
    finish_before_cancellation,
    load_agentic_compiler_resources,
)
from relax.agentic.pipeline.transfer import TransferBatch, TransferDomain, _transfer_batch_to_data_system
from relax.agentic.profile import TRACE_KEY
from relax.agentic.stage_recorder import (
    STAGE_OVERSAMPLING,
    STAGE_SHUTDOWN,
    StageRecorder,
)
from relax.distributed.ray.rollout import _log_rollout_data, get_local_rollout_manager
from relax.distributed.replay_manager import replay_data_manager
from relax.distributed.replay_manager.producer import PendingSampleWrite
from relax.engine.rollout import on_policy_distillation as opd
from relax.engine.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput
from relax.engine.rollout.eval_overlap import eval_progress, wait_for_scheduled_eval
from relax.utils import tracing, tracking_utils
from relax.utils.agentic_obs import agentic_obs_enabled, collect_agentic_observations
from relax.utils.genrm_metrics import GenRMMetrics, collect_genrm_metrics
from relax.utils.logging_utils import get_logger
from relax.utils.metrics.metric_utils import compute_rollout_step, finalize_rollout_explicit_metric_values
from relax.utils.profile_utils import (
    dump_sglang_memory_snapshots,
    start_sglang_profile,
    stop_sglang_profile,
)
from relax.utils.tq.lifecycle import clear_training_partition, training_partition_steps
from relax.utils.tracing.decorators import trace_filter_function
from relax.utils.training.train_dump_utils import save_debug_rollout_data
from relax.utils.types import Sample
from relax.utils.utils import compute_dp_size


if TYPE_CHECKING:
    from argparse import Namespace

    from relax.utils.training.eval_config import EvalDatasetConfig


_RESIDENT_PIPELINE: AgenticResidentPipeline | None = None
_RESIDENT_ENTRY_LOCK = threading.Lock()
_EVAL_ENTRY_LOCK = threading.Lock()
_RESIDENT_ASYNC_LOCK = threading.Lock()
_RESIDENT_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_RESIDENT_ASYNC_THREAD: threading.Thread | None = None
_METADATA_METRIC_SKIP = {TRACE_KEY, "id", "index", "sample_index", "group_index", "start_rollout_id", "rollout_turns"}
logger = get_logger(__name__)
_IDLE_HEARTBEAT_INTERVAL_S = 30.0


@dataclass
class _StepContext:
    """References owned by one rollout step."""

    rollout_id: int
    final_backfill: bool
    output_groups: list[list[Sample]] = field(default_factory=list)
    # Each task owns its groups once it starts; until then the step owns them.
    tq_put_tasks: dict[asyncio.Task[None], list[GroupExport]] = field(default_factory=dict)
    tq_group_counts: dict[asyncio.Task[None], int] = field(default_factory=dict)
    progress: Any = None
    scored: int = 0
    prepared: int = 0
    observed_group_ids: set[str] = field(default_factory=set)
    event_seq: int = 0
    terminal_recorded: bool = False


@dataclass
class _GroupObservation:
    """Retain export refs only while their Runtime/Reward task is owned."""

    stream: RuntimeGroupStream
    terminal_drop_recorded: bool = False
    observed_rollout_id: int | None = None


async def _run_group(
    runtime_domain: RuntimeDomain,
    reward_domain: RewardDomain,
    stream: RuntimeGroupStream,
    opd_manager: opd.OpdManager | None = None,
    stage_recorder: StageRecorder | None = None,
    rollout_id: int = -1,
    observation: _GroupObservation | None = None,
) -> GroupExport | None:
    """Run one Group through Runtime and the configured Reward barrier.

    ``stage_recorder`` is the only place the two reward-side drops are visible
    per Sample: both return ``None`` for the whole Group, and the drop reason
    lives in the filter output rather than in any downstream state.

    ``rollout_id`` is the step that leased this Group, which under partial
    rollout is not always the step it dies in. It only picks the stage file;
    readers join on ``sample_export_id``.
    """

    def current_rollout_id() -> int:
        if observation is not None and observation.observed_rollout_id is not None:
            return observation.observed_rollout_id
        return rollout_id

    requires_complete_group = reward_domain.group_rm or reward_domain.custom_advantage_func is not None
    pre_filter = reward_domain.pre_reward_filter

    @asynccontextmanager
    async def observe_reward(samples: list[Sample]):
        current = current_rollout_id()
        with tracing.iteration_context(current):
            if stage_recorder is None:
                yield
                return
            async with stage_recorder.observe(
                samples,
                rollout_id=current,
                group_id=stream.group_id,
                stage="reward",
                operation="provided_reward" if all(s.reward is not None for s in samples) else "rm",
            ) as result:
                yield result

    @asynccontextmanager
    async def observe_filter(group: GroupExport, operation: str):
        current = current_rollout_id()
        with tracing.iteration_context(current):
            if stage_recorder is None:
                yield {}
                return
            async with stage_recorder.observe(
                group.samples,
                rollout_id=current,
                group_id=group.group_id,
                stage="filter",
                operation=operation,
            ) as result:
                yield result

    reward_observer = observe_reward if stage_recorder is not None or tracing.enabled() else None
    collect = asyncio.create_task(runtime_domain.collect_group(stream))
    handed_off = False
    try:
        if requires_complete_group or pre_filter is not None:
            group = await collect
        else:
            tasks = (
                collect,
                asyncio.create_task(reward_domain.score_sessions(stream, observe_reward=reward_observer)),
            )
            try:
                group, _ = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
                await finish_before_cancellation(
                    asyncio.gather(*tasks, return_exceptions=True), "agentic-group-reward-cleanup"
                )
        if group is None:
            reward_domain.discard_group_progress(stream)
            await runtime_domain.drop_group(stream)
            if stage_recorder is not None:
                if observation is not None:
                    observation.terminal_drop_recorded = True
                await stage_recorder.record_stream_dropped(
                    stream,
                    rollout_id=current_rollout_id(),
                    stage="execution",
                    reason_code="group_member_failed",
                    category="selection",
                    reason="another session in the group did not produce a usable export",
                )
            return None

        if pre_filter is not None:
            async with observe_filter(group, "pre_reward_filter") as result:
                keep, reason = await reward_domain.check_before_reward(group)
                if not keep:
                    result.update(
                        status="filtered",
                        reason=reason,
                        reason_code="pre_reward_filter_rejected",
                        category="selection",
                        is_terminal=True,
                    )
                    if observation is not None:
                        observation.terminal_drop_recorded = True
                    reward_domain.discard_group_progress(stream)
                    return None
            await reward_domain.score_sessions(stream, observe_reward=reward_observer)
        elif reward_domain.group_rm:
            await reward_domain.score_group(group, observe_reward=reward_observer)
        elif reward_domain.custom_advantage_func is not None and stage_recorder is not None:
            for sample in group.samples:
                if sample.reward is not None:
                    async with observe_reward([sample]):
                        pass
        reward_domain.observe_pre_filter_raw_reward(group)
        if reward_domain.custom_advantage_func is not None:
            async with observe_filter(group, "custom_advantage") as result:
                accepted = await reward_domain.apply_custom_advantage(group)
                if not accepted:
                    if observation is not None:
                        observation.terminal_drop_recorded = True
                    result.update(
                        status="filtered",
                        reason="custom_advantage_func returned None",
                        reason_code="custom_advantage_rejected",
                        category="selection",
                        is_terminal=True,
                    )
            if not accepted:
                reward_domain.discard_group_progress(stream)
                if observation is not None:
                    observation.terminal_drop_recorded = True
                return None
        if requires_complete_group:
            reward_domain.note_scored_sessions(stream)

        async with observe_filter(group, "dynamic_filter") as result:
            scored_group = reward_domain.finalize_group(group)
            if scored_group is None:
                if observation is not None:
                    observation.terminal_drop_recorded = True
                result.update(
                    status="filtered",
                    reason=reward_domain.last_filter_drop_reason,
                    reason_code="filter_rejected",
                    category="selection",
                    is_terminal=True,
                )
        if scored_group is None:
            reward_domain.discard_group_progress(stream)
            if observation is not None:
                observation.terminal_drop_recorded = True
            return None
        if opd_manager is not None:
            from relax.engine.rollout.sglang_rollout import _encode_multimodal_inputs

            await opd_manager.prefill(scored_group.samples, _encode_multimodal_inputs)
        handed_off = True
        return scored_group
    except BaseException as error:
        reward_domain.discard_group_progress(stream)
        await runtime_domain.drop_group(stream)
        if stage_recorder is not None and not isinstance(error, asyncio.CancelledError):
            if observation is not None:
                observation.terminal_drop_recorded = True
            await stage_recorder.record_stream_dropped(
                stream,
                rollout_id=current_rollout_id(),
                stage="execution",
                reason=f"{type(error).__name__}: {error}",
                reason_code="group_execution_failed",
                category="infra" if isinstance(error, RuntimeGroupError) else "execution",
            )
        raise
    finally:
        if not handed_off and collect.done() and not collect.cancelled() and collect.exception() is None:
            if (group := collect.result()) is not None:
                await replay_data_manager.discard_async(group.samples)


class AgenticResidentPipeline:
    """Resident coordinator of Domains, Group tasks, and finalized Group
    refs."""

    def __init__(
        self,
        args: Namespace,
        prepare_domain: PrepareDomain,
        runtime_domain: RuntimeDomain,
        reward_domain: RewardDomain,
        transfer_domain: TransferDomain,
        data_system_client: Any,
    ) -> None:
        self.args = args
        self.prepare_domain = prepare_domain
        self.runtime_domain = runtime_domain
        self.reward_domain = reward_domain
        self.transfer_domain = transfer_domain
        self._data_system_client = data_system_client
        self._opd_manager = opd.OpdManager(args) if opd.is_opd_enabled(args) else None
        # Resident tasks inherit this collector and can finish between steps.
        self._genrm_metrics = GenRMMetrics()

        self._changed = asyncio.Event()
        self.prepare_domain.set_progress_callback(self._changed.set)
        self.runtime_domain.set_progress_callback(self._changed.set)
        self.reward_domain.set_progress_callback(self._changed.set)
        self._active_group_tasks: list[asyncio.Task[GroupExport | None]] = []
        self._group_observations: dict[asyncio.Task[GroupExport | None], _GroupObservation] = {}
        self._finalized_groups: deque[GroupExport] = deque()
        self._active_step: _StepContext | None = None
        self._boundary_pause_reason: str | None = None
        self._refill_block_reason = "none"
        self._stage_recorder = StageRecorder(args)

    def snapshot(self) -> dict[str, object]:
        """Project debug state from owned refs without feeding it into
        control."""
        context = self._active_step
        warming, ready = self.prepare_domain.counts
        runtime_reward = len(self._active_group_tasks)
        finalized = len(self._finalized_groups)
        snapshot: dict[str, object] = {
            "active_rollout_id": context.rollout_id if context is not None else None,
            "warming_prepare_group_count": warming,
            "ready_prepare_group_count": ready,
            "prepare_group_count": warming + ready,
            "runtime_reward_group_count": runtime_reward,
            "finalized_group_count": finalized,
            "resident_group_count": self.runtime_domain.resident_group_count,
            "interrupted_runtime_group_count": len(self.runtime_domain.interrupted_group_ids),
        }
        if self._runtime_target is not None:
            snapshot.update(self._scheduler_snapshot())
        if self.runtime_domain.teacher_routing_enabled:
            snapshot["teacher_responses"] = self._opd_manager.response_stats.metrics()
        return snapshot

    @tracing.trace_iteration
    async def run_step(self, rollout_id: int) -> RolloutFnTrainOutput:
        """Generate one rollout step while resident Group refs may cross
        steps."""
        started_at = time.monotonic()
        await start_sglang_profile(self.args, rollout_id)
        profile_stopped = False
        step_progress_finished = False
        final_backfill = self.args.fully_async and rollout_id >= self.args.num_rollout
        context = _StepContext(
            rollout_id=rollout_id,
            # Regular rollout IDs are [0, num_rollout). Fully async uses the
            # following ID to drain physical debt without opening a partition.
            final_backfill=final_backfill,
        )
        self._active_step = context
        if self.runtime_domain.teacher_routing_enabled:
            self._opd_manager.response_stats.new_window()
        try:
            if collect_agentic_observations(self.args):
                context.observed_group_ids.update(group.group_id for group in self._finalized_groups)
                for item in self._group_observations.values():
                    context.observed_group_ids.add(item.stream.group_id)
                    item.observed_rollout_id = rollout_id
                await self._record_rollout(context)
            self.prepare_domain.open_step(
                prelaunch_next_step=self.args.agentic_prelaunch and rollout_id + 1 < self.args.num_rollout
            )
            with collect_genrm_metrics(self._genrm_metrics):
                output = await self._run_rollout_step(context)
            self._finish_step_progress(context)
            step_progress_finished = True

            samples = [sample for group in output.samples for sample in group]
            metrics = dict(output.metrics or {})
            if self._runtime_target is not None:
                metrics.update(self._scheduler_metrics())
            metrics.update(_aggregate_agentic_timing(samples))
            metrics.update(self.reward_domain.collect_metrics())
            metrics.update(self._genrm_metrics.metrics(reset=True))
            metrics.update(await self.runtime_domain.collect_first_request_metrics())
            metrics.update(self.runtime_domain.collect_infra_failure_metrics())
            metrics["rollout/groups_delivered"] = len(output.samples)
            if self.runtime_domain.teacher_routing_enabled:
                metrics.update(self._opd_manager.response_stats.metrics())
            if self.args.agentic_program_admission:
                metrics.update(await self.runtime_domain.collect_agentic_kv_metrics())
            for key, value in _collect_agentic_metadata_metrics(samples).items():
                metrics.setdefault(key, value)

            await stop_sglang_profile(self.args, rollout_id)
            profile_stopped = True
            rollout_time = time.monotonic() - started_at
            metrics["perf/rollout_time"] = rollout_time
            metrics["perf/rollout_accepted_samples"] = len(samples)
            if samples:
                last_sample = samples[-1]
                logger.info(
                    "Finish rollout: %s, label: %s, reward: %s",
                    [str(last_sample.prompt) + last_sample.response],
                    str(last_sample.label)[:100],
                    last_sample.reward,
                )
                _save_train_debug_rollout_data(self.args, rollout_id, samples)
            _log_rollout_data(
                rollout_id,
                self.args,
                samples,
                metrics,
                rollout_time,
            )
            if self.args.debug_rollout_only:
                if self._data_system_client is None:
                    raise RuntimeError("Agentic debug rollout cleanup requires a data system client.")
                partition_rollout_id = rollout_id - 1 if final_backfill else rollout_id
                await clear_training_partition(self._data_system_client, f"train_{partition_rollout_id}")
            output.metrics = metrics
            logger.info(
                format_agentic_event(
                    "ROLLOUT",
                    "accounting_end",
                    rollout=rollout_id,
                    groups=len(context.output_groups),
                    rows=len(samples),
                    debt=self.transfer_domain.total_debt,
                    resident_groups=self.runtime_domain.resident_group_count,
                    interrupted_groups=len(self.runtime_domain.interrupted_group_ids),
                )
            )
            context.terminal_recorded = True
            await self._record_rollout(context, status="completed", groups_finalized=True)
        except BaseException as error:
            if isinstance(error, Exception) and not step_progress_finished:
                self._report_aborted_step_recovery_metrics(rollout_id)
            if not context.terminal_recorded:
                context.terminal_recorded = True
                await self._record_rollout(
                    context,
                    status="cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
                    groups_finalized=True,
                    reason=str(error),
                )
            raise
        finally:
            if not step_progress_finished:
                self._finish_step_progress(context)
            if not profile_stopped:
                await stop_sglang_profile(self.args, rollout_id)
            # Dump the SGLang engines' memory snapshots once the requested
            # number of rollout steps has finished (no-op without
            # --record-memory-history); also lands on the failure path, where
            # the engine-side memory state is exactly what needs diagnosing.
            await dump_sglang_memory_snapshots(self.args, rollout_id)
        self._active_step = None
        return output

    def _report_aborted_step_recovery_metrics(self, rollout_id: int) -> None:
        """Flush failure counts when rollout exits before its normal metrics
        report."""
        try:
            metrics = self.runtime_domain.collect_infra_failure_metrics()
            if not metrics.get("agentic/recovery/infra_failed_groups"):
                return
            step = compute_rollout_step(self.args, rollout_id)
            metrics["rollout/step"] = step
            tracking_utils.log(self.args, metrics, step_key="rollout/step")
            tracking_utils.flush_metrics(self.args, step)
        except Exception:
            logger.exception("Failed to report recovery metrics for aborted rollout %s", rollout_id)

    async def _record_rollout(
        self,
        context: _StepContext,
        *,
        status: str = "start",
        groups_finalized: bool = False,
        reason: str | None = None,
    ) -> None:
        if status == "start" and context.event_seq > 0:
            return
        if self._stage_recorder.enabled:
            context.event_seq += 1
            await self._stage_recorder.record_rollout(
                context.rollout_id,
                group_ids=context.observed_group_ids,
                event_seq=context.event_seq,
                status=status,
                groups_finalized=groups_finalized,
                reason=reason,
            )

    def _finish_step_progress(self, context: _StepContext) -> None:
        if context.progress is not None:
            context.progress.close()
            context.progress = None
        self.reward_domain.finish_step_progress(sample for group in context.output_groups for sample in group)

    async def shutdown(self) -> None:
        """Permanently release all resident work and borrowed Runtime
        resources."""
        await finish_before_cancellation(self._shutdown(), "agentic-pipeline-shutdown")

    async def _run_rollout_step(self, context: _StepContext) -> RolloutFnTrainOutput:
        """Express rollout control as collect -> close -> lease -> fill ->
        wait."""
        self._boundary_pause_reason = None
        if not context.final_backfill:
            self.transfer_domain.open_partition(
                context.rollout_id,
                self.args.rollout_batch_size,
                accepts_surplus=self.args.use_dynamic_global_batch_size,
            )
        target_groups = self.transfer_domain.total_debt
        target_sessions = target_groups * self.args.n_samples_per_prompt
        logger.info(
            format_agentic_event(
                "ROLLOUT",
                "accounting_start",
                rollout=context.rollout_id,
                sessions=target_sessions,
                groups=target_groups,
                final_backfill=context.final_backfill,
            )
        )
        context.progress = tqdm(
            total=target_sessions,
            desc=f"Rollout {context.rollout_id} generation",
            unit="session",
        )
        context.scored = self.reward_domain.scored_session_count
        postfix = f"scored={context.scored}"
        if self.args.agentic_prelaunch:
            context.prepared = self.prepare_domain.ready_group_count
            postfix += f", prepared={context.prepared}"
        context.progress.set_postfix_str(postfix, refresh=True)
        await self.runtime_domain.resume_generation(context.rollout_id)

        while True:
            self._changed.clear()
            self._collect_step_progress(context)
            if self._step_can_close(context):
                self._refresh_progress(context)
                return await self._close_rollout_step(context)
            await self._lease_prepared_groups(context)
            self.prepare_domain.fill(self._runtime_group_gap(context))
            self._refresh_progress(context)
            wait_timeout = (
                1.0
                if self._runtime_target is not None and self._refill_block_reason == "weight_update"
                else _IDLE_HEARTBEAT_INTERVAL_S
            )
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                if wait_timeout != _IDLE_HEARTBEAT_INTERVAL_S:
                    continue
                logger.info(
                    format_agentic_event(
                        "ROLLOUT",
                        "idle_heartbeat",
                        rollout=context.rollout_id,
                        debt=self.transfer_domain.total_debt,
                        state=self.snapshot(),
                    )
                )

    def _collect_step_progress(self, context: _StepContext) -> None:
        """Move completed Prepare, Group, and finalized refs forward."""
        for task in tuple(context.tq_put_tasks):
            if task.done():
                task.result()
                del context.tq_put_tasks[task]
                context.tq_group_counts.pop(task, None)
        self.prepare_domain.collect()

        self._collect_finalized_groups()
        while self._finalized_groups and self.transfer_domain.total_debt > 0:
            group = self._finalized_groups.popleft()
            if not context.output_groups:
                sample = group.samples[0]
                logger.info(
                    "First rollout sample: %s, label: %s, reward: %s",
                    [str(sample.prompt) + sample.response],
                    str(sample.label)[:100],
                    sample.reward,
                )
            context.output_groups.append(group.samples)
            self.transfer_domain.accept(group)
        for batch in self.transfer_domain.detach_ready_batches():
            self._submit_tq_batch(context, batch)

    def _refresh_progress(self, context: _StepContext) -> None:
        progress = context.progress
        if progress is None:
            return
        group_size = self.args.n_samples_per_prompt
        completed_groups = len(context.output_groups) + len(self._finalized_groups)
        completed_sessions = completed_groups * group_size
        visible_sessions = min(completed_sessions, progress.total)
        scored = self.reward_domain.scored_session_count
        prepared = self.prepare_domain.ready_group_count if self.args.agentic_prelaunch else 0
        if visible_sessions == progress.n and scored == context.scored and prepared == context.prepared:
            return
        progress_delta = visible_sessions - progress.n
        context.scored = scored
        context.prepared = prepared
        postfix = f"scored={scored}"
        if self.args.agentic_prelaunch:
            postfix += f", prepared={prepared}"
        progress.set_postfix_str(postfix, refresh=False)
        if progress_delta > 0:
            progress.update(progress_delta)
        else:
            progress.refresh()

    def _submit_tq_batch(self, context: _StepContext, batch: TransferBatch) -> None:
        """Create one TQ transfer call owned by the active step."""
        partition_id, groups, is_last = batch
        if collect_agentic_observations(self.args):
            context.observed_group_ids.update(group.group_id for group in groups)
        pending_groups = list(groups)
        # EOS must not overtake an earlier write that is still converting or
        # recording metadata and has not allocated its rows in TQ yet.
        prior_put_tasks = tuple(context.tq_put_tasks) if is_last else ()

        async def transfer() -> None:
            if prior_put_tasks:
                await asyncio.gather(*prior_put_tasks)
            pending_groups.clear()
            await self._transfer_and_record(context, partition_id, groups, is_last)

        task = asyncio.create_task(transfer(), name=f"agentic-transfer:train_{partition_id}:{len(groups)}-groups")
        context.tq_put_tasks[task] = pending_groups
        context.tq_group_counts[task] = len(groups)
        task.add_done_callback(lambda _: self._changed.set())

    async def _transfer_and_record(
        self,
        context: _StepContext,
        partition_id: int,
        groups: tuple[GroupExport, ...],
        is_last: bool,
    ) -> None:
        """Cross the TQ boundary, then record the samples that made it.

        The completed boundary is emitted only after ``async_put`` returns: a
        failed or cancelled write must not leave a ``queued_for_train`` line
        claiming the samples reached training. It is filed under the driver
        step rather than ``partition_id`` because the transfer domain keeps a
        previous and a current partition open, so one step can write into two
        of them.
        """
        samples = [sample for group in groups for sample in group.samples]
        handoff = PendingSampleWrite(replay_data_manager, samples)

        try:
            await self._stage_recorder.begin_samples(
                samples,
                rollout_id=context.rollout_id,
                partition_id=partition_id,
                stage="transfer",
                transfer_batch_id=uuid.uuid4().hex,
                group_ids={s.sample_export_id: g.group_id for g in groups for s in g.samples},
            )
            if self._stage_recorder.enabled:
                await self._record_rollout(context)
            await _transfer_batch_to_data_system(
                args=self.args,
                batch_samples=[group.samples for group in groups],
                partition_id=partition_id,
                data_system_client=self._data_system_client,
                is_last=is_last,
                on_put_started=handoff.mark_started,
            )
        except BaseException as error:
            await handoff.discard_if_unsent(error)
            if handoff.started:
                event = self._stage_recorder.record_transfer_unknown(
                    groups,
                    rollout_id=context.rollout_id,
                    partition_id=partition_id,
                    reason=f"{type(error).__name__}: {error}",
                    cancelled=isinstance(error, asyncio.CancelledError),
                )
            else:
                event = self._stage_recorder.record_groups_dropped(
                    groups,
                    rollout_id=context.rollout_id,
                    stage="transfer",
                    reason=f"{type(error).__name__}: {error}",
                    category="infra",
                    reason_code="transfer_not_submitted",
                    status="cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
                )
            await event
            raise
        if not self._stage_recorder.enabled:
            return
        await self._stage_recorder.record_queued(
            [sample for group in groups for sample in group.samples],
            rollout_id=context.rollout_id,
            partition_id=partition_id,
            group_ids={sample.sample_export_id: group.group_id for group in groups for sample in group.samples},
        )

    async def _await_tq_puts(self, context: _StepContext) -> None:
        """Cross the TQ durability barrier for batches owned by this step."""
        if context.tq_put_tasks:
            await asyncio.gather(*context.tq_put_tasks)
            context.tq_put_tasks.clear()
            context.tq_group_counts.clear()

    def _collect_finalized_groups(self) -> None:
        """Move completed Group task results into the finalized FIFO."""
        for task in tuple(self._active_group_tasks):
            if not task.done():
                continue
            outcome = task.result()
            self._active_group_tasks.remove(task)
            self._group_observations.pop(task, None)
            if outcome is not None:
                self._finalized_groups.append(outcome)

    def _step_can_close(self, context: _StepContext) -> bool:
        """Read close eligibility from physical debt and resident Group
        refs."""
        debt = self.transfer_domain.total_debt
        if debt == 0:
            return True

        # During an Actor weight update, fully async may carry debt when the
        # same number of resident Groups is confirmed interrupted. Debt from
        # the older partition must finish first: only two physical partitions
        # can be active, so carrying it again would make the next open fail.
        # Zero staleness blocks the next rollout until training consumes this
        # partition, so it cannot leave debt for that next rollout to fill.
        if (
            self.args.fully_async
            and self.args.max_staleness > 0
            and not context.final_backfill
            and not wait_for_scheduled_eval(self.args, context.rollout_id)
        ):
            return (
                get_local_rollout_manager().training_weight_updating
                and self.transfer_domain.previous_debt == 0
                and debt <= len(self.runtime_domain.interrupted_group_ids)
            )
        return False

    async def _close_rollout_step(self, context: _StepContext) -> RolloutFnTrainOutput:
        """Seal one step, await its TQ tasks, and apply resident-tail
        policy."""
        self.prepare_domain.close_step()
        dynamic_close = self.args.use_dynamic_global_batch_size
        # Normal partitions are already sealed, so their partial batch can be
        # flushed now. A dynamic current partition stays unsealed until its
        # aligned surplus is known.
        if not dynamic_close:
            for batch in self.transfer_domain.flush_batches():
                self._submit_tq_batch(context, batch)
        # Dynamic close has two durability barriers: base writes, then pause,
        # completed aligned surplus, seal, and the remaining writes.
        await self._await_tq_puts(context)
        self.transfer_domain.release_finished_partitions()

        keep_generation_open = await self._continue_generation_after_batch(context)
        if not keep_generation_open:
            await finish_before_cancellation(
                self.runtime_domain.pause_generation(),
                "agentic-generation-pause",
            )
        retain_resident_tail = not context.final_backfill and (self.args.partial_rollout or self.args.fully_async)
        final_steady_drain = (
            self._runtime_target is not None
            and self._final_generation_step(context)
            and self.transfer_domain.total_debt == 0
        )
        if final_steady_drain:
            retain_resident_tail = False
        retain_prepared = (
            self.args.agentic_prelaunch
            and not context.final_backfill
            and context.rollout_id + 1 < self.args.num_rollout
        )
        if not retain_resident_tail:
            if final_steady_drain:
                await self.prepare_domain.shutdown()
            elif not retain_prepared:
                await self.prepare_domain.discard_step()
            await finish_before_cancellation(
                self._cancel_active_group_tasks(
                    rollout_id=context.rollout_id,
                    stage=STAGE_OVERSAMPLING,
                    reason="step closed with partition debt already met",
                ),
                "agentic-groups-discard",
            )
        elif dynamic_close:
            # Generation is now paused. Harvest Group tasks already complete,
            # append their aligned FIFO prefix, seal the partition, and wait for
            # its remaining TQ batches. Reward-inflight Groups stay resident.
            await self._seal_dynamic_partition(context)

        if retain_resident_tail and not self.args.fully_async and context.rollout_id + 1 >= self.args.num_rollout:
            # The final partial step has no next lease for prepared work. Its
            # Runtime tail is still owned until the normal pipeline shutdown.
            await self.prepare_domain.discard_step()

        if keep_generation_open:
            # Completed surplus belongs to the following partition. Refill only
            # within the bounded downstream budget; never submit it twice.
            self._collect_finalized_groups()
            await self._lease_prepared_groups(context)
            self.prepare_domain.fill(self._runtime_group_gap(context))
        await self.runtime_domain.trim_memory()
        return RolloutFnTrainOutput(
            samples=context.output_groups,
            metrics={},
            partition_complete=(self.transfer_domain.total_debt == 0) if self.args.fully_async else None,
        )

    async def _seal_dynamic_partition(self, context: _StepContext) -> None:
        """Seal with the DP-aligned FIFO prefix of completed Group tasks."""
        self._collect_finalized_groups()

        data_parallel_size = compute_dp_size(self.args)
        target_groups = self.args.rollout_batch_size
        candidate_count = target_groups + len(self._finalized_groups)
        aligned_count = candidate_count - candidate_count % data_parallel_size
        surplus = ()
        if aligned_count > target_groups:
            surplus = tuple(self._finalized_groups.popleft() for _ in range(aligned_count - target_groups))
        if context.progress is not None:
            context.progress.total += len(surplus) * self.args.n_samples_per_prompt
        context.output_groups.extend(group.samples for group in surplus)
        self._refresh_progress(context)
        for batch in self.transfer_domain.finish_current_partition(surplus):
            self._submit_tq_batch(context, batch)
        await self._await_tq_puts(context)
        self.transfer_domain.release_finished_partitions()

    async def _lease_prepared_groups(self, context: _StepContext) -> None:
        """Open generation for the ready FIFO prefix visible at this check.

        Each ready task owns a fully registered Group. Leasing opens ready
        members' generation gates; siblings may reach their first IR later.
        """
        for stream, teacher_id, response_keys in self.prepare_domain.take_ready(self._runtime_group_gap(context)):
            for key in response_keys:
                self._opd_manager.response_stats.admit(key, cast("str", teacher_id))
            await self.runtime_domain.lease_group(stream, context.rollout_id)
            observation = (
                _GroupObservation(stream, observed_rollout_id=context.rollout_id)
                if collect_agentic_observations(self.args)
                else None
            )
            group_task = asyncio.create_task(
                _run_group(
                    self.runtime_domain,
                    self.reward_domain,
                    stream,
                    self._opd_manager,
                    stage_recorder=self._stage_recorder if self._stage_recorder.enabled else None,
                    rollout_id=context.rollout_id,
                    observation=observation,
                ),
                name=f"agentic-group:{stream.group_id}",
            )
            # A task cancelled before its coroutine starts still has to release its response counts.
            group_task.add_done_callback(lambda _task, keys=response_keys: self._finish_group(keys))
            self._active_group_tasks.append(group_task)
            if observation is not None:
                self._group_observations[group_task] = observation
                context.observed_group_ids.add(stream.group_id)
        await self._record_rollout(context)

    def _finish_group(self, response_keys: tuple[int | str, ...]) -> None:
        for key in response_keys:
            self._opd_manager.response_stats.finish(key)
        self._changed.set()

    def _runtime_group_gap(self, context: _StepContext) -> int:
        if self._runtime_target is not None:
            gap, self._refill_block_reason = self._steady_refill_decision(context)
            return gap
        oversample_groups = 0
        if not context.final_backfill:
            oversample_groups = self.args.over_sampling_batch_size - self.args.rollout_batch_size
        return (
            self.transfer_domain.total_debt
            + oversample_groups
            - len(self._active_group_tasks)
            - len(self._finalized_groups)
        )

    @property
    def _runtime_target(self) -> int | None:
        return self.args.agentic_runtime_groups

    def _final_generation_step(self, context: _StepContext) -> bool:
        return context.final_backfill or context.rollout_id + 1 >= self.args.num_rollout

    def _steady_refill_decision(self, context: _StepContext) -> tuple[int, str]:
        target = self._runtime_target
        assert target is not None
        if self._boundary_pause_reason is not None:
            return 0, self._boundary_pause_reason
        if get_local_rollout_manager().training_weight_updating:
            return 0, "weight_update"
        if self._final_generation_step(context):
            # Final work repays physical debt only, including Reward tasks whose
            # original Runtime groups already finished.
            gap = self.transfer_domain.total_debt - len(self._active_group_tasks) - len(self._finalized_groups)
            runtime_gap = max(0, target - self.runtime_domain.runtime_group_count)
            return min(max(0, gap), runtime_gap), "final_drain"
        transferring = self._transferring_group_count(context)
        if transferring and self.transfer_domain.total_debt == 0:
            return 0, "transfer_backpressure"
        # Reserve bounded export slots for every admitted group. Slow Reward or
        # TQ may reduce actual Runtime occupancy, but cannot grow an unbounded
        # completion queue. This is separate from the resident Prepare limit.
        export_slots = (
            target
            + self.args.rollout_batch_size
            - (
                len(self._active_group_tasks)
                + len(self._finalized_groups)
                + transferring
                + len(self.transfer_domain.pending_groups())
            )
        )
        if export_slots <= 0:
            return 0, "transfer_backpressure" if transferring else "completion_backpressure"
        gap = min(max(0, target - self.runtime_domain.runtime_group_count), export_slots)
        if gap == 0:
            return 0, "target_reached"
        warming, ready = self.prepare_domain.counts
        if ready:
            return gap, "none"
        if self.runtime_domain.resident_group_count >= self.runtime_domain.concurrency:
            return gap, "resident_capacity"
        return gap, "prepare_warming" if warming else "prepare_not_ready"

    async def _continue_generation_after_batch(self, context: _StepContext) -> bool:
        """Keep ordinary boundaries open without bypassing the producer
        fence."""
        if self._runtime_target is None:
            return False
        if self.args.offload_rollout:
            self._boundary_pause_reason = "offload"
        elif self._final_generation_step(context):
            self._boundary_pause_reason = "final_drain"
        elif wait_for_scheduled_eval(self.args, context.rollout_id):
            self._boundary_pause_reason = "eval"
        elif get_local_rollout_manager().training_weight_updating or self.transfer_domain.total_debt:
            self._boundary_pause_reason = "weight_update"
        else:
            # Use the same physical-partition criterion as Rollout._async_run.
            # Between batches this producer cannot add another partition, and
            # the Actor can only remove old ones, so admission cannot get worse.
            steps = training_partition_steps(await self._data_system_client.async_get_partition_list())
            if steps and context.rollout_id + 1 - min(steps) > self.args.max_staleness:
                self._boundary_pause_reason = "staleness"
            elif get_local_rollout_manager().training_weight_updating:
                self._boundary_pause_reason = "weight_update"
            else:
                return True
        self._refill_block_reason = self._boundary_pause_reason
        return False

    @staticmethod
    def _transferring_group_count(context: _StepContext) -> int:
        return sum(count for task, count in context.tq_group_counts.items() if not task.done())

    def _scheduler_snapshot(self) -> dict[str, object]:
        runtime = self.runtime_domain.runtime_group_count
        warming, ready = self.prepare_domain.counts
        finished = sum(task.done() for task in self._active_group_tasks)
        complete = sum(
            task.done() and not task.cancelled() and task.exception() is None and task.result() is not None
            for task in self._active_group_tasks
        )
        context = self._active_step
        reason = self._steady_refill_decision(context)[1] if context is not None else self._refill_block_reason
        return {
            "runtime_group_count": runtime,
            "runtime_group_target": self._runtime_target,
            "prepare_group_limit": self.args.agentic_prepare_groups,
            "reward_inflight_group_count": max(0, len(self._active_group_tasks) - finished - runtime),
            "completed_buffer_group_count": len(self._finalized_groups) + complete,
            "completion_capacity_groups": self._runtime_target + self.args.rollout_batch_size,
            "transfer_pending_group_count": len(self.transfer_domain.pending_groups()),
            "resident_group_limit": self.runtime_domain.concurrency,
            "refill_blocked_reason": reason,
            "transferring_group_count": self._transferring_group_count(context) if context is not None else 0,
            "warming_prepare_group_count": warming,
            "ready_prepare_group_count": ready,
        }

    def _scheduler_metrics(self) -> dict[str, float]:
        snapshot = self._scheduler_snapshot()
        reason = snapshot.pop("refill_blocked_reason")
        result = {f"agentic/scheduler/{key}": float(value) for key, value in snapshot.items()}
        for candidate in (
            "weight_update",
            "staleness",
            "transfer_backpressure",
            "completion_backpressure",
            "resident_capacity",
            "prepare_warming",
            "prepare_not_ready",
            "target_reached",
            "final_drain",
        ):
            result[f"agentic/scheduler/refill_blocked/{candidate}"] = float(reason == candidate)
        return result

    async def _shutdown(self) -> None:
        """Cancel and join active-step TQ writes, then release every owner."""
        # Preserve accepted but not yet detached groups until their producers
        # have stopped; the cancellation helper records all successful results.
        self._finalized_groups.extend(self.transfer_domain.pending_groups())
        first_error: BaseException | None = None
        tq_put_tasks = self._active_step.tq_put_tasks if self._active_step is not None else {}
        tasks = tuple(tq_put_tasks)
        for task in tasks:
            task.cancel()
        for outcome in await asyncio.gather(*tasks, return_exceptions=True):
            if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                first_error = outcome
                break
        for task in tasks:
            self._finalized_groups.extend(tq_put_tasks.pop(task, []))
        if self._active_step is not None:
            self._active_step.tq_group_counts.clear()

        self.transfer_domain.clear()
        for cleanup in (
            self.prepare_domain.shutdown,
            self._cancel_active_group_tasks,
            self.runtime_domain.shutdown,
        ):
            try:
                await cleanup()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        await self._stage_recorder.aclose()
        if first_error is not None:
            raise first_error

    async def _cancel_active_group_tasks(
        self,
        *,
        rollout_id: int | None = None,
        stage: str = STAGE_SHUTDOWN,
        reason: str = "pipeline shut down before the samples were written",
    ) -> None:
        """Drop resident Runtime/Reward tasks when the mode cannot retain
        them."""
        tasks = tuple(self._active_group_tasks)
        self._active_group_tasks.clear()
        for task in tasks:
            observation = self._group_observations.get(task)
            if observation is not None:
                observation.stream.stop_reason = (stage, "selection", reason)
            task.cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        observations = [self._group_observations.pop(task, None) for task in tasks]
        # A task can finish during the TQ/pause barriers or even while handling
        # cancellation. Join every producer before snapshotting terminal groups.
        self._finalized_groups.extend(outcome for outcome in outcomes if isinstance(outcome, GroupExport))
        groups = tuple(self._finalized_groups)
        self._finalized_groups.clear()
        await replay_data_manager.discard_async([sample for group in groups for sample in group.samples])
        if rollout_id is None:
            rollout_id = self._active_step.rollout_id if self._active_step is not None else -1
        if self._stage_recorder.enabled:
            await self._stage_recorder.record_groups_dropped(groups, rollout_id=rollout_id, stage=stage, reason=reason)
            for outcome, observation in zip(outcomes, observations, strict=True):
                if (
                    isinstance(outcome, BaseException)
                    and observation is not None
                    and not observation.terminal_drop_recorded
                ):
                    await self._stage_recorder.record_stream_dropped(
                        observation.stream, rollout_id=rollout_id, stage=stage, reason=reason
                    )
        for outcome in outcomes:
            if isinstance(outcome, BaseException) and not isinstance(outcome, asyncio.CancelledError):
                raise outcome


async def _init_agentic_resident_pipeline_async(
    args: Namespace,
    data_source: Any,
    data_system_client: Any,
) -> None:
    """Build the Pipeline owned by one RolloutManager.

    RolloutManager calls this exactly once per resident lifecycle. Reward owns
    RM/custom loading; the composition root binds the stable metrics-aware
    filter.
    """
    global _RESIDENT_PIPELINE
    filter_path = args.dynamic_sampling_filter_path
    if filter_path is None:
        group_filter = None
    else:
        from relax.utils.utils import load_function

        filter_function = trace_filter_function(load_function(filter_path))

        def group_filter(samples: list[Sample]) -> Any:
            return filter_function(args, samples)

    runtime_domain = None
    try:
        reward_domain = RewardDomain(args, "train", group_filter)
        transfer_domain = TransferDomain(args=args)
        concurrency = args.agentic_concurrency
        runtime_domain = await RuntimeDomain.connect(args, "train", concurrency)
        prepare_domain = PrepareDomain(
            "train",
            data_source,
            runtime_domain,
        )
        pipeline = AgenticResidentPipeline(
            args=args,
            prepare_domain=prepare_domain,
            runtime_domain=runtime_domain,
            reward_domain=reward_domain,
            transfer_domain=transfer_domain,
            data_system_client=data_system_client,
        )
        _RESIDENT_PIPELINE = pipeline
    except BaseException:
        if runtime_domain is not None:
            await runtime_domain.shutdown()
        raise


async def _shutdown_agentic_resident_pipeline_async() -> None:
    """Release one initialized RolloutManager-local resident Pipeline."""
    global _RESIDENT_PIPELINE
    pipeline = _RESIDENT_PIPELINE
    _RESIDENT_PIPELINE = None
    if pipeline is not None:
        await pipeline.shutdown()


async def _eval_groups(
    eval_id: int,
    scope_id: str,
    groups: tuple[tuple[Sample, ...], ...],
    runtime_domain: RuntimeDomain,
    reward_domain: RewardDomain,
    progress: Any,
    stage_recorder: StageRecorder | None = None,
    observed_group_ids: set[str] | None = None,
) -> tuple[GroupExport, ...]:
    """Evaluate finite source Groups through the shared Runtime/Reward core."""
    if not groups:
        return ()

    async def run_eval_group(group_input: GroupInput) -> GroupExport | None:
        stream = await runtime_domain.prepare_group(group_input)
        if stream is None:
            return None
        await runtime_domain.lease_group(stream, eval_id)
        observation = _GroupObservation(stream)
        try:
            group = await _run_group(
                runtime_domain,
                reward_domain,
                stream,
                stage_recorder=stage_recorder,
                rollout_id=eval_id,
                observation=observation,
            )
            if group is not None and stage_recorder is not None:
                if observation is not None:
                    observation.terminal_drop_recorded = True
                await stage_recorder.record_evaluated(group, rollout_id=eval_id)
            return group
        except asyncio.CancelledError:
            if stage_recorder is not None and not observation.terminal_drop_recorded:
                await stage_recorder.record_stream_dropped(
                    stream, rollout_id=eval_id, stage="shutdown", reason="eval was cancelled"
                )
            raise

    sample_groups = groups if reward_domain.group_rm else tuple((sample,) for group in groups for sample in group)
    group_inputs = tuple(
        GroupInput(f"{scope_id}:prepare_group_{sequence}", list(sample_group))
        for sequence, sample_group in enumerate(sample_groups)
    )
    if observed_group_ids is not None:
        observed_group_ids.update(group.group_id for group in group_inputs)
    group_tasks = tuple(
        asyncio.create_task(
            run_eval_group(group_input),
            name=f"agentic-eval-group:{group_input.group_id}",
        )
        for group_input in group_inputs
    )
    first_sample_logged = False

    async def shutdown_eval() -> None:
        for task in group_tasks:
            task.cancel()
        await asyncio.gather(*group_tasks, return_exceptions=True)

    def note_completed(task: asyncio.Task[GroupExport | None], sample_count: int) -> None:
        nonlocal first_sample_logged
        if task.cancelled() or task.exception() is not None:
            return
        progress.update(sample_count)
        if admission := eval_progress.get():
            admission.advance(sample_count)
        group = task.result()
        if not first_sample_logged and group is not None and group.samples:
            sample = group.samples[0]
            logger.info(
                "eval_rollout_single_dataset example data: %s reward=%s",
                [str(sample.prompt) + sample.response],
                sample.reward,
            )
            first_sample_logged = True

    for task, sample_group in zip(group_tasks, sample_groups, strict=True):
        task.add_done_callback(lambda completed, count=len(sample_group): note_completed(completed, count))
    try:
        outcomes = await asyncio.gather(*group_tasks)
        return tuple(outcome for outcome in outcomes if outcome is not None)
    finally:
        await finish_before_cancellation(
            shutdown_eval(),
            "agentic-eval-shutdown",
        )


def _agentic_eval_runtime_concurrency(args: Namespace, eval_group_size: int) -> int:
    """Translate logical Eval Group concurrency into Runtime permits."""
    eval_group_concurrency = agentic_eval_concurrency_from_args(args, eval_group_size)
    return eval_group_concurrency if args.group_rm else eval_group_concurrency * eval_group_size


def _run_on_resident_async_loop(coro):
    """Synchronously submit work to the RolloutManager-local resident loop.

    The rollout function is synchronous, while the Pipeline owns asyncio tasks
    that may outlive one step. The dedicated thread keeps their event loop
    alive between calls instead of recreating it with asyncio.run().
    """
    global _RESIDENT_ASYNC_LOOP, _RESIDENT_ASYNC_THREAD
    with _RESIDENT_ASYNC_LOCK:
        loop = _RESIDENT_ASYNC_LOOP
        if loop is None or loop.is_closed():
            loop = asyncio.new_event_loop()

            def run_loop() -> None:
                asyncio.set_event_loop(loop)
                loop.run_forever()

            thread = threading.Thread(
                target=run_loop,
                name="agentic-resident-loop",
                daemon=True,
            )
            thread.start()
            _RESIDENT_ASYNC_LOOP = loop
            _RESIDENT_ASYNC_THREAD = thread
        elif threading.current_thread() is _RESIDENT_ASYNC_THREAD:
            raise RuntimeError("Agentic resident loop cannot synchronously wait on itself.")
    # Preserve the synchronous rollout contract while the coroutine runs on
    # the long-lived Pipeline loop.
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


def _shutdown_resident_async_loop() -> None:
    global _RESIDENT_ASYNC_LOOP, _RESIDENT_ASYNC_THREAD
    with _RESIDENT_ASYNC_LOCK:
        loop = _RESIDENT_ASYNC_LOOP
        thread = _RESIDENT_ASYNC_THREAD
        _RESIDENT_ASYNC_LOOP = None
        _RESIDENT_ASYNC_THREAD = None
    if loop is None:
        return
    if not loop.is_closed():
        loop.call_soon_threadsafe(loop.stop)
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=5)
    if not loop.is_closed() and (thread is None or thread is not threading.current_thread()):
        loop.close()


def get_agentic_resident_pipeline() -> AgenticResidentPipeline:
    pipeline = _RESIDENT_PIPELINE
    if pipeline is None:
        raise RuntimeError(
            "Agentic resident pipeline has not been initialized. "
            "Call init_agentic_resident_pipeline before generate_rollout."
        )
    return pipeline


def init_agentic_resident_pipeline(args, data_source, data_system_client) -> None:
    """Preserve the synchronous RolloutManager composition boundary."""
    with _RESIDENT_ENTRY_LOCK:
        if _RESIDENT_PIPELINE is not None:
            return
        try:
            _run_on_resident_async_loop(
                _init_agentic_resident_pipeline_async(
                    args=args,
                    data_source=data_source,
                    data_system_client=data_system_client,
                )
            )
        except BaseException:
            with _EVAL_ENTRY_LOCK:
                _shutdown_resident_async_loop()
            raise


def shutdown_agentic_resident_pipeline() -> None:
    """Idempotently release the resident Pipeline and its event loop."""
    with _RESIDENT_ENTRY_LOCK, _EVAL_ENTRY_LOCK:
        try:
            _run_on_resident_async_loop(_shutdown_agentic_resident_pipeline_async())
        finally:
            _shutdown_resident_async_loop()


def bind_agentic_router(router_ip: str, router_port: int) -> None:
    """Publish the ready router on the resident Pipeline's event loop."""
    _run_on_resident_async_loop(get_agentic_resident_pipeline().runtime_domain.bind_router(router_ip, router_port))


def bind_agentic_lora_runtime(handle: Any) -> None:
    _run_on_resident_async_loop(get_agentic_resident_pipeline().runtime_domain.bind_lora_runtime(handle))


def _aggregate_agentic_timing(samples: list[Sample]) -> dict[str, float]:
    turns_by_sample = [sample.metadata[TRACE_KEY]["turns"] for sample in samples]
    if not turns_by_sample:
        return {}

    phase_values = {"generate": [sum(turn["generation_elapsed_s"] for turn in turns) for turns in turns_by_sample]}
    for event_key, phase in (
        ("process_vision_info_elapsed_s", "process_vision_info"),
        ("processor_elapsed_s", "image_processor"),
        ("media_encode_elapsed_s", "mm_encode"),
    ):
        sample_totals = []
        for turns in turns_by_sample:
            observed = [turn["events"][event_key] for turn in turns if event_key in turn["events"]]
            if observed:
                sample_totals.append(sum(observed))
        if sample_totals:
            phase_values[phase] = sample_totals

    return {
        f"perf_detail/rollout/{phase}_time/{statistic}": value
        for phase, values in phase_values.items()
        for statistic, value in (("mean", sum(values) / len(values)), ("max", max(values)))
    }


def _collect_agentic_metadata_metrics(samples: list[Sample]) -> dict[str, float]:
    metric_values: dict[str, list[float]] = {}
    outcome_sessions: set[str] = set()
    for sample in samples:
        for key, value in sample.metadata.items():
            if (
                isinstance(key, str)
                and key
                and not key.startswith("_")
                and key not in _METADATA_METRIC_SKIP
                and isinstance(value, (int, float))
            ):
                # Session outcomes are shared by all of its exported contexts.
                # Other metadata keeps its existing per-export aggregation.
                if key == "outcome_reward" and sample.session_id is not None:
                    if sample.session_id in outcome_sessions:
                        continue
                    outcome_sessions.add(sample.session_id)
                metric_values.setdefault(key, []).append(float(value))
    return finalize_rollout_explicit_metric_values(metric_values)


def _save_train_debug_rollout_data(
    args,
    rollout_id: int,
    samples: list[Sample],
) -> None:
    if args.save_debug_rollout_data is None:
        return
    resources = load_agentic_compiler_resources(args)
    try:
        save_debug_rollout_data(
            args,
            samples,
            rollout_id=rollout_id,
            evaluation=False,
            tokenizer=resources.tokenizer,
        )
    finally:
        resources.shutdown()


def _eval_sampling_params(args, dataset_cfg: EvalDatasetConfig, *, sample_idx: int) -> dict[str, Any]:
    params = {
        "temperature": dataset_cfg.temperature,
        "top_p": dataset_cfg.top_p,
        "top_k": dataset_cfg.top_k,
        "max_new_tokens": dataset_cfg.max_response_len,
        "stop": args.rollout_stop,
        "stop_token_ids": args.rollout_stop_token_ids,
        "skip_special_tokens": args.rollout_skip_special_tokens,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }
    if args.sglang_enable_deterministic_inference:
        params["sampling_seed"] = args.rollout_seed + sample_idx
    return params


def _build_eval_samples(
    args,
    dataset_cfg: EvalDatasetConfig,
) -> list[Sample]:
    from relax.utils.data.data import Dataset
    from relax.utils.misc import load_function

    resources = load_agentic_compiler_resources(args)
    try:
        custom_prompt_path = args.custom_prompt_path
        custom_prompt_func = load_function(custom_prompt_path) if custom_prompt_path else None
        dataset = Dataset(
            path=dataset_cfg.path,
            tokenizer=resources.tokenizer,
            processor=resources.processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=args.multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
            use_audio_in_video=args.use_audio_in_video,
            system_prompt=args.system_prompt,
            custom_prompt_func=custom_prompt_func,
            record_source=agentic_obs_enabled(args),
            source_split="eval",
        )
        samples = []
        sample_index = 0
        for group_index, prompt_sample in enumerate(dataset.samples):
            for sample_idx in range(dataset_cfg.n_samples_per_eval_prompt):
                sample = copy.deepcopy(prompt_sample)
                sample.index = sample_index
                sample.group_index = group_index
                sample.metadata = dataset_cfg.inject_metadata(sample.metadata)
                sample.sampling_params = _eval_sampling_params(
                    args,
                    dataset_cfg,
                    sample_idx=sample_idx,
                )
                samples.append(sample)
                sample_index += 1
        return samples
    finally:
        resources.shutdown()


async def eval_rollout(args, rollout_id: int) -> RolloutFnEvalOutput:
    recorder = StageRecorder(args, rollout_mode="eval")
    group_ids: set[str] = set()
    try:
        await recorder.record_rollout(rollout_id, group_ids=(), event_seq=1)
        result = await _eval_rollout(args, rollout_id, recorder, group_ids)
    except BaseException as error:
        await recorder.record_rollout(
            rollout_id,
            group_ids=group_ids,
            event_seq=2,
            groups_finalized=True,
            status="cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
            reason=str(error),
        )
        raise
    else:
        await recorder.record_rollout(
            rollout_id,
            group_ids=group_ids,
            event_seq=2,
            groups_finalized=True,
            status="completed",
        )
        return result
    finally:
        await recorder.aclose()


async def _eval_rollout(
    args: Namespace,
    rollout_id: int,
    stage_recorder: StageRecorder,
    group_ids: set[str],
) -> RolloutFnEvalOutput:
    results = {}
    eval_metrics = {}
    reward_key = args.eval_reward_key or args.reward_key
    # Agentic datasets run sequentially. Only fractional admission needs
    # all post-filter sample counts before the first group completes.
    prepared = {}
    if admission := eval_progress.get():
        for index, cfg in enumerate(args.eval_datasets):
            prepared[index] = await asyncio.to_thread(_build_eval_samples, args, cfg)
            admission.register(len(prepared[index]))
    for dataset_index, dataset_cfg in enumerate(args.eval_datasets):
        if prepared:
            samples = prepared.pop(dataset_index)
        elif overlaps_agentic_eval(args):
            samples = await asyncio.to_thread(_build_eval_samples, args, dataset_cfg)
        else:
            samples = _build_eval_samples(args, dataset_cfg)
        progress = tqdm(total=len(samples), desc=f"Eval {dataset_cfg.name}", unit="sample")
        grouped_samples: dict[int, list[Sample]] = {}
        for sample in samples:
            grouped_samples.setdefault(cast("int", sample.group_index), []).append(sample)
        eval_group_size = dataset_cfg.n_samples_per_eval_prompt
        eval_concurrency = _agentic_eval_runtime_concurrency(args, eval_group_size)
        runtime_domain = await RuntimeDomain.connect(args, "eval", eval_concurrency)
        try:
            scored_groups = await _eval_groups(
                eval_id=rollout_id,
                scope_id=f"eval:{dataset_cfg.name}:{rollout_id}",
                groups=tuple(tuple(group) for group in grouped_samples.values()),
                runtime_domain=runtime_domain,
                reward_domain=RewardDomain(args, "eval", None),
                progress=progress,
                stage_recorder=stage_recorder,
                observed_group_ids=group_ids,
            )
            # Reading fleet-wide admission counters resets them. Training
            # owns the window when both workloads share the same engines.
            if dataset_index + 1 == len(args.eval_datasets) and not overlaps_agentic_eval(args):
                eval_metrics.update(
                    {
                        f"eval/{key}": value
                        for key, value in (await runtime_domain.collect_agentic_kv_metrics()).items()
                    }
                )
            # Drain each dataset's startup window before its Runtime releases
            # the shared inventory, and keep Eval separate from train metrics.
            eval_metrics.update(
                {
                    f"eval/{dataset_cfg.name}/{key}": value
                    for key, value in (await runtime_domain.collect_first_request_metrics()).items()
                }
            )
        finally:
            try:
                await finish_before_cancellation(
                    runtime_domain.shutdown(),
                    f"agentic-eval-runtime-shutdown:{dataset_cfg.name}:{rollout_id}",
                )
            finally:
                progress.close()
        completed_samples = [sample for group in scored_groups for sample in group.samples]
        # A dropped Session leaves its prompt incomplete. Keep complete prompts only, as the
        # SGLang eval path does, so that pass@k never mixes responses to different prompts.
        completed_indices = {sample.index for sample in completed_samples}
        valid_prompts = [
            group for group in grouped_samples.values() if all(sample.index in completed_indices for sample in group)
        ]
        if len(valid_prompts) != len(grouped_samples):
            logger.warning(
                "Agentic eval %s: partial evaluation, retaining %d/%d complete prompts",
                dataset_cfg.name,
                len(valid_prompts),
                len(grouped_samples),
            )
        valid_indices = {sample.index for group in valid_prompts for sample in group}
        completed_samples = [sample for sample in completed_samples if sample.index in valid_indices]
        completed_samples.sort(key=lambda sample: sample.index)
        results[dataset_cfg.name] = {
            "rewards": [
                sample.reward if not reward_key or sample.reward is None else sample.reward[reward_key]
                for sample in completed_samples
            ],
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in completed_samples],
            "samples": completed_samples,
            "group_size": eval_group_size,
            "num_prompts": len(grouped_samples),
            "num_valid_prompts": len(valid_prompts),
        }
    return RolloutFnEvalOutput(data=results, metrics=eval_metrics)


def generate_rollout(args, rollout_id, data_source, data_system_client=None, evaluation=False):
    """Run one rollout through the synchronous rollout function contract."""
    if evaluation:
        # Serial and concurrent eval both share loop-bound reward permits
        # and HTTP clients with training. Only the entry lock differs.
        with _EVAL_ENTRY_LOCK if overlaps_agentic_eval(args) else _RESIDENT_ENTRY_LOCK:
            return _run_on_resident_async_loop(eval_rollout(args, rollout_id))

    with _RESIDENT_ENTRY_LOCK:
        pipeline = get_agentic_resident_pipeline()
        finalize_pipeline = False
        try:
            output = _run_on_resident_async_loop(pipeline.run_step(rollout_id))
            finalize_pipeline = (args.fully_async and rollout_id >= args.num_rollout) or (
                rollout_id + 1 >= args.num_rollout and pipeline.transfer_domain.total_debt == 0
            )
            return output
        except BaseException:
            finalize_pipeline = True
            raise
        finally:
            if finalize_pipeline:
                try:
                    _run_on_resident_async_loop(_shutdown_agentic_resident_pipeline_async())
                finally:
                    # A final evaluation can arrive after training has returned.
                    # Keep its reward loop alive until RolloutManager disposal.
                    if not has_agentic_eval(args):
                        _shutdown_resident_async_loop()
