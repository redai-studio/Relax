# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest

from relax.agentic.pipeline import (
    GroupInput,
    RuntimeGroupError,
    SessionExportTransport,
    TrainingFieldArtifact,
    UnconfirmedPrefillTransport,
)
from relax.agentic.pipeline import runtime as runtime_module
from relax.agentic.pipeline.session_capacity import SessionCapacity
from relax.agentic.runner import AgentExecutionError, SupervisorSpawnUnavailable
from relax.agentic.session import service as service_module
from relax.agentic.session.service import SessionPhase
from relax.distributed.ray import rollout as rollout_log
from relax.utils import tracking_utils
from relax.utils.metrics.adapters.clearml import _ClearMLAdapter
from relax.utils.types import Sample
from tests.cpu import test_agentic_rollout as existing
from tests.cpu.agentic.test_eager_session_generation import eventually, harness


@pytest.mark.asyncio
async def test_unconfirmed_prefill_group_is_counted_once_and_next_group_exports(monkeypatch):
    sample = Sample(prompt="healthy", response="answer", reward=1.0)
    transport = SessionExportTransport(
        ({"name": None, "sample_payload": TrainingFieldArtifact.from_sample(sample).sample_payload},)
    )
    take = AsyncMock(side_effect=[(transport, UnconfirmedPrefillTransport("send failed")), (transport,)])
    drop = AsyncMock(return_value=())
    release = AsyncMock(return_value=())
    handle = SimpleNamespace(
        take_session_results=SimpleNamespace(remote=take),
        drop_group=SimpleNamespace(remote=drop),
        release_group=SimpleNamespace(remote=release),
    )
    shard = runtime_module._SessionShardBinding("shard", handle)
    args = existing._runtime_args(
        fully_async=True,
        use_metrics_service=False,
        use_wandb=False,
        use_tensorboard=False,
        use_clearml=True,
        notify_urls=None,
        custom_rollout_log_function_path=None,
        load_debug_rollout_data=False,
        wandb_always_use_train_step=False,
    )
    runtime = runtime_module.RuntimeDomain(args, "train", [shard], concurrency=1)

    async def register(group_id, count):
        await runtime._resident_group_permits.acquire()
        loop = asyncio.get_running_loop()
        group = runtime_module.RuntimeGroupStream(
            group_id,
            shard,
            loop.create_future(),
            tuple(runtime_module._SessionResultRef(f"{group_id}-{i}", loop.create_future()) for i in range(count)),
        )
        shard.group_streams[group_id] = group
        await runtime_module._take_session_results(group, group.session_results)
        return group

    failed = await register("failed", 2)
    assert failed.first_request_barrier.result() is False
    assert await runtime.collect_group(failed) is None
    await runtime.drop_group(failed)
    healthy = await register("healthy", 1)
    result = await runtime.collect_group(healthy)
    assert [item.prompt for item in result.samples] == ["healthy"]
    if runtime._cleanup_tasks:
        await asyncio.gather(*tuple(runtime._cleanup_tasks))
    drop.assert_awaited_once_with("failed", reason=None)
    release.assert_awaited_once_with("healthy")
    sdk_logger = Mock()
    adapter = object.__new__(_ClearMLAdapter)
    adapter._task = SimpleNamespace(get_logger=lambda: sdk_logger)
    monkeypatch.setattr(tracking_utils, "_ClearMLAdapter", lambda args: adapter)
    monkeypatch.setattr(rollout_log, "save_rollout_result_jsonl", Mock())
    for rollout_id in (7, 8):
        rollout_log._log_rollout_data(rollout_id, args, [], runtime.collect_infra_failure_metrics(), 0.0)
    assert sdk_logger.report_scalar.call_args_list == [
        call(title="agentic", series="recovery/infra_failed_groups", value=1, iteration=7),
        call(title="agentic", series="recovery/infra_failed_groups", value=0, iteration=8),
    ]


@pytest.mark.asyncio
async def test_unconfirmed_prefill_in_same_batch_does_not_mask_hard_error():
    hard_error = RuntimeGroupError("independent hard failure")
    take = AsyncMock(return_value=(UnconfirmedPrefillTransport("send failed"), hard_error))
    loop = asyncio.get_running_loop()
    results = tuple(runtime_module._SessionResultRef(str(i), loop.create_future()) for i in range(2))
    shard = SimpleNamespace(handle=SimpleNamespace(take_session_results=SimpleNamespace(remote=take)))
    stream = runtime_module.RuntimeGroupStream("group", shard, loop.create_future(), results)
    await runtime_module._take_session_results(stream, results)
    assert results[0].completion.result() is None
    with pytest.raises(RuntimeGroupError, match="independent hard failure"):
        results[1].completion.result()
    with pytest.raises(RuntimeGroupError, match="independent hard failure"):
        stream.first_request_barrier.result()


@asynccontextmanager
async def _session_retry_harness():
    async with harness(fully_async=True, rollout_global_dataset=True) as h:
        h.runtime._require_resource_release = True
        h.shard._closed = False
        h.shard._lora_runtime = None
        h.shard._resource_release_receipts = {}
        launches = []
        cleanup_started = {}
        replacement_started = asyncio.Event()
        failing_sessions = {}
        tasks = []
        start_agent = h.shard._agent_launcher.start_agent
        generate = h.shard._generation_backend.generate

        def launch(session_input, *, require_resource_release=False):
            assert require_resource_release
            process = start_agent(session_input)
            process.resource_released = False
            terminate_and_join = process.terminate_and_join
            entered = cleanup_started[session_input.session_id] = asyncio.Event()

            async def cleanup():
                entered.set()
                await terminate_and_join()
                process.resource_released = True

            process.terminate_and_join = cleanup
            launches.append(session_input)
            if len(launches) == 3:
                replacement_started.set()
            return process

        async def generate_with_failure(**kwargs):
            failure = failing_sessions.get(kwargs["session_id"])
            if failure == "backend":
                raise RuntimeError("replacement backend failed")
            if failure in {"prefill", "decode"}:
                request = httpx.Request("POST", "http://router/generate")
                response = httpx.Response(
                    502,
                    request=request,
                    headers={
                        "x-smg-error-code": f"{failure}_server_error",
                        "x-sglang-pd-cleanup": "unconfirmed",
                    },
                )
                response.raise_for_status()
            return await generate(**kwargs)

        def start_task(coro):
            task = asyncio.create_task(coro)
            tasks.append(task)
            return task

        h.shard._agent_launcher.start_agent = launch
        h.shard._generation_backend.generate = generate_with_failure
        h.launches = launches
        h.cleanup_started = cleanup_started
        h.replacement_started = replacement_started
        h.failing_sessions = failing_sessions
        h.start_task = start_task
        try:
            yield h
        finally:
            for process in h.processes.values():
                process.cleanup.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


async def _start_retry_group(h):
    stream = await h.runtime.prepare_group(
        GroupInput(
            "retry-group",
            [Sample(prompt="p", index=index, metadata={"task": f"task-{index}"}) for index in range(2)],
        )
    )
    group = h.shard._groups[stream.group_id]
    await h.runtime.resume_generation(0)
    await h.runtime.lease_group(stream, 0)
    return stream, group


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["prefill", "decode"])
async def test_pd_retry_waits_for_old_process_and_preserves_the_logical_member(failure):
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old, sibling = group.sessions
        old_forest = old.forest
        initial_input = h.launches[0]
        result_cell = old.result_cell
        old_process = h.processes[old.session_id]
        old_process.cleanup.clear()
        h.failing_sessions[old.session_id] = failure
        failed_chat = h.start_task(h.chat(old))
        await asyncio.wait_for(h.cleanup_started[old.session_id].wait(), 3)

        assert len(h.launches) == 2
        assert not result_cell.terminal
        assert not stream.recoverable_infra_failed
        assert not old_process.resource_released
        assert old.session_id not in group.resource_released_session_ids
        assert len(old_forest.nodes_by_hash) > 1

        assert (await h.chat(sibling))["message"]["content"] == "a"
        h.processes[sibling.session_id].exit.set()
        await eventually(lambda: sibling.result_cell.terminal)
        collect = h.start_task(h.runtime.collect_group(stream))
        await h.runtime.pause_generation()

        old_process.cleanup.set()
        await asyncio.wait_for(h.replacement_started.wait(), 3)
        replacement_input = h.launches[-1]
        replacement = h.shard._session_records[replacement_input.session_id]
        assert replacement.session_id != old.session_id
        assert replacement.result_session_id == old.session_id
        assert replacement.retry_count == 1
        assert replacement.result_cell is result_cell
        assert replacement_input.input_payload == initial_input.input_payload
        assert replacement_input.input_payload["metadata"] == {"task": "task-0"}
        assert replacement.forest is not old_forest
        assert replacement.forest.session_id == replacement.session_id
        assert len(replacement.forest.nodes_by_hash) == 1
        assert old_process.resource_released
        assert old.session_id not in group.resource_released_session_ids

        await h.shard._finish_session(old, None)
        assert not result_cell.terminal and not collect.done()
        retry_chat = h.start_task(h.chat(replacement))
        await eventually(lambda: bool(replacement.queued_irs))
        assert replacement.session_id not in h.generated
        assert not retry_chat.done()
        await h.runtime.resume_generation(1)
        assert (await asyncio.wait_for(retry_chat, 3))["message"]["content"] == "a"
        assert "error" in await asyncio.wait_for(failed_chat, 3)
        h.processes[replacement.session_id].exit.set()
        result = await asyncio.wait_for(collect, 3)
        assert {sample.session_id for sample in result.samples} == {old.session_id, sibling.session_id}
        assert len(result.samples) == 2 and len(h.launches) == 3
        assert h.runtime.resident_group_count == 0
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0


@pytest.mark.asyncio
async def test_startup_eagain_retries_only_failed_member_after_physical_cleanup():
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old, sibling = group.sessions
        initial_input = h.launches[0]
        result_cell = old.result_cell
        old_process = h.processes[old.session_id]

        assert (await h.chat(sibling))["message"]["content"] == "a"
        h.processes[sibling.session_id].exit.set()
        await eventually(lambda: sibling.result_cell.terminal)
        assert not old.first_ir_ready.is_set()

        old_process.cleanup.clear()
        try:
            old_process.error = SupervisorSpawnUnavailable("supervisor could not start")
            old_process.exit.set()
            await asyncio.wait_for(h.cleanup_started[old.session_id].wait(), 3)

            assert len(h.launches) == 2
            assert not h.replacement_started.is_set()
            assert not result_cell.terminal
            assert not old_process.resource_released
            assert old.session_id not in group.resource_released_session_ids

            old_process.cleanup.set()
            await asyncio.wait_for(h.replacement_started.wait(), 3)
            replacement_input = h.launches[-1]
            replacement = h.shard._session_records[replacement_input.session_id]
            assert replacement.session_id != old.session_id
            assert replacement.result_session_id == old.session_id
            assert replacement.result_cell is result_cell
            assert replacement.retry_count == 1
            assert replacement_input.input_payload == initial_input.input_payload
            assert old_process.resource_released
            assert old.session_id not in group.resource_released_session_ids

            assert (await h.chat(replacement))["message"]["content"] == "a"
            h.processes[replacement.session_id].exit.set()
            result = await asyncio.wait_for(h.runtime.collect_group(stream), 3)
            assert len(result.samples) == 2
            assert {sample.session_id for sample in result.samples} == {old.session_id, sibling.session_id}
            assert len(h.launches) == 3
            assert sum(item.session_id == sibling.session_id for item in h.launches) == 1
            assert h.generated.count(sibling.session_id) == 1
            assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0
        finally:
            old_process.cleanup.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("initial_failure", ["startup-eagain", "prefill"])
async def test_startup_eagain_on_replacement_drops_once_without_a_second_retry(initial_failure):
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old, _sibling = group.sessions
        if initial_failure == "prefill":
            h.failing_sessions[old.session_id] = "prefill"
            failed_chat = h.start_task(h.chat(old))
        else:
            process = h.processes[old.session_id]
            process.error = SupervisorSpawnUnavailable("supervisor could not start")
            process.exit.set()

        await eventually(lambda: h.replacement_started.is_set() or old.result_cell.terminal)
        assert h.replacement_started.is_set(), "startup EAGAIN must retry before publishing a hard failure"
        if initial_failure == "prefill":
            assert "error" in await asyncio.wait_for(failed_chat, 3)
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0

        replacement = h.shard._session_records[h.launches[-1].session_id]
        assert not replacement.first_ir_ready.is_set()
        process = h.processes[replacement.session_id]
        process.error = SupervisorSpawnUnavailable("supervisor could not start")
        process.exit.set()

        assert await asyncio.wait_for(h.runtime.collect_group(stream), 3) is None
        await h.runtime.drop_group(stream)
        assert len(h.launches) == 3
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 1
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "after_first_ir,error",
    [
        pytest.param(False, RuntimeError("ordinary launch failure"), id="ordinary-runtime-error"),
        pytest.param(False, RuntimeError("[Errno 11] Resource temporarily unavailable"), id="untyped-eagain"),
        pytest.param(True, SupervisorSpawnUnavailable("Resource temporarily unavailable"), id="eagain-after-first-ir"),
    ],
)
async def test_process_errors_outside_startup_eagain_remain_hard_failures(after_first_ir, error):
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        session = group.sessions[0]
        if after_first_ir:
            assert (await h.chat(session))["message"]["content"] == "a"
        assert session.first_ir_ready.is_set() is after_first_ir
        process = h.processes[session.session_id]
        process.error = error
        process.exit.set()

        with pytest.raises(RuntimeGroupError, match="ordinary launch failure|Resource temporarily unavailable"):
            await asyncio.wait_for(h.runtime.collect_group(stream), 3)
        assert len(h.launches) == 2
        assert not h.replacement_started.is_set()
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0


@pytest.mark.asyncio
async def test_prefill_retry_uses_rollout_resumed_while_old_process_was_draining():
    async with _session_retry_harness() as h:
        _stream, group = await _start_retry_group(h)
        old = group.sessions[0]
        old_process = h.processes[old.session_id]
        old_process.cleanup.clear()
        h.failing_sessions[old.session_id] = "prefill"
        failed_chat = h.start_task(h.chat(old))
        await asyncio.wait_for(h.cleanup_started[old.session_id].wait(), 3)

        await h.runtime.pause_generation()
        await h.runtime.resume_generation(1)
        assert not old_process.resource_released
        assert len(h.launches) == 2
        assert not old.result_cell.terminal

        old_process.cleanup.set()
        await asyncio.wait_for(h.replacement_started.wait(), 3)
        replacement = h.shard._session_records[h.launches[-1].session_id]
        assert replacement.rollout_id == 1
        assert replacement.result_session_id == old.session_id
        assert (await asyncio.wait_for(h.chat(replacement), 3))["message"]["content"] == "a"
        assert "error" in await asyncio.wait_for(failed_chat, 3)


@pytest.mark.asyncio
async def test_prefill_retry_uses_rollout_resumed_before_failure_finalization():
    async with _session_retry_harness() as h:
        _stream, group = await _start_retry_group(h)
        old = group.sessions[0]
        before_finish, continue_finish = asyncio.Event(), asyncio.Event()
        handle_failure = h.shard._handle_infra_failure

        async def paused_handle_failure(session, error):
            if session is old:
                before_finish.set()
                await continue_finish.wait()
            await handle_failure(session, error)

        h.shard._handle_infra_failure = paused_handle_failure
        h.failing_sessions[old.session_id] = "prefill"
        failed_chat = h.start_task(h.chat(old))
        try:
            await asyncio.wait_for(before_finish.wait(), 3)
            assert old.phase is SessionPhase.FINALIZING
            assert old.finish_task is None and not old.retrying
            assert not h.cleanup_started[old.session_id].is_set()
            await h.runtime.pause_generation()
            await h.runtime.resume_generation(1)
            assert len(h.launches) == 2 and not old.result_cell.terminal
        finally:
            continue_finish.set()

        await asyncio.wait_for(h.replacement_started.wait(), 3)
        replacement = h.shard._session_records[h.launches[-1].session_id]
        assert replacement.rollout_id == 1
        assert replacement.result_session_id == old.session_id
        assert (await asyncio.wait_for(h.chat(replacement), 3))["message"]["content"] == "a"
        assert "error" in await asyncio.wait_for(failed_chat, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial_failure,failure",
    [
        pytest.param("prefill", "prefill", id="prefill-repeats"),
        pytest.param("prefill", "backend", id="replacement-backend-failure"),
        pytest.param("prefill", "process", id="replacement-process-failure"),
        pytest.param("decode", "decode", id="decode-repeats"),
    ],
)
async def test_failed_pd_replacement_drops_the_group_and_counts_one_window(initial_failure, failure):
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old, _sibling = group.sessions
        h.failing_sessions[old.session_id] = initial_failure
        failed_chat = h.start_task(h.chat(old))
        await asyncio.wait_for(h.replacement_started.wait(), 3)
        assert "error" in await asyncio.wait_for(failed_chat, 3)
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0
        replacement = h.shard._session_records[h.launches[-1].session_id]

        if failure == "process":
            assert (await asyncio.wait_for(h.chat(replacement), 3))["message"]["content"] == "a"
            process = h.processes[replacement.session_id]
            process.error = AgentExecutionError("replacement agent failed")
            process.exit.set()
        else:
            h.failing_sessions[replacement.session_id] = failure
            assert "error" in await asyncio.wait_for(h.chat(replacement), 3)
        assert await asyncio.wait_for(h.runtime.collect_group(stream), 3) is None
        assert stream.recoverable_infra_failed
        await h.runtime.drop_group(stream)
        assert len(h.launches) == 3
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 1
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0


@pytest.mark.asyncio
async def test_replacement_export_error_reaches_the_runtime():
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old = group.sessions[0]
        h.failing_sessions[old.session_id] = "prefill"
        failed_chat = h.start_task(h.chat(old))
        await asyncio.wait_for(h.replacement_started.wait(), 3)
        assert "error" in await asyncio.wait_for(failed_chat, 3)
        replacement = h.shard._session_records[h.launches[-1].session_id]
        assert (await h.chat(replacement))["message"]["content"] == "a"
        process = h.processes[replacement.session_id]
        # A successful exit with a missing output violates the export contract.
        process.output = None
        process.exit.set()
        with pytest.raises(RuntimeGroupError, match="agent export failed"):
            await asyncio.wait_for(h.runtime.collect_group(stream), 3)
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("hard_failure", [False, True], ids=["rejected", "invariant-failure"])
async def test_prefill_replacement_launch_failure_releases_logical_resources(hard_failure):
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old, sibling = group.sessions
        attempted = []

        def fail_launch(session_input, *, require_resource_release=False):
            assert require_resource_release
            attempted.append(session_input.session_id)
            if hard_failure:
                raise RuntimeGroupError("invalid replacement state")
            raise RuntimeError("replacement launch failed before acquiring resources")

        h.shard._agent_launcher.start_agent = fail_launch
        h.failing_sessions[old.session_id] = "prefill"
        assert "error" in await asyncio.wait_for(h.chat(old), 3)
        await eventually(lambda: any(ref.completion.done() for ref in stream.session_results))
        assert stream.recoverable_infra_failed is not hard_failure
        assert len(attempted) == 1 and attempted[0] != old.session_id
        assert len(h.launches) == 2
        receipt = await asyncio.wait_for(h.shard.drop_group(stream.group_id), 3)
        assert receipt == tuple(sorted((old.session_id, sibling.session_id)))
        if hard_failure:
            with pytest.raises(RuntimeGroupError, match="invalid replacement state"):
                await asyncio.wait_for(h.runtime.collect_group(stream), 3)
        else:
            assert await asyncio.wait_for(h.runtime.collect_group(stream), 3) is None
        assert h.runtime.resident_group_count == 0
        assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == int(
            not hard_failure
        )


@pytest.mark.asyncio
async def test_group_drop_during_prefill_retry_wait_returns_original_resource_receipts():
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        old, sibling = group.sessions
        old_process = h.processes[old.session_id]
        old_process.cleanup.clear()
        h.failing_sessions[old.session_id] = "prefill"
        failed_chat = h.start_task(h.chat(old))
        await asyncio.wait_for(h.cleanup_started[old.session_id].wait(), 3)

        drop = h.start_task(h.shard.drop_group(stream.group_id))
        await eventually(lambda: group.drop_task is not None)
        assert not drop.done() and not old_process.resource_released
        old_process.cleanup.set()
        receipt = await asyncio.wait_for(drop, 3)
        assert receipt == tuple(sorted((old.session_id, sibling.session_id)))
        assert await h.shard.drop_group(stream.group_id) == receipt
        assert "error" in await asyncio.wait_for(failed_chat, 3)
        await h.runtime.drop_group(stream)
        assert len(h.launches) == 2
        assert h.runtime.resident_group_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("join_pending", [True, False], ids=["pending-join", "missing-receipt"])
async def test_prefill_unconfirmed_cleanup_keeps_debit_and_allows_other_work(monkeypatch, join_pending):
    monkeypatch.setattr(service_module, "_RESOURCE_CLEANUP_TIMEOUT_S", 0.05)
    async with _session_retry_harness() as h:
        # Keep actual physical accounting enabled, with spare slots for healthy work.
        h.runtime._shards[0].node_id = "cpu-node"
        h.runtime._session_capacity = SessionCapacity({"cpu-node"}, 4)
        stream, group = await _start_retry_group(h)
        old, _sibling = group.sessions
        process = h.processes[old.session_id]
        original_cleanup = process.terminate_and_join
        original_resources = old.resources
        release_join = asyncio.Event()
        first_cleanup_attempt = asyncio.Event()
        fourth_cleanup_attempt = asyncio.Event()
        drop_calls = 0
        drop_rpc = h.runtime._shards[0].handle.drop_group.remote

        async def observed_drop_rpc(*args, **kwargs):
            nonlocal drop_calls
            try:
                return await drop_rpc(*args, **kwargs)
            finally:
                if args[0] == stream.group_id:
                    drop_calls += 1
                    first_cleanup_attempt.set()
                    if drop_calls >= 4:
                        fourth_cleanup_attempt.set()

        # Observe transport attempts without replacing Shard cleanup or Runtime recovery.
        h.runtime._shards[0].handle.drop_group = SimpleNamespace(
            remote=lambda *args, **kwargs: asyncio.create_task(observed_drop_rpc(*args, **kwargs))
        )

        async def cleanup_without_resource_receipt():
            h.cleanup_started[old.session_id].set()
            if join_pending:
                # A real process join can outlive the Shard cleanup deadline.
                try:
                    await release_join.wait()
                except asyncio.CancelledError:
                    await release_join.wait()
                await original_cleanup()

        process.terminate_and_join = cleanup_without_resource_receipt
        try:
            h.failing_sessions[old.session_id] = "prefill"
            assert "error" in await asyncio.wait_for(h.chat(old), 3)
            assert await asyncio.wait_for(h.runtime.collect_group(stream), 3) is None
            await asyncio.wait_for(h.runtime.drop_group(stream), 3)
            await asyncio.wait_for(first_cleanup_attempt.wait(), 3)
            if join_pending:
                cleanup_task = h.runtime._group_cleanup_tasks[stream.group_id]
                # Only a live join can still produce proof after the first three RPCs.
                await asyncio.wait_for(fourth_cleanup_attempt.wait(), 15)
                assert h.runtime._group_cleanup_tasks[stream.group_id] is cleanup_task
                assert not cleanup_task.done()
            else:
                await eventually(lambda: stream.group_id not in h.runtime._group_cleanup_tasks)
                assert drop_calls == 1
                assert stream.group_id in h.runtime._pending_capacity_cleanup
                with pytest.raises(RuntimeGroupError, match="missing release receipts"):
                    await asyncio.wait_for(
                        h.runtime.prepare_group(
                            GroupInput("too-large", [Sample(prompt="p", index=i) for i in range(3)])
                        ),
                        3,
                    )
            assert len(h.launches) == 2
            assert not h.replacement_started.is_set()
            assert not process.resource_released
            assert not old.process_released.is_set()
            assert old.session_id not in group.resource_released_session_ids
            assert stream.group_id not in h.shard._resource_release_receipts
            assert h.runtime.resident_group_count == 0
            assert h.runtime.session_capacity_snapshot()["outstanding"] == 2
            assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 1
            assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0

            healthy = await asyncio.wait_for(
                h.runtime.prepare_group(
                    GroupInput("after-unconfirmed-cleanup", [Sample(prompt="p", index=i) for i in range(2)])
                ),
                3,
            )
            healthy_group = h.shard._groups[healthy.group_id]
            await h.runtime.lease_group(healthy, 0)
            for session in tuple(healthy_group.sessions):
                assert (await h.chat(session))["message"]["content"] == "a"
                h.processes[session.session_id].exit.set()
            result = await asyncio.wait_for(h.runtime.collect_group(healthy), 3)
            assert len(result.samples) == 2
            assert len(h.launches) == 4
            await eventually(lambda: h.runtime.session_capacity_snapshot()["outstanding"] == 2)
            if join_pending:
                assert not cleanup_task.done()
            else:
                assert drop_calls == 1
            assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 0
        finally:
            release_join.set()
            if not join_pending:
                # Restore a matching ACK only for the final shutdown check.
                process.terminate_and_join = original_cleanup
                old.resources = original_resources
                h.shard._schedule_agent_cleanup(old)
            await asyncio.wait_for(old.process_released.wait(), 3)
            task = h.runtime._group_cleanup_tasks.get(stream.group_id)
            if task is not None:
                await asyncio.wait_for(asyncio.shield(task), 20)


@pytest.mark.asyncio
async def test_complete_receipts_do_not_hide_a_finished_hard_cleanup_failure():
    async with _session_retry_harness() as h:
        stream, group = await _start_retry_group(h)
        for session in tuple(group.sessions):
            assert (await h.chat(session))["message"]["content"] == "a"
            h.processes[session.session_id].exit.set()
        await eventually(lambda: group.resource_released_session_ids == group.result_cells.keys())
        hard_error = RuntimeGroupError("independent backend cleanup failed after external release")
        cleanup = asyncio.get_running_loop().create_future()
        cleanup.set_exception(hard_error)
        group.resource_cleanup_tasks.add(cleanup)
        try:
            with pytest.raises(RuntimeGroupError) as raised:
                await h.shard._collect_resource_release(group)
            assert raised.value is hard_error
            assert stream.group_id not in h.shard._resource_release_receipts
            assert h.shard._groups[stream.group_id] is group
        finally:
            group.resource_cleanup_tasks.discard(cleanup)
            cleanup.exception()


@pytest.mark.asyncio
async def test_soft_resource_debt_does_not_mask_an_independent_hard_cleanup_failure():
    from relax.agentic.pipeline import UnconfirmedSessionResources

    async with _session_retry_harness() as h:
        h.runtime._shards[0].node_id = "cpu-node"
        h.runtime._session_capacity = SessionCapacity({"cpu-node"}, 4)
        soft, _group = await _start_retry_group(h)
        soft.recoverable_infra_failed = True
        handle = h.runtime._shards[0].handle
        original_drop = handle.drop_group.remote
        attempts = {soft.group_id: 0}
        hard = None

        async def failed_drop(group_id, **_kwargs):
            attempts[group_id] = attempts.get(group_id, 0) + 1
            if group_id == soft.group_id:
                raise UnconfirmedSessionResources("external release is not confirmed")
            raise RuntimeGroupError("independent hard cleanup failure")

        handle.drop_group = SimpleNamespace(
            remote=lambda *args, **kwargs: asyncio.create_task(failed_drop(*args, **kwargs))
        )
        try:
            await h.runtime.drop_group(soft)
            soft_cleanup = h.runtime._group_cleanup_tasks[soft.group_id]
            hard = await h.runtime.prepare_group(
                GroupInput("hard-cleanup", [Sample(prompt="p", index=i) for i in range(2)])
            )
            # Even a recoverable Session failure must not soften an independent cleanup error.
            hard.recoverable_infra_failed = True
            await h.runtime.drop_group(hard)
            hard_cleanup = h.runtime._group_cleanup_tasks[hard.group_id]
            await asyncio.wait_for(hard_cleanup, 3)

            assert attempts[hard.group_id] == 3
            assert not soft_cleanup.done()
            assert h.runtime._pending_capacity_cleanup[soft.group_id] == (soft, True)
            assert h.runtime.session_capacity_snapshot()["outstanding"] == 4
            with pytest.raises(RuntimeGroupError, match="independent hard cleanup failure"):
                await h.runtime.prepare_group(
                    GroupInput("after-hard-cleanup", [Sample(prompt="p", index=i) for i in range(2)])
                )
        finally:
            handle.drop_group = SimpleNamespace(remote=original_drop)
            if hard is not None:
                h.runtime._schedule_group_cleanup(hard, drop=True)
            if h.runtime._group_cleanup_tasks:
                await asyncio.wait_for(asyncio.gather(*tuple(h.runtime._group_cleanup_tasks.values())), 5)


@pytest.mark.asyncio
async def test_cancelled_cleanup_keeps_the_physical_credit_until_a_real_receipt():
    async with _session_retry_harness() as h:
        h.runtime._shards[0].node_id = "cpu-node"
        h.runtime._session_capacity = SessionCapacity({"cpu-node"}, 2)
        stream, _group = await _start_retry_group(h)
        stream.recoverable_infra_failed = True
        handle = h.runtime._shards[0].handle
        original_drop = handle.drop_group.remote
        original_forget = handle.forget_resource_receipt.remote
        entered = asyncio.Event()
        release_transport = asyncio.Event()
        forgotten = []

        async def delayed_drop(*args, **kwargs):
            entered.set()
            await release_transport.wait()
            return await original_drop(*args, **kwargs)

        def forget(group_id):
            forgotten.append(group_id)
            return original_forget(group_id)

        handle.drop_group = SimpleNamespace(
            remote=lambda *args, **kwargs: asyncio.create_task(delayed_drop(*args, **kwargs))
        )
        handle.forget_resource_receipt = SimpleNamespace(remote=forget)
        try:
            await h.runtime.drop_group(stream)
            cleanup = h.runtime._group_cleanup_tasks[stream.group_id]
            await asyncio.wait_for(entered.wait(), 3)
            cleanup.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cleanup

            assert h.runtime.resident_group_count == 0
            assert h.runtime.session_capacity_snapshot()["outstanding"] == 2
            assert stream.group_id in h.runtime._reserved_group_shards
            assert h.runtime._pending_capacity_cleanup[stream.group_id] == (stream, True)
            assert stream.group_id not in h.shard._resource_release_receipts
            assert forgotten == []

            handle.drop_group = SimpleNamespace(remote=original_drop)
            h.runtime._schedule_group_cleanup(stream, drop=True)
            await asyncio.wait_for(h.runtime._group_cleanup_tasks[stream.group_id], 3)
            assert h.runtime.session_capacity_snapshot()["outstanding"] == 0
            assert stream.group_id not in h.runtime._reserved_group_shards
            assert forgotten == [stream.group_id]
        finally:
            release_transport.set()
            handle.drop_group = SimpleNamespace(remote=original_drop)
            if stream.group_id in h.runtime._pending_capacity_cleanup:
                h.runtime._schedule_group_cleanup(stream, drop=True)
            if h.runtime._group_cleanup_tasks:
                await asyncio.wait_for(asyncio.gather(*tuple(h.runtime._group_cleanup_tasks.values())), 5)


@pytest.mark.parametrize(
    "error_type", [runtime_module.UnconfirmedSessionResources, runtime_module.MissingSessionResourceReceipt]
)
def test_unconfirmed_resource_error_keeps_its_type_across_ray_transport(error_type):
    from ray import cloudpickle
    from ray.exceptions import RayTaskError

    wrapped = RayTaskError(
        "drop_group",
        "controlled cleanup traceback",
        error_type("cleanup receipt missing"),
        proctitle="cpu-test",
        pid=1,
        ip="127.0.0.1",
    ).as_instanceof_cause()
    restored = cloudpickle.loads(cloudpickle.dumps(wrapped))
    assert isinstance(restored, error_type)
    assert isinstance(restored, RayTaskError)
