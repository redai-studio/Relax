# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise real Runtime, Shard, Forest and permit ownership on CPU.

Only external process, generation HTTP and Ray transport are substituted.
"""

import asyncio
import errno
from argparse import Namespace
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from relax.agentic.observability import ShardTrajectoryRecorder
from relax.agentic.pipeline import GroupInput
from relax.agentic.pipeline import runtime as runtime_module
from relax.agentic.pipeline.prepare import PrepareDomain
from relax.agentic.pipeline.runtime import BackendGenerateResult, EncodedMessages, RuntimeDomain, _SessionShardBinding
from relax.agentic.runner import AgentExecutionError, SessionOutput, ipc
from relax.agentic.session import service as service_module
from relax.agentic.session.service import AgenticSessionShard, SessionPhase
from relax.agentic.startup_metrics import FirstRequestMetrics
from relax.utils.types import Sample


pytestmark = pytest.mark.asyncio


async def eventually(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0)


@asynccontextmanager
async def harness(*, mode="train", **overrides):
    args = Namespace(
        opd_teacher_delta_dir=None,
        opd_teacher_eos_token_id=None,
        opd_teacher_response_prefix_token_ids=None,
        opd_student_eos_token_id=None,
        opd_teacher_prompt_key=None,
        opd_teacher_image_key=None,
        use_opd=False,
        agent_env=[],
        train_backend="megatron",
        fully_async=False,
        partial_rollout=False,
        partial_rollout_max_aborted_count=None,
        rollout_global_dataset=False,
        agentic_program_admission=False,
        agentic_native_replay_dir=None,
        agentic_runtime_groups=None,
        agentic_prepare_groups=16,
        agentic_admission_scope="all",
        use_rollout_routing_replay=False,
        n_samples_per_prompt=2,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        rollout_max_response_len=8,
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=False,
        sglang_enable_deterministic_inference=False,
        rollout_max_context_len=100,
        eval_max_context_len=100,
        eval_max_response_len=8,
        agentic_reasoning_parser=None,
        agentic_tool_call_parser=None,
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = args
    shard._groups, shard._session_records = {}, {}
    shard._train_generation_open = False
    shard._generation_gate_lock = asyncio.Lock()
    shard._state_revision, shard._state_changed = 0, asyncio.Event()
    shard._agent_cleanup_tasks, shard._permit_cleanup_tasks = set(), set()
    shard._pending_backend_cleanups = {}
    shard._admission_client = None
    shard._lora_runtime = None
    shard._trajectory_recorder = ShardTrajectoryRecorder(args, shard_ordinal=0)
    processes, generated, held_permits = {}, [], set()
    generation_gate = asyncio.Event()
    generation_gate.set()

    class Process:
        def __init__(self, session_id):
            self.exit = asyncio.Event()
            self.cleanup = asyncio.Event()
            self.cleanup.set()
            self.timeout_events = []
            self.output = SimpleNamespace(reward=1.0, metadata={}, records=())
            self.error = None
            self.cleanup_error = None
            processes[session_id] = self

        async def wait(self):
            await self.exit.wait()
            if self.error is not None:
                raise self.error

        async def set_timeout_active(self, active):
            self.timeout_events.append(active)

        def configure_observability(self, path):
            self.observation_log_ref = f"logs/{path.name}"

        async def terminate_and_join(self):
            await self.cleanup.wait()
            if self.cleanup_error is not None:
                raise self.cleanup_error
            self.exit.set()

    shard._agent_launcher = SimpleNamespace(
        start_agent=lambda spec, *, require_resource_release=False: Process(spec.session_id)
    )

    async def encode(*_args, **_kwargs):
        return EncodedMessages(train_prompt_ids=[112], backend_prompt_ids=[112])

    async def generate(**kwargs):
        generated.append(kwargs["session_id"])
        await generation_gate.wait()
        return BackendGenerateResult([97], [-0.5], "stop", {"prompt_tokens": 1}, 0.01)

    shard._generation_backend = SimpleNamespace(
        compiler=SimpleNamespace(
            apply_chat_template_kwargs={}, encode_messages=encode, encode_observation_delta=encode
        ),
        tokenizer=SimpleNamespace(decode=lambda ids, **_kw: "".join(chr(i) for i in ids)),
        generate=generate,
        abort_request=AsyncMock(),
        release_routing_key=AsyncMock(return_value=True),
        shutdown=AsyncMock(),
    )

    async def acquire(permit_id):
        held_permits.add(permit_id)
        return True

    async def release(permit_id):
        held_permits.remove(permit_id)

    shard._sglang_request_limiter = SimpleNamespace(
        acquire_request_permit=SimpleNamespace(remote=lambda pid: asyncio.create_task(acquire(pid))),
        release_request_permit=SimpleNamespace(remote=lambda pid: asyncio.create_task(release(pid))),
    )

    class Handle:
        def __getattr__(self, name):
            return SimpleNamespace(remote=lambda *a, **kw: asyncio.create_task(getattr(shard, name)(*a, **kw)))

    binding = _SessionShardBinding("owner", Handle())
    runtime = RuntimeDomain(args, mode, [binding], concurrency=1)

    async def prepare(group_id="g"):
        return await runtime.prepare_group(GroupInput(group_id, [Sample(prompt="p", index=i) for i in range(2)]))

    async def chat(session):
        return await shard.chat(
            session_id=session.session_id,
            messages=[{"role": "user", "content": "p"}],
            tools=[],
            chat_template_kwargs={},
            max_completion_tokens=None,
            stop=None,
            seed=None,
            logprobs=False,
        )

    h = SimpleNamespace(
        runtime=runtime,
        shard=shard,
        processes=processes,
        generated=generated,
        held_permits=held_permits,
        generation_gate=generation_gate,
        prepare=prepare,
        chat=chat,
    )
    try:
        yield h
    finally:
        shard._closed = True
        for session in tuple(shard._pending_backend_cleanups.values()):
            retry = getattr(session, "cleanup_retry", None)
            if retry is not None:
                retry.cancel()
        for process in processes.values():
            process.cleanup.set()
        generation_gate.set()
        await runtime.shutdown()
        while shard._agent_cleanup_tasks:
            await asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True)
        await shard._trajectory_recorder.aclose()


@pytest.mark.parametrize(
    ("model_type", "tokenizer_ids", "tokens", "expected"),
    [
        ("mimo_v2", {"eos_token_id": 1}, [97, 1], "a"),
        ("mimo_v2", {"eos_token_id": 1}, [1], "<eos>"),
        ("mimo_v2", {"eos_token_id": 1}, [97, 3], "a</tool_call>"),
        ("minimax_m3_vl", {"eos_token": "[e~[", "eos_token_id": 200020}, [97, 200020], "a"),
        ("qwen3", {"eos_token_id": 1, "eos_token_ids": [1, 2]}, [1, 97, 2], "<eos>a<end>"),
        ("qwen3", {"eos_token_id": 1}, [1], "<eos>"),
        ("minimax_m3_vl", {"eos_token_id": 1}, [1], "<eos>"),
        ("minimax_m3_vl", {"eos_token_id": 1, "additional_stop_token_ids": [3]}, [97, 3], "a</tool_call>"),
    ],
)
async def test_template_response_preserves_sampled_tokens_and_replay(model_type, tokenizer_ids, tokens, expected):
    from relax.utils.model_assets import get_model_assets

    async with harness(rollout_stop_token_ids=[3]) as h:
        backend = h.shard._generation_backend
        backend.template_adapter = getattr(get_model_assets(model_type), "AGENTIC_CHAT_TEMPLATE", None)
        pieces = {1: "<eos>", 2: "<end>", 3: "</tool_call>", 97: "a", 112: "p", 200020: "[e~["}
        backend.tokenizer = SimpleNamespace(
            **tokenizer_ids,
            decode=lambda ids, **kwargs: "".join(pieces[i] for i in ids),
        )
        logprobs = [-0.1, -0.2, -0.3][: len(tokens)]
        backend.generate = AsyncMock(
            return_value=BackendGenerateResult(tokens.copy(), logprobs.copy(), "stop", {"prompt_tokens": 1}, 0.01)
        )
        stream = await h.prepare()
        session = next(iter(h.shard._groups[stream.group_id].sessions))
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        response = await h.chat(session)
        assert response["message"]["content"] == expected
        assert response["usage"]["completion_tokens"] == len(tokens)
        history = [{"role": "user", "content": "p"}, response["message"]]
        replay = service_module._normalized_chat_request({"messages": history})
        output = service_module._responses_response_payload(response, {})["output"]
        continued = service_module._normalized_responses_request(
            {"input": [history[0], *output, {"role": "user", "content": "next"}]}
        )
        assert continued["messages"][:-1] == replay["messages"]
        records = SessionOutput.from_payload({"name": "main", "messages": replay["messages"]}).records
        export = h.shard._build_session_export_transport(
            session=session, reward=None, metadata={}, output_records=records, finalize_events={}
        )
        sample = export.exports[0]["sample_payload"]
        assert sample["tokens"][-len(tokens) :].tolist() == tokens
        assert sample["loss_mask"].tolist() == [1] * len(tokens)
        assert sample["rollout_log_probs"] == pytest.approx(logprobs)


async def test_supervisor_spawn_eagain_retries_once_and_retires_the_group(tmp_path, monkeypatch):
    # Run the real launcher protocol and process cleanup. Only the OS spawn fails.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ipc, "ensure_local_launcher_daemon", lambda: "launcher.sock")
    spawn = AsyncMock(side_effect=BlockingIOError(errno.EAGAIN, "supervisor spawn unavailable"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(service_module, "_RESOURCE_CLEANUP_TIMEOUT_S", 1.0)
    async with await asyncio.start_unix_server(ipc._handle_launcher_client, path="launcher.sock"):
        async with harness(
            fully_async=True, n_samples_per_prompt=1, agent_env=["AGENT_REQUIRE_RESOURCE_RELEASE=1"]
        ) as h:
            h.shard._closed = False
            h.shard._lora_runtime = None
            h.shard._resource_release_receipts = {}
            h.shard._agent_launcher = ipc.ManagedAgentLauncher(
                ipc.ManagedCommandAppSpec(command="unused", cwd=str(tmp_path)), base_url=""
            )
            stream = await h.runtime.prepare_group(GroupInput("g", [Sample(prompt="p", index=0)]))
            group = h.shard._groups[stream.group_id]
            assert group.requires_resource_release
            assert await asyncio.wait_for(h.runtime.collect_group(stream), 3) is None
            await eventually(lambda: stream.group_id not in h.shard._groups)
            assert spawn.await_count == 2
            assert group.resource_released_session_ids == {stream.session_results[0].session_id}
            assert h.runtime.collect_infra_failure_metrics()["agentic/recovery/infra_failed_groups"] == 1


async def test_unconfirmed_routing_release_keeps_owner_and_retries_without_blocking_exports(monkeypatch):
    monkeypatch.setattr(service_module, "_BACKEND_CLEANUP_RETRY_SECONDS", 0.01, raising=False)
    async with harness() as h:
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        target = sessions[0]
        retried, allow_ack = asyncio.Event(), asyncio.Event()
        attempts = 0

        async def close(session_id, **_kwargs):
            nonlocal attempts
            if session_id != target.session_id:
                return True
            attempts += 1
            if attempts == 1:
                raise RuntimeError("routing seal unavailable")
            retried.set()
            await allow_ack.wait()
            return True

        h.shard.args.router_decode_policy = "session_least_load"
        h.shard._generation_backend.release_routing_key = close
        try:
            await h.runtime.resume_generation(0)
            await h.runtime.lease_group(stream, 0)
            for session in sessions:
                await h.chat(session)
                h.processes[session.session_id].exit.set()
            group = await asyncio.wait_for(h.runtime.collect_group(stream), 3)
            assert len(group.sessions) == 2 and h.runtime.resident_group_count == 0
            await eventually(lambda: attempts >= 1)
            assert h.shard._pending_backend_cleanups.get(target.session_id) is target
            await asyncio.wait_for(retried.wait(), 1)
            assert h.shard._pending_backend_cleanups.get(target.session_id) is target
            allow_ack.set()
            await eventually(lambda: target.session_id not in h.shard._pending_backend_cleanups)
            assert attempts == 2
        finally:
            allow_ack.set()


@pytest.mark.parametrize("mode", ["train", "eval"])
async def test_leased_member_generates_before_siblings_first_request(mode):
    async with harness(mode=mode) as h:
        stream = await h.prepare()
        first, late = tuple(h.shard._groups[stream.group_id].sessions)
        assert len(h.processes) == 2
        before_lease = asyncio.create_task(h.chat(first))
        await eventually(lambda: bool(first.live_irs))
        assert not h.generated and not h.processes[first.session_id].timeout_events
        if mode == "train":
            await h.runtime.resume_generation(7)
        await h.runtime.lease_group(stream, 7)
        response = await asyncio.wait_for(before_lease, 3)
        assert response["message"]["content"] == "a"
        assert h.generated == [first.session_id]
        assert not h.processes[late.session_id].timeout_events
        group = first.group
        assert not group.all_first_ir_arrived and not group.interrupted
        collector = asyncio.create_task(h.runtime.collect_group(stream))
        h.processes[first.session_id].exit.set()
        await eventually(lambda: first.result_cell.terminal)
        assert not collector.done()
        response = await h.chat(late)
        assert response["message"]["content"] == "a"
        h.processes[late.session_id].exit.set()
        result = await asyncio.wait_for(collector, 3)
        assert len(result.sessions) == 2 and [s.tokens for s in result.samples] == [[112, 97], [112, 97]]
        assert all(s.metadata["start_rollout_id"] == 7 for s in result.samples)
        assert h.runtime.resident_group_count == 0


async def test_late_first_request_waits_for_resume_and_uses_current_rollout_id():
    async with harness(partial_rollout=True) as h:
        stream = await h.prepare()
        first, late = h.shard._groups[stream.group_id].sessions
        await h.runtime.resume_generation(3)
        await h.runtime.lease_group(stream, 3)
        await h.chat(first)
        await h.runtime.pause_generation()
        late_chat = asyncio.create_task(h.chat(late))
        await eventually(lambda: bool(late.live_irs))
        assert h.generated == [first.session_id]
        assert not h.processes[late.session_id].timeout_events
        await h.runtime.resume_generation(4)
        assert (await late_chat)["message"]["content"] == "a"
        assert (
            late.forest.build_sample(
                leaf_state_hash=next(iter(late.resp_state_hash_by_request_id.values())),
                tokenizer=h.shard._generation_backend.tokenizer,
            ).metadata["start_rollout_id"]
            == 4
        )


@pytest.mark.parametrize("cleanup_failure", [False, True])
async def test_export_and_group_capacity_do_not_wait_for_cleanup(cleanup_failure):
    async with harness() as h:
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        for session in sessions:
            await h.chat(session)
            process = h.processes[session.session_id]
            process.cleanup.clear()
            if cleanup_failure:
                process.cleanup_error = OSError("process cleanup unavailable")
            process.exit.set()
        h.shard.args.router_decode_policy = "session_least_load"
        h.shard._generation_backend.release_routing_key = AsyncMock(side_effect=OSError("cleanup unavailable"))
        group = await asyncio.wait_for(h.runtime.collect_group(stream), 3)
        assert len(group.sessions) == 2 and h.runtime.resident_group_count == 0
        replacement = await asyncio.wait_for(h.prepare("replacement"), 3)
        assert replacement.group_id == "replacement"
        assert all(s.phase is SessionPhase.FINALIZING for s in sessions)
        assert not h.held_permits


async def test_failed_member_drops_siblings_and_compensates_inflight_permits():
    async with harness() as h:
        stream = await h.prepare()
        first, sibling = tuple(h.shard._groups[stream.group_id].sessions)
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        backend = h.shard._generation_backend
        backend.generate = AsyncMock(wraps=backend.generate)
        h.generation_gate.clear()
        pending = asyncio.create_task(h.chat(sibling))
        await eventually(lambda: h.generated == [sibling.session_id])
        assert h.held_permits
        request_id = backend.generate.await_args.kwargs["request_id"]
        h.processes[sibling.session_id].cleanup.clear()
        h.processes[first.session_id].error = AgentExecutionError("agent failed")
        h.processes[first.session_id].exit.set()
        assert await asyncio.wait_for(h.runtime.collect_group(stream), 3) is None
        assert (await asyncio.wait_for(pending, 3))["error"]["code"] == "session_discarded"
        await eventually(lambda: backend.abort_request.await_count)
        backend.abort_request.assert_awaited_once_with(request_id)
        # The worker returns its in-flight response after receiving the abort.
        h.generation_gate.set()
        await eventually(lambda: not h.held_permits)
        assert not h.runtime.resident_group_count and not h.shard._session_records


async def test_discard_prepared_group_releases_registration_without_a_lease():
    async with harness() as h:
        prepare = PrepareDomain("train", None, h.runtime)
        prepare.open_step(prelaunch_next_step=False)
        prepare._start_prepare(GroupInput("g", [Sample(prompt="p"), Sample(prompt="p")]))
        await asyncio.gather(*prepare._warming_prepare_tasks)
        await eventually(lambda: prepare.ready_group_count == 1)
        await prepare.discard_step()
        await eventually(lambda: not h.shard._session_records)
        assert not h.generated and not h.runtime.resident_group_count and not h.shard._session_records


@pytest.mark.parametrize("failed", [False, True])
async def test_remote_drop_cannot_hold_group_capacity_or_fail_shutdown(monkeypatch, failed):
    async with harness() as h:
        stream = await h.prepare()
        entered, release = asyncio.Event(), asyncio.Event()

        async def remote_drop(*_args, **_kwargs):
            entered.set()
            if failed:
                raise OSError("remote cleanup unavailable")
            await release.wait()

        await h.runtime._stop_shard_observers()
        stream.shard.handle = SimpleNamespace(
            drop_group=SimpleNamespace(remote=remote_drop), trim_memory=SimpleNamespace(remote=AsyncMock())
        )
        await h.runtime.drop_group(stream)
        await entered.wait()
        assert not h.runtime.resident_group_count
        await asyncio.wait_for(h.runtime._resident_group_permits.acquire(), 1)
        h.runtime._resident_group_permits.release()
        monkeypatch.setattr(runtime_module, "_CLEANUP_GRACE_S", 0.01)
        await asyncio.wait_for(h.runtime.shutdown(), 1)
        assert not release.is_set()
        release.set()
        await h.shard.drop_group(stream.group_id)


async def test_drop_detaches_result_transfer_that_resists_cancellation(monkeypatch):
    async with harness() as h:
        stream = await h.prepare()
        entered, release = asyncio.Event(), asyncio.Event()

        async def transfer():
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()

        task = asyncio.create_task(transfer())
        stream.session_results[0].take_task = task
        await entered.wait()
        monkeypatch.setattr(runtime_module, "_CLEANUP_GRACE_S", 0.01)
        try:
            await asyncio.wait_for(h.runtime.drop_group(stream), 1)
            assert not h.runtime.resident_group_count and not task.done()
        finally:
            release.set()
            await task


@pytest.mark.parametrize("mode", ["train", "eval"])
async def test_first_ir_timeout_drops_group_and_releases_capacity(monkeypatch, mode):
    from relax.agentic.observability import SessionObservation

    monkeypatch.setattr(service_module, "_FIRST_IR_TIMEOUT_S", 0.02)
    async with harness(mode=mode) as h:
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        for session in sessions:
            session.observation = SessionObservation()
            h.processes[session.session_id].cleanup.clear()
        await h.runtime.lease_group(stream, 0)
        assert await asyncio.wait_for(h.runtime.collect_group(stream), 2) is None
        assert any(s.observation.failure[0] == "agent_startup_timeout" for s in sessions if s.observation.failure)
        assert h.runtime.resident_group_count == 0
        # Group capacity is released before the shard finishes discarding sibling sessions.
        await eventually(lambda: not h.shard._session_records)
        await eventually(lambda: all(session.result_cell.terminal for session in sessions))
        assert all(not h.processes[session.session_id].cleanup.is_set() for session in sessions)
        metrics = await h.runtime.collect_first_request_metrics()
        assert metrics["agentic/startup/first_ir_timeout_count"] >= 1
        assert metrics["agentic/startup/first_ir_waiting_count"] == 0
        assert "agentic/startup/first_ir_latency_s_p95" not in metrics
        assert (await asyncio.wait_for(h.prepare("replacement"), 2)).group_id == "replacement"


async def test_first_request_metrics_follow_actual_ir_registration_and_keep_pending_across_steps(monkeypatch):
    now = 100.0
    async with harness(agentic_program_admission=False) as h:
        h.shard._first_request_metrics = FirstRequestMetrics(clock=lambda: now)
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        now = 112.0
        await h.chat(sessions[0])
        now = 135.0
        metrics = await h.runtime.collect_first_request_metrics()
        prefix = "agentic/startup/"
        assert metrics[prefix + "first_ir_latency_s_p95"] == 12.0
        assert metrics[prefix + "first_ir_waiting_count"] == 1
        assert metrics[prefix + "first_ir_waiting_max_s"] == 35.0
        assert metrics[prefix + "first_ir_ready_count"] == 1
        now = 140.0
        await h.chat(sessions[1])
        metrics = await h.runtime.collect_first_request_metrics()
        assert metrics[prefix + "first_ir_ready_count"] == 1
        assert metrics[prefix + "first_ir_latency_s_p95"] == 40.0
        assert metrics[prefix + "first_ir_waiting_count"] == 0
        assert (await h.runtime.collect_first_request_metrics())[prefix + "first_ir_ready_count"] == 0


async def test_first_ir_disarms_startup_deadline_before_lease(monkeypatch):
    monkeypatch.setattr(service_module, "_FIRST_IR_TIMEOUT_S", 0.1)
    async with harness() as h:
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        chats = [asyncio.create_task(h.chat(session)) for session in sessions]
        await eventually(lambda: all(session.first_ir_ready.is_set() for session in sessions))
        expired = asyncio.Event()
        asyncio.get_running_loop().call_later(0.15, expired.set)
        await expired.wait()
        assert all(not session.result_cell.terminal for session in sessions)
        assert not h.generated
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        await asyncio.gather(*chats)


async def test_drop_before_first_ir_does_not_publish_again_on_late_event():
    async with harness() as h:
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        watchers = [session.resources.watcher_task for session in sessions]
        await h.runtime.drop_group(stream)
        await eventually(lambda: not h.shard._session_records)
        for session in sessions:
            session.first_ir_ready.set()
        await asyncio.gather(*watchers, return_exceptions=True)
        assert all(session.result_cell.dropped for session in sessions)
        assert (await h.runtime.collect_first_request_metrics())["agentic/startup/first_ir_waiting_count"] == 0


async def test_lost_startup_rpc_reply_does_not_advance_runtime_cursor():
    async with harness(agentic_program_admission=False) as h:
        stream = await h.prepare()
        sessions = tuple(h.shard._groups[stream.group_id].sessions)
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        await h.chat(sessions[0])
        binding = h.runtime._shards[0]
        original = binding.handle
        dropped = False

        class LostReply:
            def __getattr__(self, name):
                async def invoke(*args, **kwargs):
                    nonlocal dropped
                    result = await getattr(original, name).remote(*args, **kwargs)
                    if name.endswith("first_request_metrics") and not dropped:
                        dropped = True
                        raise TimeoutError("controlled loss after remote metrics execution")
                    return result

                return SimpleNamespace(remote=lambda *a, **kw: asyncio.create_task(invoke(*a, **kw)))

        binding.handle = LostReply()
        prefix = "agentic/startup/"
        missing = await h.runtime.collect_first_request_metrics()
        assert dropped and missing[prefix + "missing_shard_count"] == 1
        recovered = await h.runtime.collect_first_request_metrics()
        assert recovered[prefix + "first_ir_ready_count"] == 1
        assert recovered[prefix + "first_ir_waiting_count"] == 1
        assert (await h.runtime.collect_first_request_metrics())[prefix + "first_ir_ready_count"] == 0


async def test_eval_runtimes_share_shards_without_sharing_late_startup_observations():
    async with harness(mode="eval") as h:
        binding = _SessionShardBinding("same-owner", h.runtime._shards[0].handle)
        other = RuntimeDomain(h.runtime.args, "eval", [binding], concurrency=1)
        try:
            a = await h.prepare("eval-a")
            b = await other.prepare_group(GroupInput("eval-b", [Sample(prompt="p", index=i) for i in range(2)]))
            sessions_a = tuple(h.shard._groups[a.group_id].sessions)
            sessions_b = tuple(h.shard._groups[b.group_id].sessions)
            await h.runtime.lease_group(a, 0)
            await other.lease_group(b, 0)
            await h.chat(sessions_a[0])
            prefix = "agentic/startup/"
            assert (await h.runtime.collect_first_request_metrics())[prefix + "first_ir_ready_count"] == 1
            # Dataset A's second Session arrives only after A's reporting boundary.
            await h.chat(sessions_a[1])
            await h.chat(sessions_b[0])
            second = await other.collect_first_request_metrics()
            assert second[prefix + "first_ir_ready_count"] == 1
            assert second[prefix + "first_ir_waiting_count"] == 1
            await h.runtime.shutdown()
            assert h.shard._first_request_metrics.read(h.runtime._startup_metrics_scope)["ready_count"] == 0
            assert (await other.collect_first_request_metrics())[prefix + "first_ir_waiting_count"] == 1
        finally:
            await other.shutdown()


async def test_total_first_ir_deadline_also_bounds_a_pending_stage_waiter(monkeypatch):
    monkeypatch.setattr(service_module, "_FIRST_IR_TIMEOUT_S", 0.03)
    async with harness() as h:
        launcher = h.shard._agent_launcher
        start_agent = launcher.start_agent

        async def wait_for_first_ir(first_ir_ready, *, queue_timeout_s, startup_timeout_s):
            await first_ir_ready.wait()

        waiter = AsyncMock(side_effect=wait_for_first_ir)

        def start_with_waiter(*args, **kwargs):
            process = start_agent(*args, **kwargs)
            process.wait_for_first_ir = waiter
            return process

        launcher.start_agent = start_with_waiter
        stream = await h.prepare()
        await h.runtime.lease_group(stream, 0)
        assert await asyncio.wait_for(h.runtime.collect_group(stream), 2) is None
        waiter.assert_awaited()
        assert not h.runtime.resident_group_count
        await eventually(lambda: not h.shard._session_records)
        metrics = await h.runtime.collect_first_request_metrics()
        assert metrics["agentic/startup/first_ir_timeout_count"] >= 1
        assert metrics["agentic/startup/first_ir_waiting_count"] == 0


@pytest.mark.parametrize(
    "gpus,engine,expected",
    [(2, None, ("single", 0)), (4, None, None), (4, "worker-a", ("worker-a", 0))],
)
async def test_session_reports_last_backend_rank_only_for_its_own_next_call(gpus, engine, expected):
    async with harness(mode="train", rollout_num_gpus=gpus, rollout_num_gpus_per_engine=2) as h:
        stream = await h.prepare()
        first, second = h.shard._groups[stream.group_id].sessions
        await h.runtime.resume_generation(7)
        await h.runtime.lease_group(stream, 7)
        hints = []
        limiter = h.shard._sglang_request_limiter
        acquire = limiter.acquire_request_permit.remote

        def record(permit_id, hint=None):
            hints.append(hint)
            return acquire(permit_id)

        limiter.acquire_request_permit.remote = record
        backend = h.shard._generation_backend
        generate = backend.generate

        async def with_rank(**kwargs):
            result = await generate(**kwargs)
            result.meta_info["dp_rank"] = 0
            if engine is not None:
                result.meta_info["dp_engine_id"] = engine
            return result

        backend.generate = with_rank
        await h.chat(first)
        await h.chat(second)
        await h.chat(first)
        assert hints == [None, None, expected]
        assert not h.held_permits
