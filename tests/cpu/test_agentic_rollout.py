# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from __future__ import annotations

import asyncio
import json
import sys
import time
from argparse import Namespace
from collections import deque
from contextlib import asynccontextmanager
from functools import partial
from threading import Event
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest

from relax.agentic.observability import SessionObservation, ShardTrajectoryRecorder
from relax.agentic.pipeline import (
    GroupExport,
    GroupInput,
    RuntimeGroupError,
    SampleExport,
    SessionExport,
    TrainingFieldArtifact,
)
from relax.agentic.pipeline import runtime as runtime_mod
from relax.agentic.pipeline.prepare import PrepareDomain
from relax.agentic.pipeline.reward import RewardDomain
from relax.agentic.pipeline.runtime import (
    BackendGenerateResult,
    RuntimeDomain,
    SGLangBackendAdapter,
    _build_session_specs,
)
from relax.agentic.pipeline.transfer import TransferBatch, TransferDomain
from relax.agentic.session import service as service_mod
from relax.agentic.session.admission import (
    AdmissionAction,
    AdmissionReason,
    BudgetState,
    WorkerSnapshot,
    compute_reservation_tokens,
)
from relax.agentic.session.admission_coordinator import (
    AdmissionCoordinator,
    RayAdmissionClient,
    _parse_engine_kv_gauges,
)
from relax.agentic.session.service import (
    AgenticChatRequestError,
    AgenticSessionShard,
    GroupOwnership,
    ResidentGroup,
    _normalized_chat_request,
    _openai_token_logprobs_payload,
    _SessionRecord,
    _SessionResultCell,
)
from relax.agentic.session.state import InflightRequest, RequestKind, SessionForest, check_messages
from relax.engine.lora_versions.manager import SessionKey
from relax.utils.types import Sample
from tests.cpu.engine.lora_versions.test_manager import publish
from tests.cpu.engine.lora_versions.test_runtime import host_with_version, remote


if TYPE_CHECKING:
    from pathlib import Path


# ``relax.agentic.rollout`` only needs this logging helper at import time. Keep
# the agentic unit tests collectible in environments without the optional
# SGLang backend, while avoiding a process-wide stub after this import.
_rollout_module_name = "relax.distributed.ray.rollout"
_existing_rollout_module = sys.modules.get(_rollout_module_name)
if _existing_rollout_module is None:
    _rollout_module_stub = ModuleType(_rollout_module_name)
    _rollout_module_stub._log_rollout_data = MagicMock()
    _rollout_module_stub.get_local_rollout_manager = lambda: SimpleNamespace(training_weight_updating=False)
    sys.modules[_rollout_module_name] = _rollout_module_stub
try:
    from relax.agentic.rollout import AgenticResidentPipeline, _StepContext  # noqa: E402
finally:
    if _existing_rollout_module is None:
        sys.modules.pop(_rollout_module_name, None)


def _runtime_args(**overrides):
    base = {
        "use_opd": False,
        "opd_student_eos_token_id": None,
        "opd_teacher_delta_dir": None,
        "opd_teacher_eos_token_id": None,
        "opd_teacher_response_prefix_token_ids": None,
        "agent_command": "python -c 'pass'",
        "agent_cwd": None,
        "agent_env": [],
        "agentic_custom_advantage_path": None,
        "agentic_native_replay_dir": None,
        "agentic_program_admission": False,
        "agentic_runtime_groups": None,
        "agentic_prepare_groups": 16,
        "hf_checkpoint": "/tmp/relax-test-model",
        "mm_processor_pool_size": 0,
        "rollout_batch_size": 2,
        "n_samples_per_prompt": 2,
        "over_sampling_batch_size": None,
        "rollout_max_context_len": 4096,
        "rollout_max_response_len": 128,
        "rollout_temperature": 1.0,
        "rollout_top_p": 1.0,
        "rollout_top_k": -1,
        "rollout_stop": None,
        "rollout_stop_token_ids": None,
        "rollout_skip_special_tokens": False,
        "group_rm": False,
        "reward_max_concurrency": None,
        "reward_num_workers": 16,
        "reward_key": None,
        "rm_type": None,
        "rm_type_infer": False,
        "rm_type_fallback": None,
        "disable_eval_async_judge": False,
        "defer_reward_to_post_process": False,
        "partial_rollout": False,
        "fully_async": False,
        "offload_rollout": False,
        "max_staleness": 0,
        "colocate": True,
        "global_batch_size": 2,
        "num_iters_per_train_update": 1,
        "train_backend": "megatron",
        "use_dynamic_batch_size": False,
        "custom_reward_post_process_path": None,
    }
    base.update(overrides)
    if base["over_sampling_batch_size"] is None:
        base["over_sampling_batch_size"] = base["rollout_batch_size"]
    return SimpleNamespace(**base)


@pytest.mark.parametrize("rollout_mode", ["train", "eval"])
async def test_reward_domain_delegates_sample_reward_to_executor(monkeypatch, rollout_mode) -> None:
    calls: list[tuple[Sample, bool]] = []

    async def fake_async_rm(args, sample, *, evaluation):
        del args
        calls.append((sample, evaluation))
        return 1.0

    monkeypatch.setattr("relax.agentic.pipeline.reward.async_rm", fake_async_rm)
    reward_domain = RewardDomain(
        args=_runtime_args(reward_max_concurrency=1),
        rollout_mode=rollout_mode,
        group_filter=None,
    )
    sample = Sample(index=0, group_index=0, session_id="sample-0", metadata={})

    await reward_domain._score_sample(sample)

    assert calls == [(sample, rollout_mode == "eval")]
    assert sample.reward == 1.0


async def test_resident_genrm_reports_call_once_in_completion_window(monkeypatch) -> None:
    from relax.engine.rollout.base_types import RolloutFnTrainOutput
    from relax.utils.genrm_client import GenRMClient

    args = _runtime_args(
        num_rollout=3,
        partial_rollout=True,
        agentic_prelaunch=False,
        sglang_profile=False,
        debug_rollout_only=False,
        use_dynamic_global_batch_size=False,
    )
    runtime = MagicMock(teacher_routing_enabled=False, collect_first_request_metrics=AsyncMock(return_value={}))
    reward = RewardDomain(args, "train", None)
    pipeline = AgenticResidentPipeline(args, MagicMock(), runtime, reward, TransferDomain(args=args), None)
    monkeypatch.setattr("relax.agentic.rollout._log_rollout_data", MagicMock())

    started = asyncio.Event()
    finish = asyncio.Event()

    async def respond(request):
        started.set()
        await finish.wait()
        return httpx.Response(200, json={"response": "1"})

    async def score(args, sample, *, evaluation):
        return float(await client.generate([]))

    pending = None

    async def run_groups(context):
        nonlocal pending
        if context.rollout_id == 0:
            pending = asyncio.create_task(reward._score_sample(Sample()))
            await started.wait()
        return RolloutFnTrainOutput(samples=[])

    monkeypatch.setattr("relax.agentic.pipeline.reward.async_rm", score)
    monkeypatch.setattr(pipeline, "_run_rollout_step", run_groups)
    client = object.__new__(GenRMClient)
    client.service_url = "http://judge.test"
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport_client:
        client._async_client = transport_client
        first = await asyncio.wait_for(pipeline.run_step(0), timeout=5)
        # Complete between steps, then run an independent evaluation before reporting.
        finish.set()
        await pending
        await RewardDomain(args, "eval", None)._score_sample(Sample())
        second = await pipeline.run_step(1)
        third = await pipeline.run_step(2)

    assert "perf/genrm_calls/sum" not in first.metrics
    assert second.metrics["perf/genrm_calls/sum"] == 1
    assert second.metrics["perf/genrm_attempts/sum"] == 1
    assert second.metrics["perf/genrm_time/sum"] == second.metrics["perf/genrm_time/mean"]
    assert "perf/genrm_calls/sum" not in third.metrics


@pytest.mark.parametrize("cancel", [False, True], ids=["across_steps", "cancel"])
async def test_resident_teacher_tracks_original_session(monkeypatch, cancel) -> None:
    from relax.utils.opd.opd_main_worker import LogprobResponse

    args = _runtime_args(
        rollout_global_dataset=True,
        use_opd=True,
        opd_type="sglang",
        opd_token_selection="student_sampled",
        opd_teacher_key="domain",
        opd_teacher_routes_map={"A": ["http://a"], "B": ["http://b"]},
        opd_teacher_timeout_s=10,
        rollout_batch_size=1,
        over_sampling_batch_size=2,
        n_samples_per_prompt=2 if cancel else 1,
        partial_rollout=True,
        group_rm=True,
        num_rollout=2,
        agentic_prelaunch=False,
        use_dynamic_global_batch_size=False,
        debug_rollout_only=False,
        save_debug_rollout_data=None,
        opd_student_eos_token_id=None,
        opd_teacher_delta_dir=None,
        opd_teacher_eos_token_id=None,
        opd_teacher_response_prefix_token_ids=None,
        opd_teacher_prompt_key=None,
        opd_teacher_image_key=None,
    )
    args.sglang_profile = False
    shard = runtime_mod._SessionShardBinding("shard", MagicMock())
    runtime = RuntimeDomain(args, "train", [shard], 2)
    monkeypatch.setattr(runtime, "_start_shard_observers", lambda: None)
    shard.handle.pause_generation.remote = AsyncMock(return_value=0)
    shard.handle.trim_memory.remote = AsyncMock()
    shard.handle.release_group.remote = AsyncMock()
    prepare = PrepareDomain("train", None, runtime)
    monkeypatch.setattr(prepare, "fill", lambda demand: None)  # Use the groups prepared below.
    reward = RewardDomain(args, "train", None)
    monkeypatch.setattr(reward, "score_group", AsyncMock())
    pipeline = AgenticResidentPipeline(args, prepare, runtime, reward, TransferDomain(args=args), None)
    monkeypatch.setattr("relax.agentic.rollout._transfer_batch_to_data_system", AsyncMock())
    monkeypatch.setattr("relax.agentic.rollout._log_rollout_data", MagicMock())
    specs = {}

    def counts(metrics, teacher):
        prefix = f"mopd/by_teacher/{teacher}/"
        return metrics[prefix + "responses"], metrics[prefix + "awaiting_submission"]

    async def start_group(mode, teacher, session_specs, *, startup_metrics_scope: str):
        assert all(spec.metadata["teacher_id"] == teacher for spec in session_specs)
        specs[teacher] = session_specs[0]
        shard.group_streams[teacher].first_request_barrier.set_result(True)

    def export(teacher, answers):
        spec = specs[teacher]
        forest, prompt = _forest_with_initial_obs(
            session_id=spec.session_id,
            index=spec.index,
            metadata=spec.metadata,
            messages=spec.input_payload["messages"],
            train_token_delta=_chars("q"),
            rollout_token_delta=_chars("q"),
        )
        rows = []
        for answer, fields in answers:
            leaf = forest.append_resp(
                parent_state_hash=prompt.state_hash,
                rollout_id=0,
                abort_count=0,
                messages_delta=[{"role": "assistant", "content": answer}],
                token_delta=_chars(answer),
                logprob_delta=[-1.0],
                export_metadata_patch=fields,
            )
            row = forest.build_sample(leaf_state_hash=leaf.state_hash, tokenizer=_FakeTokenizer())
            rows.append(SampleExport(answer, row))
        shard.group_streams[teacher].session_results[0].completion.set_result(SessionExport(tuple(rows)))

    async def resume_generation(rollout_id):
        if rollout_id == 1:
            export("B", [("z", {})])
        return 0

    async def lease_group(teacher, rollout_id):
        size = args.n_samples_per_prompt
        assert counts(pipeline.snapshot()["teacher_responses"], teacher) == (size, size)
        if teacher == "A" and not cancel:
            export("A", [("x", {"turn_index": 0}), ("y", {"outcome": "won"})])

    async def post(session, url, payload, row, tag, expected_ids):
        teacher = row.metadata["teacher_id"]
        assert url == f"http://{teacher.lower()}"
        assert counts(pipeline.snapshot()["teacher_responses"], teacher) == (1, 0)
        score = {"x": -0.25, "y": -0.75, "z": -0.5}[row.response]
        token_logprobs = [[None, row.tokens[0]], [score, row.tokens[1]]]
        return LogprobResponse({"meta_info": {"input_token_logprobs": token_logprobs}})

    shard.handle.start_group.remote = start_group
    shard.handle.lease_group.remote = AsyncMock(side_effect=lease_group)
    shard.handle.resume_generation.remote = resume_generation
    monkeypatch.setattr(pipeline._opd_manager, "_post_logprob", post)
    groups = {"A": [0, None]} if cancel else {"A": [0], "B": [1]}
    for teacher, indices in groups.items():
        samples = [Sample(index=i, prompt="q", metadata={"data_source": "math", "domain": teacher}) for i in indices]
        prepare._start_prepare(GroupInput(teacher, samples))
    await asyncio.gather(*prepare._warming_prepare_tasks)
    assert counts(pipeline.snapshot()["teacher_responses"], "A") == (0, 0)

    if cancel:
        await pipeline._lease_prepared_groups(_StepContext(rollout_id=0, final_backfill=False))
        shard.handle.lease_group.remote.assert_awaited_once_with("A", 0)
        await pipeline._cancel_active_group_tasks()
        assert counts(pipeline.snapshot()["teacher_responses"], "A") == (2, 0)
        return

    first = await asyncio.wait_for(pipeline.run_step(0), timeout=5)
    assert counts(first.metrics, "A") == (1, 0)
    assert counts(first.metrics, "B") == (1, 1)
    x, y = first.samples[0]
    assert x.session_id == y.session_id == specs["A"].session_id
    assert x.metadata["turn_index"] == 0 and y.metadata["outcome"] == "won"
    assert [x.teacher_log_probs, y.teacher_log_probs] == [[-0.25], [-0.75]]

    second = await asyncio.wait_for(pipeline.run_step(1), timeout=5)
    assert counts(second.metrics, "A") == (0, 0)
    assert counts(second.metrics, "B") == (1, 0)
    assert second.samples[0][0].teacher_log_probs == [-0.5]


@pytest.mark.parametrize("rollout_mode", ["train", "eval"])
async def test_reward_domain_delegates_group_reward_to_executor(monkeypatch, rollout_mode) -> None:
    calls: list[tuple[list[Sample], bool]] = []

    async def fake_batched_async_rm(args, samples, *, evaluation):
        del args
        calls.append((samples, evaluation))
        return [float(sample.index) for sample in samples]

    monkeypatch.setattr("relax.agentic.pipeline.reward.batched_async_rm", fake_batched_async_rm)
    reward_domain = RewardDomain(
        args=_runtime_args(group_rm=True, reward_max_concurrency=1),
        rollout_mode=rollout_mode,
        group_filter=None,
    )
    samples = [Sample(index=index, group_index=0, session_id=f"sample-{index}", metadata={}) for index in range(3)]
    group = GroupExport(
        group_id="group-reward",
        sessions=tuple(SessionExport(exports=(SampleExport(name=None, sample=sample),)) for sample in samples),
    )

    await reward_domain.score_group(group)

    assert calls == [(samples, rollout_mode == "eval")]
    assert [sample.reward for sample in samples] == [0.0, 1.0, 2.0]


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(ch) for ch in str(text)]

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


def _chars(text: str) -> list[int]:
    return [ord(ch) for ch in text]


def _forest_with_initial_obs(
    *,
    session_id: str,
    messages: list[dict[str, Any]],
    train_token_delta: list[int],
    rollout_token_delta: list[int],
    rollout_id: int = 0,
    metadata: dict[str, Any] | None = None,
    group_index: int | None = None,
    index: int | None = None,
    label: str | None = None,
    train_metadata: dict[str, Any] | None = None,
):
    forest = SessionForest.create_empty(
        session_id=session_id,
        group_index=group_index,
        index=index,
        label=label,
        train_metadata=train_metadata,
        metadata=metadata,
    )
    initial_obs = forest.append_obs(
        parent_state_hash=forest.root_state_hash,
        rollout_id=rollout_id,
        abort_count=0,
        messages_delta=check_messages(messages),
        train_token_delta=list(train_token_delta),
        rollout_token_delta=list(rollout_token_delta),
    )
    return forest, initial_obs


def test_session_parent_match_canonicalizes_python_typescript_tool_arguments() -> None:
    def tool_call_message(arguments: str) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "run", "arguments": arguments},
                }
            ],
        }

    system_message = {"role": "system", "content": "Use tools."}
    user_message = {"role": "user", "content": "Run the tool"}
    python_arguments = json.dumps({"c": "d", "a": "b"})
    typescript_arguments = '{"a":"b","c":"d"}'

    forest, observation = _forest_with_initial_obs(
        session_id="python-typescript-tool-arguments",
        messages=[system_message, user_message],
        train_token_delta=[1, 2],
        rollout_token_delta=[1, 2],
    )
    response = forest.append_resp(
        parent_state_hash=observation.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=check_messages([tool_call_message(python_arguments)]),
        token_delta=[3],
        logprob_delta=[-0.1],
    )
    tool_result = {"role": "tool", "tool_call_id": "call-1", "content": "done"}
    replayed_messages = check_messages(
        [system_message, user_message, tool_call_message(typescript_arguments), tool_result]
    )

    parent, unmatched = AgenticSessionShard._match_parent_state(
        forest=forest,
        messages=replayed_messages,
        tools=[],
        chat_template_kwargs={},
    )

    assert python_arguments == '{"c": "d", "a": "b"}'
    assert forest.full_messages(response.state_hash)[-1]["tool_calls"][0]["function"]["arguments"] == (
        typescript_arguments
    )
    assert parent is response
    assert unmatched == [tool_result]


def _group_export(group_id: str, *, row_count: int = 2) -> GroupExport:
    exports = tuple(
        SampleExport(
            name=f"{group_id}/row-{row_number}",
            sample=Sample(response=f"message-{row_number}", reward=1.0, metadata={}),
        )
        for row_number in range(row_count)
    )
    return GroupExport(
        group_id=group_id,
        sessions=(SessionExport(exports=exports),),
    )


def _transfer_args(**overrides: Any) -> Namespace:
    args = {
        "use_opd": False,
        "fully_async": False,
        "partial_rollout": False,
        "use_dynamic_global_batch_size": False,
        "colocate": True,
        "rollout_batch_size": 8,
        "over_sampling_batch_size": 8,
        "global_batch_size": 16,
        "num_iters_per_train_update": 4,
        "n_samples_per_prompt": 2,
        "agentic_custom_advantage_path": None,
        "use_dynamic_batch_size": False,
        "custom_reward_post_process_path": None,
    }
    args.update(overrides)
    return Namespace(**args)


class _RecordingTransferQueue:
    def __init__(self) -> None:
        self.received: list[tuple[tuple[GroupExport, ...], int, bool]] = []
        self.release_writes = asyncio.Event()

    async def async_put(self, *, data: tuple[GroupExport, ...], partition_id: int, is_last: bool) -> None:
        self.received.append((data, partition_id, is_last))
        await self.release_writes.wait()


def _submit_batches(
    sink: _RecordingTransferQueue,
    *batches: TransferBatch,
) -> list[asyncio.Task[None]]:
    return [
        asyncio.create_task(sink.async_put(data=groups, partition_id=partition_id, is_last=is_last))
        for partition_id, groups, is_last in batches
    ]


async def _wait_until(predicate) -> None:
    for _ in range(100):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not become true")


def _runtime_result_stream(*session_ids: str):
    loop = asyncio.get_running_loop()
    results = tuple(runtime_mod._SessionResultRef(session_id, loop.create_future()) for session_id in session_ids)
    take_session_results = AsyncMock()
    shard = SimpleNamespace(handle=SimpleNamespace(take_session_results=SimpleNamespace(remote=take_session_results)))
    barrier = loop.create_future()
    stream = runtime_mod.RuntimeGroupStream("group", shard, barrier, results)
    return stream, results, take_session_results


@pytest.mark.parametrize("drop_first", [False, True])
async def test_take_session_results_prioritizes_error_over_controlled_drop(drop_first) -> None:
    stream, results, take_session_results = _runtime_result_stream("session-0", "session-1")
    group_error = RuntimeGroupError("prepare failed")
    take_session_results.return_value = (None, group_error) if drop_first else (group_error, None)

    await runtime_mod._take_session_results(stream, results)

    with pytest.raises(RuntimeGroupError, match="prepare failed"):
        stream.first_request_barrier.result()
    for result, outcome in zip(results, take_session_results.return_value, strict=True):
        if outcome is None:
            assert result.completion.result() is None
        else:
            with pytest.raises(RuntimeGroupError, match="prepare failed"):
                result.completion.result()


def test_session_forest_build_sample_and_session_spec() -> None:
    forest, initial_obs = _forest_with_initial_obs(
        session_id="sess-build",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        train_token_delta=_chars("hello"),
        rollout_token_delta=_chars("hello"),
        rollout_id=11,
        group_index=3,
        index=7,
        label="lab",
        train_metadata={"loss": "grpo"},
        metadata={"seed_stage": "bootstrap"},
    )
    response_kwargs = {
        "parent_state_hash": initial_obs.state_hash,
        "rollout_id": 11,
        "abort_count": 0,
        "messages_delta": [{"role": "assistant", "content": [{"type": "text", "text": "ok"}]}],
        "token_delta": _chars("ok"),
        "logprob_delta": [-0.1, -0.2],
        "status": "completed",
        "export_metadata_patch": {"request_id": "req-build", "base_state_hash": initial_obs.state_hash},
    }
    leaf = forest.append_resp(**response_kwargs)
    duplicate_leaf = forest.append_resp(**response_kwargs)
    assert duplicate_leaf.state_hash == leaf.state_hash
    assert forest.export_leaf_hashes() == [leaf.state_hash]
    sample = forest.build_sample(leaf_state_hash=leaf.state_hash, tokenizer=_FakeTokenizer())
    assert (sample.prompt, sample.response, sample.group_index, sample.index) == ("hello", "ok", 3, 7)
    assert sample.train_metadata == {"loss": "grpo"}
    assert sample.metadata["agentic_trace"]["turn_count"] == 1
    sample.sampling_params = {"temperature": 0.2}
    (session_spec,) = _build_session_specs(
        [sample],
        session_ids=["sess-build"],
        include_input_payload=True,
    )
    assert (session_spec.session_id, session_spec.group_index, session_spec.index, session_spec.train_metadata) == (
        "sess-build",
        3,
        7,
        {"loss": "grpo"},
    )
    assert session_spec.sampling_params == {"temperature": 0.2}
    assert session_spec.input_payload["messages"] == [{"role": "user", "content": "hello"}]


def test_score_centering_forest_preserves_multiturn_and_branch_candidates() -> None:
    forest, initial_obs = _forest_with_initial_obs(
        session_id="sc-branches",
        messages=[{"role": "user", "content": "prompt"}],
        train_token_delta=[10, 11],
        rollout_token_delta=[10, 11],
    )
    first = forest.append_resp(
        parent_state_hash=initial_obs.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "a"}],
        token_delta=[97],
        logprob_delta=[0.0],
        topk_token_ids_delta=np.array([[97, -1]], dtype=np.int32),
        topk_logprob_delta=np.array([[0.0, -np.inf]], dtype=np.float32),
        topk_support_complete_delta=np.array([True]),
    )
    observation = forest.append_obs(
        parent_state_hash=first.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "tool", "tool_call_id": "call", "content": "ok"}],
        train_token_delta=[20, 21],
        rollout_token_delta=[20, 21],
    )
    for token in (98, 99):
        leaf = forest.append_resp(
            parent_state_hash=observation.state_hash,
            rollout_id=1,
            abort_count=1,
            messages_delta=[{"role": "assistant", "content": chr(token)}],
            token_delta=[token],
            logprob_delta=[-0.5],
            topk_token_ids_delta=np.array([[token, 100]], dtype=np.int32),
            topk_logprob_delta=np.array([[-0.5, -2.5]], dtype=np.float32),
        )
        sample = forest.build_sample(leaf_state_hash=leaf.state_hash, tokenizer=_FakeTokenizer())
        assert sample.tokens == [10, 11, 97, 20, 21, token]
        assert sample.loss_mask == [1, 0, 0, 1]
        assert sample.rollout_log_probs == [0.0, 0.0, 0.0, -0.5]
        np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[97, -1], [-1, -1], [-1, -1], [token, 100]])
        np.testing.assert_array_equal(
            sample.rollout_topk_log_probs, [[0.0, -np.inf], [-np.inf, -np.inf], [-np.inf, -np.inf], [-0.5, -2.5]]
        )
        np.testing.assert_array_equal(sample.rollout_topk_support_complete, [True, False, False, False])


async def test_prepare_gate_defers_unstarted_groups_and_adhoc_refills_current_gap() -> None:
    handle = SimpleNamespace(
        start_group=SimpleNamespace(remote=AsyncMock()),
        drop_group=SimpleNamespace(remote=AsyncMock()),
    )
    shard = SimpleNamespace(actor_name="shard", handle=handle, group_streams={}, next_session_number=0)
    runtime = RuntimeDomain(
        Namespace(
            use_opd=False,
            agent_env=[],
            train_backend="megatron",
            rollout_global_dataset=False,
            agentic_runtime_groups=None,
            agentic_prepare_groups=16,
        ),
        "train",
        [shard],
        concurrency=2,
    )

    async def exit_before_first_ir(_mode: str, group_id: str, _requests: Any, *, startup_metrics_scope: str) -> None:
        stream = shard.group_streams[group_id]
        stream.first_request_barrier.set_result(False)
        for result in stream.session_results:
            result.completion.set_result(None)

    handle.start_group.remote.side_effect = exit_before_first_ir
    first = GroupInput("first", [Sample(group_index=0, index=0)])
    second = GroupInput("second", [Sample(group_index=1, index=1)])
    prepare = PrepareDomain("train", None, runtime)
    prepare.set_progress_callback(lambda: None)
    prepare.open_step(prelaunch_next_step=False)

    with (
        patch.object(runtime, "_start_shard_observers"),
        patch("relax.agentic.pipeline.runtime.logger.warning") as warning,
    ):
        prepare._start_prepare(first)
        prepare._start_prepare(second)
        prepare.close_step()
        assert list(prepare._pending_group_inputs) == [first, second]

        prepare.fill(2)
        assert not prepare._pending_group_inputs
        await asyncio.gather(*tuple(prepare._warming_prepare_tasks))
        await asyncio.sleep(0)

    streams = prepare.take_ready(2)
    assert len(streams) == 2
    for stream, _teacher, _keys in streams:
        assert await runtime.collect_group(stream) is None
    await asyncio.gather(*tuple(runtime._cleanup_tasks))
    assert handle.start_group.remote.await_count == 2
    handle.drop_group.remote.assert_any_await("first", reason=None)
    handle.drop_group.remote.assert_any_await("second", reason=None)
    assert runtime.resident_group_count == 0
    assert warning.call_count == 0
    assert not prepare._warming_prepare_tasks
    assert not prepare._ready_prepare_tasks


async def test_cancelled_group_export_releases_shard_ownership(monkeypatch):
    handle = SimpleNamespace(drop_group=SimpleNamespace(remote=AsyncMock()))
    shard = SimpleNamespace(actor_name="shard", handle=handle, group_streams={})
    runtime = RuntimeDomain(
        Namespace(
            use_opd=False,
            agent_env=[],
            train_backend="megatron",
            rollout_global_dataset=False,
            agentic_runtime_groups=None,
            agentic_prepare_groups=16,
        ),
        "train",
        [shard],
        concurrency=1,
    )
    loop = asyncio.get_running_loop()
    barrier = loop.create_future()
    barrier.set_result(True)
    completion = loop.create_future()
    completion.set_result(SessionExport((SampleExport(name=None, sample=Sample(index=0)),)))
    stream = runtime_mod.RuntimeGroupStream(
        group_id="group",
        shard=shard,
        first_request_barrier=barrier,
        session_results=(runtime_mod._SessionResultRef("session", completion),),
    )
    shard.group_streams[stream.group_id] = stream
    await runtime._resident_group_permits.acquire()
    release = runtime._release_shard_group
    slot_released = asyncio.Event()

    async def wait_after_release(stream):
        await release(stream)
        slot_released.set()
        await asyncio.Future()

    monkeypatch.setattr(runtime, "_release_shard_group", wait_after_release)
    collector = asyncio.create_task(runtime.collect_group(stream))
    await slot_released.wait()
    collector.cancel()
    with pytest.raises(asyncio.CancelledError):
        await collector
    await asyncio.gather(*tuple(runtime._cleanup_tasks))
    handle.drop_group.remote.assert_awaited_once_with(stream.group_id, reason=None)


def test_chat_request_validation_and_logprob_payload() -> None:
    normalized = _normalized_chat_request({"messages": [{"role": "user", "content": "hello"}], "logprobs": True})
    assert normalized["logprobs"] is True

    with pytest.raises(AgenticChatRequestError, match="logprobs must be a boolean"):
        _normalized_chat_request({"messages": [{"role": "user", "content": "hello"}], "logprobs": "true"})

    payload = _openai_token_logprobs_payload(
        tokenizer=_FakeTokenizer(),
        token_ids=_chars("ok"),
        token_logprobs=[-0.1, -0.2],
    )
    assert payload["content"][1]["logprob"] == -0.2


@pytest.mark.parametrize(
    ("abort_count", "resumed", "protected_threshold", "expected_kind"),
    [
        (0, False, None, RequestKind.FRESH),
        (0, True, None, RequestKind.RESUMED),
        (1, False, None, RequestKind.RESUMED),
        (2, True, 2, RequestKind.PROTECTED),
    ],
)
def test_partial_resume_request_kind(
    abort_count: int,
    resumed: bool,
    protected_threshold: int | None,
    expected_kind: RequestKind,
) -> None:
    assert (
        SessionForest.resolve_request_kind(
            abort_count=abort_count,
            resumed=resumed,
            protected_abort_count_threshold=protected_threshold,
        )
        is expected_kind
    )


@pytest.mark.parametrize(
    (
        "fully_async",
        "final_backfill",
        "training_weight_updating",
        "debt",
        "previous_debt",
        "interrupted_count",
        "max_staleness",
        "expected",
    ),
    [
        (False, False, False, 0, 0, 0, 1, True),
        (False, False, True, 2, 0, 2, 1, False),
        (True, False, False, 2, 0, 2, 1, False),
        (True, False, True, 2, 0, 2, 1, True),
        (True, False, True, 2, 1, 2, 1, False),
        (True, False, True, 3, 0, 2, 1, False),
        (True, True, True, 2, 0, 2, 1, False),
        (True, False, True, 2, 0, 2, 0, False),
    ],
)
def test_finish_eligibility_uses_physical_debt_and_interrupted_resident_groups(
    fully_async: bool,
    final_backfill: bool,
    training_weight_updating: bool,
    debt: int,
    previous_debt: int,
    interrupted_count: int,
    max_staleness: int,
    expected: bool,
) -> None:
    pipeline = object.__new__(AgenticResidentPipeline)
    pipeline.args = SimpleNamespace(fully_async=fully_async, max_staleness=max_staleness)
    pipeline.transfer_domain = SimpleNamespace(total_debt=debt, previous_debt=previous_debt)
    pipeline.runtime_domain = SimpleNamespace(interrupted_group_ids=tuple(range(interrupted_count)))

    manager = SimpleNamespace(training_weight_updating=training_weight_updating)
    with patch("relax.agentic.rollout.get_local_rollout_manager", return_value=manager) as get_manager:
        assert pipeline._step_can_close(_StepContext(rollout_id=3, final_backfill=final_backfill)) is expected

    if debt == 0 or not fully_async or final_backfill or max_staleness == 0:
        get_manager.assert_not_called()
    else:
        get_manager.assert_called_once_with()


def test_zero_staleness_keeps_generation_open_until_partition_is_complete() -> None:
    pipeline = object.__new__(AgenticResidentPipeline)
    pipeline.args = SimpleNamespace(fully_async=True, max_staleness=0)
    pipeline.transfer_domain = SimpleNamespace(total_debt=1, previous_debt=0)
    pipeline.runtime_domain = SimpleNamespace(interrupted_group_ids=("tool-idle-group",))
    context = _StepContext(rollout_id=0, final_backfill=False)
    manager = SimpleNamespace(training_weight_updating=True)
    with patch("relax.agentic.rollout.get_local_rollout_manager", return_value=manager) as get_manager:
        assert not pipeline._step_can_close(context)
        pipeline.transfer_domain.total_debt = 0
        assert pipeline._step_can_close(context)
    get_manager.assert_not_called()


def test_runtime_gap_counts_current_debt_oversampling_and_resident_tail() -> None:
    pipeline = object.__new__(AgenticResidentPipeline)
    pipeline.args = SimpleNamespace(over_sampling_batch_size=6, rollout_batch_size=4, agentic_runtime_groups=None)
    pipeline.transfer_domain = SimpleNamespace(total_debt=3)
    pipeline._active_group_tasks = [object()]
    pipeline._finalized_groups = deque([object()])

    assert pipeline._runtime_group_gap(_StepContext(rollout_id=3, final_backfill=False)) == 3
    assert pipeline._runtime_group_gap(_StepContext(rollout_id=4, final_backfill=True)) == 1


def test_transfer_batch_waterline_follows_fully_async_mode() -> None:
    cases = (
        (False, True, 8),
        (False, False, 8),
        (True, True, 2),
        (True, False, 2),
    )
    for fully_async, colocate, expected_group_count in cases:
        transfer = TransferDomain(args=_transfer_args(fully_async=fully_async, colocate=colocate))
        assert transfer._transfer_batch_group_count == expected_group_count


@pytest.mark.parametrize("fully_async,dynamic", [(True, True), (True, False), (False, True)])
def test_streaming_transfer_releases_first_complete_group_without_closing_gbs(fully_async, dynamic) -> None:
    args = _transfer_args(
        offload_rollout=False,
        fully_async=fully_async,
        use_dynamic_batch_size=dynamic,
        global_batch_size=512,
        num_iters_per_train_update=1,
        n_samples_per_prompt=8,
        rollout_batch_size=64,
    )
    transfer = TransferDomain(args=args)
    transfer.open_partition(0, target_groups=64)
    group = _group_export("first", row_count=11)
    transfer.accept(group)
    batches = transfer.detach_ready_batches()
    if not (fully_async and dynamic):
        assert batches == ()
        return
    assert batches == ((0, (group,), False),)
    assert transfer.total_debt == 63
    assert args.global_batch_size == 512
    assert args.num_iters_per_train_update == 1
    assert transfer.detach_ready_batches() == ()
    for number in range(1, 64):
        next_group = _group_export(str(number))
        transfer.accept(next_group)
        assert transfer.detach_ready_batches() == ((0, (next_group,), number == 63),)
    assert transfer.total_debt == 0


def test_streaming_transfer_backfills_previous_partition_before_current() -> None:
    transfer = TransferDomain(args=_transfer_args(fully_async=True, use_dynamic_batch_size=True))
    transfer.open_partition(0, target_groups=2)
    first = _group_export("first")
    transfer.accept(first)
    assert transfer.detach_ready_batches() == ((0, (first,), False),)
    transfer.open_partition(1, target_groups=1)
    backfill = _group_export("backfill", row_count=5)
    transfer.accept(backfill)
    assert transfer.detach_ready_batches() == ((0, (backfill,), True),)
    current = _group_export("current")
    transfer.accept(current)
    assert transfer.detach_ready_batches() == ((1, (current,), True),)


async def test_streaming_eos_waits_for_prior_write_before_entering_transfer(monkeypatch) -> None:
    pipeline = object.__new__(AgenticResidentPipeline)
    pipeline.args = _transfer_args()
    pipeline._changed = asyncio.Event()
    entered = []
    release_first = asyncio.Event()
    context = _StepContext(rollout_id=0, final_backfill=False)

    async def transfer(context, partition_id, groups, is_last):
        entered.append((partition_id, is_last))
        if not is_last:
            await release_first.wait()

    monkeypatch.setattr(pipeline, "_transfer_and_record", transfer)
    pipeline._submit_tq_batch(context, (0, (_group_export("first"),), False))
    await _wait_until(lambda: entered == [(0, False)])
    pipeline._submit_tq_batch(context, (0, (_group_export("last"),), True))
    await asyncio.sleep(0)
    assert entered == [(0, False)]
    release_first.set()
    await asyncio.gather(*context.tq_put_tasks)
    assert entered == [(0, False), (0, True)]


def test_dynamic_global_requires_partial_oversampling() -> None:
    invalid_overrides = (
        {"partial_rollout": False},
        {"fully_async": True},
        {"over_sampling_batch_size": 4},
    )
    for overrides in invalid_overrides:
        args = _transfer_args(
            partial_rollout=True,
            use_dynamic_global_batch_size=True,
            rollout_batch_size=4,
            over_sampling_batch_size=8,
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        with pytest.raises(ValueError, match="requires partial rollout and over-sampling"):
            TransferDomain(args=args)


async def test_transfer_fifo_routes_groups_by_arrival_and_preserves_physical_rows() -> None:
    sink = _RecordingTransferQueue()
    transfer = TransferDomain(args=_transfer_args(fully_async=True, rollout_batch_size=2))
    transfer.open_partition(30, target_groups=2)
    transfer.open_partition(31, target_groups=1)

    first_group = _group_export("later-step/group-z", row_count=3)
    transfer.accept(first_group)
    tasks = _submit_batches(sink, *transfer.detach_ready_batches())
    second_group = _group_export("earlier-step/group-a")
    transfer.accept(second_group)
    tasks.extend(_submit_batches(sink, *transfer.detach_ready_batches()))
    transfer.accept(_group_export("unrelated/group-m"))
    tasks.extend(_submit_batches(sink, *transfer.detach_ready_batches()))
    assert transfer.total_debt == 0
    await _wait_until(lambda: len(sink.received) == 2)
    received_groups, partition_id, is_last = sink.received[0]
    assert received_groups == (first_group, second_group)
    assert partition_id == 30
    assert is_last
    assert [export.name for session in received_groups[0].sessions for export in session.exports] == [
        f"later-step/group-z/row-{row_number}" for row_number in range(3)
    ]

    sink.release_writes.set()
    tasks.extend(_submit_batches(sink, *transfer.flush_batches()))
    await asyncio.gather(*tasks)
    transfer.release_finished_partitions()

    assert [group.group_id for groups, _partition_id, _is_last in sink.received for group in groups] == [
        "later-step/group-z",
        "earlier-step/group-a",
        "unrelated/group-m",
    ]
    assert [is_last for _groups, _partition_id, is_last in sink.received] == [True, True]


def test_transfer_is_last_only_when_partition_target_is_met() -> None:
    transfer = TransferDomain(args=_transfer_args(fully_async=True, rollout_batch_size=2))
    transfer.open_partition(40, target_groups=4)

    transfer.accept(_group_export("group-0"))
    transfer.accept(_group_export("group-1"))
    first_batch = transfer.detach_ready_batches()
    assert len(first_batch) == 1
    assert first_batch[0][2] is False
    assert transfer.total_debt == 2

    transfer.accept(_group_export("group-2"))
    transfer.accept(_group_export("group-3"))
    second_batch = transfer.detach_ready_batches()
    assert len(second_batch) == 1
    assert second_batch[0][2] is True
    assert transfer.total_debt == 0


def test_oversampling_surplus_extends_and_seals_dynamic_partition() -> None:
    transfer = TransferDomain(
        args=_transfer_args(
            partial_rollout=True,
            use_dynamic_global_batch_size=True,
            rollout_batch_size=2,
            over_sampling_batch_size=4,
        )
    )
    transfer.open_partition(50, target_groups=2, accepts_surplus=True)
    transfer.accept(_group_export("base-0"))
    transfer.accept(_group_export("base-1"))
    base_batch = transfer.detach_ready_batches()
    assert [group.group_id for group in base_batch[0][1]] == ["base-0", "base-1"]
    assert base_batch[0][2] is False

    surplus_batch = transfer.finish_current_partition((_group_export("surplus-0"), _group_export("surplus-1")))
    assert [group.group_id for group in surplus_batch[0][1]] == ["surplus-0", "surplus-1"]
    assert transfer.total_debt == 0


def test_previous_partition_debt_is_derived_from_its_remaining_target() -> None:
    transfer = TransferDomain(args=_transfer_args(fully_async=True, rollout_batch_size=2, global_batch_size=32))
    transfer.open_partition(60, target_groups=4)
    for number in range(3):
        transfer.accept(_group_export(f"previous-{number}"))
    assert transfer.total_debt == 1

    transfer.open_partition(61, target_groups=4)
    assert transfer.total_debt == 5
    transfer.accept(_group_export("backfill"))
    assert transfer.total_debt == 4


def test_previous_partition_must_finish_before_a_third_partition_opens() -> None:
    transfer = TransferDomain(args=_transfer_args(rollout_batch_size=2, global_batch_size=32))
    transfer.open_partition(70, target_groups=1)
    transfer.open_partition(71, target_groups=1)

    with pytest.raises(RuntimeError, match="previous partition must be produced"):
        transfer.open_partition(72, target_groups=1)


async def test_transfer_preserves_original_sample_refs_and_training_fields() -> None:
    sink = _RecordingTransferQueue()
    sink.release_writes.set()
    transfer = TransferDomain(args=_transfer_args(colocate=False, rollout_batch_size=4, global_batch_size=32))
    transfer.open_partition(80, target_groups=2)
    first = _group_export("group-fields")
    sample = first.samples[0]
    sample.tokens = [11, 12, 13]
    sample.rollout_log_probs = [-0.1, -0.2]
    sample.multimodal_inputs = {"image": "raw"}
    sample.metadata = {"source": "test"}
    sample.train_metadata = {"loss": "policy"}
    sample.custom_advantage = [[0.3], [0.7, 0.9]]

    transfer.accept(first)
    transfer.accept(_group_export("group-tail"))
    await asyncio.gather(*_submit_batches(sink, *transfer.detach_ready_batches()))

    transferred = sink.received[0][0][0].samples[0]
    assert transferred is sample
    assert transferred.tokens == [11, 12, 13]
    assert transferred.rollout_log_probs == [-0.1, -0.2]
    assert transferred.multimodal_inputs == {"image": "raw"}
    assert transferred.metadata["source"] == "test"
    transfer_events = transferred.metadata["agentic_trace"]["events"]
    assert "transfer_buffer_enter_at" in transfer_events
    assert "transfer_enqueue_at" in transfer_events
    assert transferred.train_metadata == {"loss": "policy"}
    assert transferred.custom_advantage == [[0.3], [0.7, 0.9]]


def _backend_adapter() -> SGLangBackendAdapter:
    adapter = object.__new__(SGLangBackendAdapter)
    adapter._args = SimpleNamespace(
        advantage_estimator="grpo",
        train_backend="megatron",
        sglang_router_ip="10.0.0.1",
        sglang_router_port=8000,
        use_rollout_routing_replay=False,
        sglang_router_policy="cache_aware",
        prefill_num_servers=None,
        rollout_external=False,
        sglang_config=None,
        rollout_engine_class_path=None,
    )
    adapter._managed_http = MagicMock(spec=httpx.AsyncClient)
    adapter._requests = {}
    adapter.tokenizer = _FakeTokenizer()
    adapter.compiler = SimpleNamespace(processor=None)
    return adapter


@pytest.mark.parametrize(
    "routing_policy,native_policy,pd_policies,expected_headers",
    [
        ("consistent_hashing", None, None, {"X-SMG-Routing-Key": "s"}),
        ("manual", None, None, {"X-SMG-Routing-Key": "s"}),
        (None, "manual", None, {"X-SMG-Routing-Key": "s"}),
        ("round_robin", "manual", None, None),
        ("cache_aware", None, ("manual", "power_of_two"), {"X-SMG-Routing-Key": "s"}),
        ("cache_aware", None, (None, "consistent_hashing"), {"X-SMG-Routing-Key": "s"}),
        ("cache_aware", None, (None, "session_least_load"), {"X-SMG-Routing-Key": "s"}),
        ("manual", None, ("cache_aware", "power_of_two"), None),
        ("manual", None, ("cache_aware", None), {"X-SMG-Routing-Key": "s"}),
    ],
)
async def test_generate_preserves_history_and_routing(
    monkeypatch, routing_policy, native_policy, pd_policies, expected_headers
) -> None:
    calls = []

    async def fake_post(url, payload, headers=None, fail_fast_no_workers=False, max_retries=6):
        calls.append((url, payload, headers, fail_fast_no_workers))
        return {
            "output_ids": [4],
            "meta_info": {"id": "r", "weight_version": "7", "finish_reason": {"type": "stop"}},
        }

    monkeypatch.setattr(runtime_mod, "post", fake_post)
    adapter = _backend_adapter()
    adapter._args.sglang_router_ip = None
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = adapter._args
    await shard.set_router_address("10.0.0.1", 8000)
    await shard.set_router_address("10.0.0.1", 8000)
    with pytest.raises(RuntimeError, match="Cannot replace"):
        await shard.set_router_address("other-router", 8000)
    adapter._args.sglang_router_policy = routing_policy
    adapter._args.router_policy = native_policy
    if pd_policies is not None:
        adapter._args._sglang_router_pd_disaggregation = True
        adapter._args.router_prefill_policy, adapter._args.router_decode_policy = pd_policies
    adapter._worker_urls = AsyncMock(side_effect=AssertionError("generation must use the router"))
    result = await adapter.generate(
        input_ids=[1, 2, 3],
        sampling_params={"max_new_tokens": 4},
        session_id="s",
        request_id="r",
        fail_fast_no_workers=True,
    )

    assert len(calls) == 1
    url, payload, headers, fail_fast = calls[0]
    assert url == "http://10.0.0.1:8000/generate"
    assert payload["input_ids"] == [1, 2, 3] and payload["rid"] == "r"
    assert "session_params" not in payload
    assert "session_id" not in payload
    assert headers == expected_headers and fail_fast is True
    assert result.meta_info["weight_version"] == "7"
    adapter._worker_urls.assert_not_awaited()


async def test_generate_maps_sglang_499_to_empty_abort(monkeypatch) -> None:
    async def fake_post(*_args, **_kwargs):
        request = httpx.Request("POST", "http://test/generate")
        response = httpx.Response(
            499,
            request=request,
            json={"error": {"message": "Request request-1:0 was aborted"}},
        )
        raise httpx.HTTPStatusError("aborted", request=request, response=response)

    monkeypatch.setattr(runtime_mod, "post", fake_post)
    result = await _backend_adapter().generate(
        input_ids=[1, 2, 3],
        sampling_params={"max_new_tokens": 4},
        session_id="session-9",
        request_id="request-1:0",
    )

    assert result.finish_type == "abort"
    assert result.new_tokens == []
    assert result.new_log_probs == []
    assert result.meta_info == {}


async def test_generate_context_limit_rejections_release_wire_ids(monkeypatch):
    adapter = _backend_adapter()
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])

    async def rejected(url, payload, **_kwargs):
        request = httpx.Request("POST", url)
        response = httpx.Response(400, request=request, text="Requested token count exceeds maximum context length")
        raise httpx.HTTPStatusError("context full", request=request, response=response)

    monkeypatch.setattr(runtime_mod, "post", rejected)
    for index in range(3):
        with pytest.raises(runtime_mod.BackendContextLengthExceededError):
            await adapter.generate(
                input_ids=[1, 2, 3], sampling_params={}, session_id="session-limit", request_id=f"limit-{index}"
            )
    assert not adapter._requests


@pytest.mark.parametrize("collect_score_centering", [True, False])
async def test_generate_score_centering_candidates_are_training_only(monkeypatch, collect_score_centering) -> None:
    calls = []

    async def fake_post(url, payload, **kwargs):
        calls.append(payload)
        return {
            "output_ids": [97],
            "meta_info": {
                "output_token_logprobs": [[-1.0, 97, "a"]],
                "output_top_logprobs": [[[-1.0, 97, "a"], [-2.0, 98, "b"]]],
                "finish_reason": {"type": "stop"},
            },
        }

    monkeypatch.setattr(runtime_mod, "post", fake_post)
    adapter = _backend_adapter()
    adapter._args.advantage_estimator = "score_centering"
    adapter._args.rollout_top_logprobs_num = 2
    adapter._args.rollout_temperature = 0.7
    adapter._args.vocab_size = 96
    adapter._args.score_centering_vocab_size = 256
    result = await adapter.generate(
        input_ids=[10, 11],
        sampling_params={"temperature": 0.7, "max_new_tokens": 3},
        session_id="sc-session",
        request_id="sc-request",
        collect_score_centering=collect_score_centering,
    )
    assert result.new_tokens == [97]
    assert result.new_log_probs == [-1.0]
    if collect_score_centering:
        assert calls[0]["return_logprob"] is True
        assert calls[0]["top_logprobs_num"] == 2
        np.testing.assert_array_equal(result.new_topk_token_ids, [[97, 98]])
        np.testing.assert_array_equal(result.new_topk_log_probs, [[-1.0, -2.0]])
    else:
        assert "top_logprobs_num" not in calls[0]
        assert result.new_topk_token_ids is result.new_topk_log_probs is None


def _reserved_token_backend(monkeypatch) -> SGLangBackendAdapter:
    async def fake_post(_url, _payload, **_kwargs):
        return {
            "output_ids": [97, 98, 99, 100],
            "meta_info": {
                "output_token_logprobs": [[-1.0, token, None] for token in (97, 98, 99, 100)],
                "output_top_logprobs": [[[-1.0, token, None], [-2.0, 101, None]] for token in (97, 98, 99, 100)],
                "finish_reason": {"type": "stop"},
            },
        }

    monkeypatch.setattr(runtime_mod, "post", fake_post)
    adapter = _backend_adapter()
    adapter._args.advantage_estimator = "score_centering"
    adapter._args.rollout_top_logprobs_num = 2
    adapter._args.rollout_temperature = 1.0
    adapter._args.score_centering_vocab_size = 256
    adapter.tokenizer.pad_token_id = 0
    adapter.tokenizer.image_token_id = 97
    adapter.tokenizer.audio_token_id = 98
    adapter.tokenizer.video_token_id = 99
    return adapter


@pytest.mark.parametrize("empty_media", [None, []])
async def test_generate_score_centering_preserves_text_only_reserved_tokens(monkeypatch, empty_media):
    adapter = _reserved_token_backend(monkeypatch)
    # A loaded VLM processor does not make a media-free request multimodal.
    adapter.compiler.processor = SimpleNamespace()
    result = await adapter.generate(
        input_ids=[10, 11],
        sampling_params={},
        session_id="sc-text",
        request_id="sc-text:0",
        image_data=empty_media,
        audio_data=empty_media,
        video_data=empty_media,
    )

    assert result.new_tokens == result.raw_output_ids == [97, 98, 99, 100]
    assert result.new_log_probs == [-1.0, -1.0, -1.0, -1.0]
    np.testing.assert_array_equal(result.new_topk_token_ids, [[97, 101], [98, 101], [99, 101], [100, 101]])
    np.testing.assert_array_equal(result.new_topk_log_probs, [[-1.0, -2.0]] * 4)
    np.testing.assert_array_equal(result.new_topk_support_complete, [False] * 4)


@pytest.mark.parametrize("media_key", ["image_data", "audio_data", "video_data"])
async def test_generate_score_centering_media_sanitization_stays_fail_closed(monkeypatch, media_key):
    adapter = _reserved_token_backend(monkeypatch)
    with pytest.raises(ValueError, match="original sampled token IDs"):
        await adapter.generate(
            input_ids=[10, 11],
            sampling_params={},
            session_id="sc-media",
            request_id="sc-media:0",
            **{media_key: ["synthetic-media"]},
        )


async def test_generate_score_centering_kimi_media_placeholder_stays_fail_closed(monkeypatch):
    class KimiK25Processor:
        media_processor = object()
        tokenizer = SimpleNamespace(pad_token_id=0, convert_tokens_to_ids=lambda _token: 100)

    adapter = _reserved_token_backend(monkeypatch)
    adapter.compiler.processor = KimiK25Processor()
    adapter.tokenizer.image_token_id = adapter.tokenizer.audio_token_id = adapter.tokenizer.video_token_id = None
    with pytest.raises(ValueError, match="original sampled token IDs"):
        await adapter.generate(
            input_ids=[10, 11],
            sampling_params={},
            session_id="sc-kimi-media",
            request_id="sc-kimi-media:0",
            image_data=["synthetic-media"],
        )


@pytest.mark.parametrize("image_data", [None, ["synthetic-media"]])
async def test_generate_without_score_centering_preserves_reserved_token_sanitization(monkeypatch, image_data):
    adapter = _reserved_token_backend(monkeypatch)
    result = await adapter.generate(
        input_ids=[10, 11],
        sampling_params={},
        session_id="text",
        request_id="text:0",
        collect_score_centering=False,
        image_data=image_data,
    )

    assert result.new_tokens == [0, 0, 0, 100]
    assert result.raw_output_ids == [97, 98, 99, 100]
    assert result.new_log_probs == [-1.0, -1.0, -1.0, -1.0]
    assert result.new_topk_token_ids is result.new_topk_log_probs is None


@pytest.fixture
def agentic_replay_store(monkeypatch):
    from relax.distributed.replay_manager.backend import sglang
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
    from relax.distributed.replay_manager.storage import TQReplayStorage
    from tests.cpu.distributed.replay_manager.test_reference import MemoryBody

    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=2)
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    manager = ReplayManager(config=config, store_factory=lambda: store)
    monkeypatch.setattr(runtime_mod, "replay_data_manager", manager)
    monkeypatch.setattr(sglang, "replay_data_manager", manager)
    monkeypatch.setenv("RELAX_REPLAY_REFERENCES", "1")

    try:
        yield store, inventory, body
    finally:
        store.close_run()


@pytest.mark.parametrize(
    "delivery", ["success", "response-lost", "late-publication", "router-resampled", "cancelled-during-close"]
)
async def test_agentic_r3_handoff_by_wire_id(monkeypatch, agentic_replay_store, delivery):
    import torch

    from relax.distributed.replay_manager.backend import sglang

    store, inventory, body = agentic_replay_store
    adapter = _backend_adapter()
    adapter._args.use_rollout_routing_replay = True
    calls = []

    def seal(payload):
        req = SimpleNamespace(origin_input_ids=[1], output_ids=[2], req_pool_idx=0, **payload)
        processor = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[0]])))
        capturer = SimpleNamespace(host_cache=SimpleNamespace(buffer=torch.tensor([[[3]]], dtype=torch.int32)))
        return sglang._advance_publication(processor, req, 1, {"moe": lambda: capturer}, final=True)["moe"]

    async def send(url, payload, **_kwargs):
        calls.append((url, dict(payload)))
        if url.endswith("/abort_request"):
            return {}
        if delivery == "late-publication":
            raise httpx.ReadError("lost before sealing")
        route = seal(payload)
        if delivery == "response-lost":
            raise httpx.ReadError("lost after sealing")
        if delivery in {"router-resampled", "cancelled-during-close"} and len(calls) == 1:
            raise _upstream_request_error()
        return {
            "output_ids": [2],
            "meta_info": {"finish_reason": {"type": "stop"}, "routed_experts": sglang._wire_ref(route)},
        }

    monkeypatch.setattr(adapter, "_managed_post", send)
    monkeypatch.setattr(runtime_mod, "post", send)
    managed = {"lora_path": "v", "engine_url": "http://worker"}
    if delivery in {"router-resampled", "cancelled-during-close"}:
        managed = {}
        adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    result = adapter.generate(input_ids=[1], sampling_params={}, session_id="s", request_id="r", **managed)
    if delivery in {"success", "router-resampled"}:
        meta = (await result).meta_info
        producer = runtime_mod.replay_data_manager.register_producer({"moe"})
        refs = producer.response_refs(meta)
        await producer.adopt_response(refs, "session")
        assert refs and body.blocks
        store.discard(refs)
        if delivery == "router-resampled":
            (_, first), (abort_url, abort), (_, replacement) = calls
            assert abort_url == "http://worker/abort_request" and abort["rid"] == first["rid"]
            assert replacement["rid"] != first["rid"]
        else:
            assert len(calls) == 1
    else:
        if delivery == "cancelled-during-close":
            abandon = store.abandon_response_attempt

            async def cancel_while_closing(rid):
                # The replay helper shields this cleanup from the caller's cancellation.
                runner.cancel()
                await abandon(rid)

            monkeypatch.setattr(store, "abandon_response_attempt", cancel_while_closing)
            runner = asyncio.create_task(result)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(runner, 3)
        else:
            with pytest.raises(httpx.ReadError):
                await result
        await adapter.abort_request("r")
        (generate_url, payload), (abort_url, abort) = calls
        assert generate_url.endswith("/generate") and abort_url.endswith("/abort_request")
        assert abort["rid"] == payload["rid"]
        if delivery == "late-publication":
            seal(payload)
    inventory.retire_partition("train_0")
    assert not inventory.snapshot()["objects"] and not body.blocks


async def test_agentic_r3_retries_after_no_workers_and_registry_close_failure(monkeypatch, agentic_replay_store):
    store, _, _ = agentic_replay_store
    adapter = _backend_adapter()
    adapter._args.use_rollout_routing_replay = True
    adapter._args.use_rollout_mm_embedding_replay = True
    rids = []

    async def post(url, payload, **_kwargs):
        rids.append(payload["rid"])
        if len(rids) == 1:
            raise _router_503()
        return {"output_ids": [2], "meta_info": {"finish_reason": {"type": "stop"}}}

    invoke = store.invoke_async

    async def unavailable(method, *args):
        if method == "finish_response_attempt" and len(args) == 1:
            raise ConnectionError("registry unavailable during close")
        return await invoke(method, *args)

    monkeypatch.setattr(runtime_mod, "post", post)
    kwargs = dict(input_ids=[1], sampling_params={}, session_id="s", request_id="r", fail_fast_no_workers=True)
    with monkeypatch.context() as fault:
        fault.setattr(store, "invoke_async", unavailable)
        with pytest.raises(httpx.HTTPStatusError, match="router unavailable"):
            await adapter.generate(**kwargs)
    assert (await adapter.generate(**kwargs)).new_tokens == [2]
    assert len(set(rids)) == 2 and all(rid.startswith("relax-agentic-r3-mm-") for rid in rids)


async def test_agentic_r3_pause_during_rejected_request_cleanup(monkeypatch, agentic_replay_store):
    store, _, _ = agentic_replay_store
    shard, _, session, ir = _router_recovery_shard()
    adapter = _backend_adapter()
    adapter._args.use_rollout_routing_replay = True
    shard._generation_backend = adapter
    adapter._worker_urls = AsyncMock(return_value=[])
    monkeypatch.setattr(runtime_mod, "post", AsyncMock(side_effect=_router_503()))
    closing, release = asyncio.Event(), asyncio.Event()
    close = store.abandon_response_attempt

    async def blocked_close(rid):
        closing.set()
        await release.wait()
        await close(rid)

    monkeypatch.setattr(store, "abandon_response_attempt", blocked_close)
    runner = ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    try:
        await asyncio.wait_for(closing.wait(), timeout=3)

        # Run the pause against the rejected request while the registry is still busy.
        async def release_after_abort(*args, **kwargs):
            try:
                await abort(*args, **kwargs)
            finally:
                release.set()

        abort = adapter.abort_request
        monkeypatch.setattr(adapter, "abort_request", release_after_abort)
        await asyncio.wait_for(shard.pause_generation(), timeout=3)
        assert list(session.queued_irs) == [ir]
        adapter._worker_urls.assert_not_awaited()
    finally:
        release.set()
        await asyncio.gather(runner, return_exceptions=True)


async def test_duplicate_wire_id_does_not_abort_worker_owner_during_replay_cleanup(monkeypatch, agentic_replay_store):
    store, _, _ = agentic_replay_store
    adapter = _backend_adapter()
    adapter._args.use_rollout_routing_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    generated, aborted = [], []
    closing, release = asyncio.Event(), asyncio.Event()
    abandon = store.abandon_response_attempt

    async def reject_duplicate(url, payload, **_kwargs):
        rid = payload["rid"]
        if url.endswith("/abort_request"):
            aborted.append(rid)
            return {}
        generated.append(rid)
        detail = {"error": {"message": f"Duplicate request ID detected: {rid}"}}
        httpx.Response(400, request=httpx.Request("POST", url), json=detail).raise_for_status()

    async def blocked_abandon(rid):
        if not closing.is_set():
            closing.set()
            await release.wait()
        await abandon(rid)

    monkeypatch.setattr(runtime_mod, "post", reject_duplicate)
    monkeypatch.setattr(store, "abandon_response_attempt", blocked_abandon)
    options = dict(input_ids=[1], sampling_params={}, session_id="s", request_id="r")
    runner = asyncio.create_task(adapter.generate(**options))
    try:
        await asyncio.wait_for(closing.wait(), 3)
        await asyncio.wait_for(adapter.abort_request("r", retain_request=True), 3)
        assert not aborted
        with pytest.raises(runtime_mod.BackendRequestConflictError):
            await asyncio.wait_for(adapter.generate(**options), 3)
    finally:
        release.set()
        (rejected,) = await asyncio.wait_for(asyncio.gather(runner, return_exceptions=True), 3)
    (wire_id,) = generated
    assert wire_id != "r"
    assert isinstance(rejected, httpx.HTTPStatusError)
    assert isinstance(rejected, runtime_mod.BackendDuplicateRequestError)
    assert rejected.response.status_code == 400
    assert rejected.response.json() == {"error": {"message": f"Duplicate request ID detected: {wire_id}"}}
    assert wire_id in str(rejected)
    assert not adapter._requests


@pytest.mark.parametrize("valid_score_centering", [False, True])
async def test_generate_releases_reference_only_if_parsing_fails(
    monkeypatch, agentic_replay_store, valid_score_centering
) -> None:
    from relax.distributed.replay_manager.backend.sglang import _wire_ref

    store, _, body = agentic_replay_store
    adapter = _backend_adapter()
    adapter._args.use_rollout_routing_replay = True
    adapter._args.advantage_estimator = "score_centering"
    adapter._args.rollout_top_logprobs_num = 2
    adapter._args.rollout_temperature = 0.7
    adapter._args.score_centering_vocab_size = 256
    publication = store.begin_publication(kind="moe", layers=1, topk=1)
    try:
        publication.append(2, lambda _: np.array([[2], [3]], dtype=np.int32))
        ref = publication.finish([10, 11, 97])
        wire_ref = _wire_ref(ref.to_dict())
        meta_info = {
            "output_token_logprobs": [[-1.0, 97, "a"]],
            "routed_experts": wire_ref,
            "finish_reason": {"type": "stop"},
        }
        if valid_score_centering:
            meta_info["output_top_logprobs"] = [[[-1.0, 97, "a"], [-2.0, 98, "b"]]]
        monkeypatch.setattr(runtime_mod, "post", AsyncMock(return_value={"output_ids": [97], "meta_info": meta_info}))

        response = adapter.generate(
            input_ids=[10, 11],
            sampling_params={"temperature": 0.7, "max_new_tokens": 3},
            session_id="session",
            request_id="request",
        )
        if valid_score_centering:
            result = await response
            assert result.meta_info["routed_experts"] == wire_ref
            assert body.blocks
        else:
            with pytest.raises(ValueError, match="output_top_logprobs"):
                await response
            assert not body.blocks
    finally:
        publication.abort()


def test_session_shard_actor_class_serialization(monkeypatch) -> None:
    from ray import cloudpickle

    from relax.distributed.replay_manager import ReplayConfig, replay_data_manager
    from relax.distributed.replay_manager.storage import TQReplayStorage

    # The driver opens its transport before Ray ships the class to the shard.
    store = TQReplayStorage(ReplayConfig(delivery="reference", run_id="a"))
    monkeypatch.setattr(replay_data_manager, "_store_instance", store)
    assert cloudpickle.dumps(AgenticSessionShard.__ray_metadata__.modified_class)


def _lease_group_fixture():
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    result_cells = {f"session-{index}": _SessionResultCell() for index in range(2)}
    group = ResidentGroup(rollout_mode="train", group_id="group-1", result_cells=result_cells, sessions=[])
    for session_id, result_cell in result_cells.items():
        session = _SessionRecord(
            group=group,
            session_id=session_id,
            session_sampling_params={},
            result_cell=result_cell,
        )
        session.live_irs.add(object())
        group.sessions.append(session)
    shard._groups = {group.group_id: group}
    shard._train_generation_open = False
    shard._set_group_timeout_active = AsyncMock()
    shard._open_group = AsyncMock()
    return shard, group


async def test_lease_group_publishes_runtime_ownership_without_waiting_for_session_locks() -> None:
    shard, group = _lease_group_fixture()
    for session in group.sessions:
        await session.lock.acquire()
    try:
        await asyncio.wait_for(shard.lease_group(group.group_id, 7), timeout=0.1)
    finally:
        for session in group.sessions:
            session.lock.release()

    assert group.ownership is GroupOwnership.RUNTIME
    assert [session.rollout_id for session in group.sessions] == [7, 7]
    shard._set_group_timeout_active.assert_not_awaited()
    shard._open_group.assert_awaited_once_with(group)


@pytest.mark.parametrize("drop_state", ["published", "inflight"])
async def test_lease_group_tolerates_controlled_prepare_drop(drop_state: str) -> None:
    shard, group = _lease_group_fixture()
    if drop_state == "published":
        group.result_cells["session-0"].publish(None)
    else:
        group.drop_task = asyncio.create_task(asyncio.sleep(0))

    await shard.lease_group(group.group_id, 7)

    if group.drop_task is not None:
        await group.drop_task
    assert group.ownership is GroupOwnership.PREPARE
    assert [session.rollout_id for session in group.sessions] == [0, 0]
    shard._set_group_timeout_active.assert_not_awaited()
    shard._open_group.assert_not_awaited()


async def test_lease_group_preserves_prepare_error_priority_over_drop() -> None:
    shard, group = _lease_group_fixture()
    group.result_cells["session-0"].publish(RuntimeGroupError("prepare failed"))
    group.drop_task = asyncio.create_task(asyncio.sleep(0))

    with pytest.raises(RuntimeGroupError, match="prepare failed"):
        await shard.lease_group(group.group_id, 7)

    await group.drop_task
    assert group.ownership is GroupOwnership.PREPARE
    shard._set_group_timeout_active.assert_not_awaited()
    shard._open_group.assert_not_awaited()


def test_compute_reservation_tokens_uses_expanded_prompt_and_remaining_decode() -> None:
    assert compute_reservation_tokens(prompt_tokens=100, remaining_completion_tokens=50) == 150
    assert compute_reservation_tokens(prompt_tokens=-1, remaining_completion_tokens=-1) == 0


def test_budget_state_reserve_release_and_exhaust() -> None:
    budget = BudgetState(headroom=1.0, pressure_threshold=1.0, lease_ttl_s=10.0, staleness_s=30.0)
    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.1)], now=100.0)
    grant = budget.reserve(ticket_id="request-1:0", tokens=600, now=100.0)
    assert grant.granted
    assert grant.lease_id == "1:request-1:0"
    assert budget.reserve(ticket_id="request-1:0", tokens=700, now=100.0).lease_id == grant.lease_id
    assert budget.reserved == 600

    exhausted = budget.reserve(ticket_id="request-2:0", tokens=600, now=100.0)
    assert not exhausted.granted
    assert exhausted.reason is AdmissionReason.CAPACITY_EXHAUSTED
    budget.release(grant.lease_id)
    budget.release(grant.lease_id)
    assert budget.reserved == 0


def test_budget_state_pressure_ttl_and_degraded_contracts() -> None:
    budget = BudgetState(headroom=1.0, pressure_threshold=0.9, lease_ttl_s=5.0, staleness_s=10.0)
    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.95)], now=0.0)
    pressured = budget.reserve(ticket_id="pressured", tokens=10, now=0.0)
    assert not pressured.granted
    assert pressured.reason is AdmissionReason.PRESSURE_GUARD

    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.1)], now=1.0)
    grant = budget.reserve(ticket_id="expiring", tokens=100, now=1.0)
    assert grant.granted
    assert budget.expire_ttl(now=7.0) == (grant.lease_id,)
    assert budget.reserved == 0

    stale = budget.reserve(ticket_id="stale", tokens=10, now=20.0)
    assert not stale.granted
    assert stale.reason is AdmissionReason.DEGRADED


def test_parse_engine_kv_gauges_uses_max_across_tp_ranks() -> None:
    text = "\n".join(
        [
            'sglang:max_total_num_tokens{tp_rank="0"} 262144.0',
            'sglang:max_total_num_tokens{tp_rank="1"} 262144.0',
            'sglang:num_used_tokens{tp_rank="0"} 239901.0',
            'sglang:num_used_tokens{tp_rank="1"} 239901.0',
            'sglang:token_usage{tp_rank="0"} 0.915',
            'sglang:token_usage{tp_rank="1"} 0.915',
        ]
    )
    gauges = _parse_engine_kv_gauges(text)[None]
    assert gauges["sglang:max_total_num_tokens"] == 262144.0
    assert gauges["sglang:num_used_tokens"] == 239901.0
    assert gauges["sglang:token_usage"] == 0.915


def test_parse_engine_kv_gauges_keeps_independent_dp_pools() -> None:
    text = """\
sglang:max_total_num_tokens{dp_rank="0",tp_rank="0"} 100
sglang:max_total_num_tokens{dp_rank="0",tp_rank="1"} 100
sglang:num_used_tokens{dp_rank="0",tp_rank="0"} 10
sglang:token_usage{dp_rank="0",tp_rank="0"} 0.1
sglang:max_total_num_tokens{dp_rank="1",tp_rank="2"} 200
sglang:max_total_num_tokens{dp_rank="1",tp_rank="3"} 200
sglang:num_used_tokens{dp_rank="1",tp_rank="2"} 160
sglang:full_token_usage{dp_rank="1",tp_rank="2"} 0.8
"""
    pools = _parse_engine_kv_gauges(text)
    assert set(pools) == {"0", "1"}
    assert pools["0"]["sglang:max_total_num_tokens"] == 100
    assert pools["1"]["sglang:max_total_num_tokens"] == 200
    assert pools["0"]["sglang:num_used_tokens"] == 10
    assert pools["1"]["sglang:num_used_tokens"] == 160
    assert pools["0"]["sglang:token_usage"] == 0.1
    assert pools["1"]["sglang:full_token_usage"] == 0.8


def test_budget_state_usage_window_tracks_peak_and_resets() -> None:
    budget = BudgetState(headroom=1.0, pressure_threshold=1.0, staleness_s=100.0)
    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.3)], now=0.0)
    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.9)], now=1.0)
    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.05)], now=2.0)

    snapshot = budget.snapshot(now=2.0, reset_usage_window=True)
    assert snapshot["kv_usage_max"] == 0.9
    assert snapshot["kv_usage_mean"] == pytest.approx((0.3 + 0.9 + 0.05) / 3)

    budget.reconcile([WorkerSnapshot("engine-0", 1000, 0.1)], now=3.0)
    next_snapshot = budget.snapshot(now=3.0)
    assert next_snapshot["kv_usage_max"] == 0.1
    assert next_snapshot["kv_usage_mean"] == 0.1


def _admission_coordinator(*, max_wait_s: float = 30.0, capacity: int = 100):
    coordinator_cls = AdmissionCoordinator.__ray_metadata__.modified_class
    coordinator = object.__new__(coordinator_cls)
    coordinator._program_admission = True
    coordinator._max_wait_s = max_wait_s
    coordinator._state = BudgetState(headroom=1.0, pressure_threshold=1.0, staleness_s=100.0)
    coordinator._state.reconcile([WorkerSnapshot("engine-0", capacity, 0.0)], now=time.monotonic())
    coordinator._waiters = {}
    coordinator._waiter_order = deque()
    coordinator._cancelled_tickets = {}
    coordinator._counters = {}
    return coordinator_cls, coordinator


@pytest.mark.parametrize("legacy_discovery", [False, True])
async def test_admission_counts_healthy_decode_dp_pools_without_prefill(legacy_discovery: bool) -> None:
    _, coordinator = _admission_coordinator()
    coordinator._router_ip = "router"
    coordinator._router_port = 3000
    coordinator._state = BudgetState(headroom=0.9, pressure_threshold=0.92, staleness_s=100.0)
    # Unequal DP pools make max-vs-sum visible; TP copies must not add capacity.
    decode_metrics = """\
sglang:max_total_num_tokens{engine_type="decode",dp_rank="0",tp_rank="0"} 100
sglang:max_total_num_tokens{engine_type="decode",dp_rank="0",tp_rank="1"} 100
sglang:num_used_tokens{engine_type="decode",dp_rank="0",tp_rank="0"} 10
sglang:token_usage{engine_type="decode",dp_rank="0",tp_rank="0"} 0.1
sglang:max_total_num_tokens{engine_type="decode",dp_rank="1",tp_rank="2"} 200
sglang:max_total_num_tokens{engine_type="decode",dp_rank="1",tp_rank="3"} 200
sglang:num_used_tokens{engine_type="decode",dp_rank="1",tp_rank="2"} 160
sglang:full_token_usage{engine_type="decode",dp_rank="1",tp_rank="2"} 0.8
sglang:max_total_num_tokens{engine_type="decode",dp_rank="2",tp_rank="4"} 9000
sglang:token_usage{engine_type="decode",dp_rank="2",tp_rank="4"} 1
"""
    # Modern discovery must use role metadata even if metrics omit engine_type.
    prefill_labels = 'engine_type="prefill",' if legacy_discovery else ""
    prefill_metrics = (
        f'sglang:max_total_num_tokens{{{prefill_labels}dp_rank="0"}} 9000\n'
        f'sglang:token_usage{{{prefill_labels}dp_rank="0"}} 0.99\n'
    )
    workers = [
        {"url": "http://prefill:8000@0", "worker_type": "prefill", "is_healthy": True},
        {"url": "http://decode:8000@0", "worker_type": "decode", "is_healthy": True},
        {"url": "http://decode:8000@1", "worker_type": "decode", "is_healthy": True},
        {"url": "http://decode:8000@2", "worker_type": "decode", "is_healthy": False},
    ]
    decode_scrapes = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal decode_scrapes
        if request.url.path == "/workers":
            return httpx.Response(404) if legacy_discovery else httpx.Response(200, json={"workers": workers})
        if request.url.path == "/list_workers":
            return httpx.Response(200, json={"urls": [w["url"] for w in workers if w["is_healthy"]]})
        if request.url.host == "decode":
            decode_scrapes += 1
            return httpx.Response(200, text=decode_metrics)
        assert request.url.host == "prefill"
        return httpx.Response(200, text=prefill_metrics)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        coordinator._client = client
        await coordinator._reconcile_once()
        assert decode_scrapes == 1
        assert coordinator._state.ceiling == 270
        assert coordinator._state.max_usage == 0.8
        grant = coordinator._state.reserve(ticket_id="fits-both-decode-pools", tokens=250, now=time.monotonic())
        assert grant.granted
        exhausted = coordinator._state.reserve(ticket_id="exceeds-decode-budget", tokens=21, now=time.monotonic())
        assert exhausted.reason is AdmissionReason.CAPACITY_EXHAUSTED

        # The fullest healthy DP still guards pressure; do not average it away.
        decode_metrics = decode_metrics.replace("} 0.8", "} 0.95")
        await coordinator._reconcile_once()
        pressured = coordinator._state.reserve(ticket_id="hot-decode-pool", tokens=1, now=time.monotonic())
        assert pressured.reason is AdmissionReason.PRESSURE_GUARD

        # Losing all decode workers must not turn prefill memory into a budget.
        workers[:] = workers[:1]
        await coordinator._reconcile_once()
        degraded = coordinator._state.reserve(ticket_id="no-decode", tokens=1, now=time.monotonic())
        assert degraded.reason is AdmissionReason.DEGRADED


async def test_admission_waits_for_router_before_starting_polling() -> None:
    _, coordinator = _admission_coordinator()
    coordinator._router_ip = None
    coordinator._router_port = 3000
    coordinator._poll_task = None
    coordinator._client = SimpleNamespace(aclose=AsyncMock())
    coordinator._reconcile_once = AsyncMock()
    coordinator._poll_loop = AsyncMock(side_effect=asyncio.Event().wait)
    try:
        await coordinator.start()
        coordinator._reconcile_once.assert_not_awaited()
        assert coordinator._poll_task is None
        await coordinator.set_router_address("ready-router", 3000)
        poll_task = coordinator._poll_task
        await coordinator.set_router_address("ready-router", 3000)
        assert poll_task is not None and coordinator._poll_task is poll_task
        coordinator._reconcile_once.assert_awaited_once()
        assert (coordinator._router_ip, coordinator._router_port) == ("ready-router", 3000)
        with pytest.raises(RuntimeError, match="Cannot replace"):
            await coordinator.set_router_address("other-router", 3000)
    finally:
        await coordinator.shutdown()


@pytest.mark.parametrize("fails", [False, True])
async def test_runtime_router_publication_waits_for_every_owner(fails) -> None:
    gates = [asyncio.Event() for _ in range(3)]

    async def bind(index, _ip, _port):
        await gates[index].wait()
        if fails and index == 2:
            raise RuntimeError("owner unavailable")

    handles = [
        SimpleNamespace(set_router_address=SimpleNamespace(remote=AsyncMock(side_effect=partial(bind, i))))
        for i in range(3)
    ]
    runtime = RuntimeDomain(
        Namespace(use_opd=False, agent_env=[], train_backend="megatron", rollout_engine_init_timeout=1.0),
        "train",
        [SimpleNamespace(handle=handle) for handle in handles[:2]],
        concurrency=1,
        admission_coordinator=handles[2],
    )
    task = asyncio.create_task(runtime.bind_router("ready-router", 3000))
    try:
        await _wait_until(lambda: all(handle.set_router_address.remote.await_count for handle in handles))
        gates[0].set()
        gates[1].set()
        await asyncio.sleep(0)
        assert not task.done()
        gates[2].set()
        if fails:
            with pytest.raises(RuntimeError, match="owner unavailable"):
                await task
        else:
            await task
        for handle in handles:
            handle.set_router_address.remote.assert_awaited_once_with("ready-router", 3000)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("first_model_pd", [False, True])
def test_agentic_ingress_keeps_requested_port_while_deferring_router(monkeypatch, first_model_pd) -> None:
    from relax.agentic.session import service

    rollout = ModuleType("relax.distributed.ray.rollout")
    rollout._resolve_sglang_config = lambda _args: SimpleNamespace(
        models=[SimpleNamespace(has_pd_disaggregation=first_model_pd), SimpleNamespace(has_pd_disaggregation=True)]
    )
    endpoint = (None, None) if first_model_pd else ("ingress-router", 3131)
    rollout._start_router = MagicMock(return_value=endpoint)
    monkeypatch.setitem(sys.modules, rollout.__name__, rollout)
    monkeypatch.setattr(service, "AdmissionCoordinator", MagicMock())
    monkeypatch.setattr(service, "AgenticChatAPIService", MagicMock())
    monkeypatch.setattr(service, "create_agentic_session_shards", MagicMock(return_value=()))
    monkeypatch.setattr(service.ray, "get", lambda _ref: None)
    monkeypatch.setattr(service.serve, "run", MagicMock())
    monkeypatch.setattr(service, "_DEPLOYED_ADMISSION_COORDINATOR", None)
    monkeypatch.setattr(service, "_DEPLOYED_SESSION_SHARDS", None)
    args = Namespace(sglang_router_ip=None, sglang_router_port=3131, train_backend="megatron")

    service.deploy_agentic_chat_api_services(config=args, runtime_env={})

    rollout._start_router.assert_called_once_with(args, has_pd_disaggregation=first_model_pd, force_new=False)
    assert args.sglang_router_ip == endpoint[0]
    assert args.sglang_router_port == 3131


def test_session_shard_creation_explicitly_passes_current_replay_run(monkeypatch) -> None:
    actor = MagicMock()
    monkeypatch.setattr(service_mod, "AgenticSessionShard", actor)
    monkeypatch.setattr(service_mod, "_DEFAULT_SESSION_SHARD_COUNT", 1)
    monkeypatch.setenv("RELAX_REPLAY_REFERENCES", "1")
    monkeypatch.setenv("RELAX_REPLAY_RUN_ID", "a" * 32)

    service_mod.create_agentic_session_shards(Namespace(), admission_coordinator=None)

    env = actor.options.call_args.kwargs["runtime_env"]["env_vars"]
    assert env["RELAX_REPLAY_REFERENCES"] == "1"
    assert env["RELAX_REPLAY_RUN_ID"] == "a" * 32
    assert env["MALLOC_ARENA_MAX"] == "2"


async def test_admission_coordinator_bypasses_protected_and_degraded_requests() -> None:
    coordinator_cls, coordinator = _admission_coordinator()
    protected = await coordinator_cls.acquire(
        coordinator,
        {"ticket_id": "protected", "reservation_tokens": 1000, "protected": True},
    )
    assert protected["action"] == AdmissionAction.BYPASS.value
    assert protected["reason"] == AdmissionReason.PROTECTED.value

    coordinator._state.invalidate()
    degraded = await coordinator_cls.acquire(
        coordinator,
        {"ticket_id": "degraded", "reservation_tokens": 1000},
    )
    assert degraded["action"] == AdmissionAction.BYPASS.value
    assert degraded["reason"] == AdmissionReason.DEGRADED.value


async def test_admission_coordinator_grants_waiters_in_global_fifo_order() -> None:
    coordinator_cls, coordinator = _admission_coordinator(capacity=100)
    first = await coordinator_cls.acquire(coordinator, {"ticket_id": "first", "reservation_tokens": 100})
    second_task = asyncio.create_task(
        coordinator_cls.acquire(coordinator, {"ticket_id": "second", "reservation_tokens": 70})
    )
    third_task = asyncio.create_task(
        coordinator_cls.acquire(coordinator, {"ticket_id": "third", "reservation_tokens": 40})
    )
    await _wait_until(lambda: len(coordinator._waiters) == 2)
    assert list(coordinator._waiter_order) == ["second", "third"]

    await coordinator_cls.release(coordinator, first["lease_id"])
    second = await second_task
    assert second["action"] == AdmissionAction.ADMIT.value
    assert not third_task.done()

    await coordinator_cls.release(coordinator, second["lease_id"])
    third = await third_task
    assert third["action"] == AdmissionAction.ADMIT.value


@pytest.mark.parametrize("cancel_before_grant", [True, False])
async def test_admission_cancelled_rpc_does_not_strand_capacity(cancel_before_grant: bool) -> None:
    _, coordinator = _admission_coordinator()
    owner = await coordinator.acquire({"ticket_id": "owner", "reservation_tokens": 100})
    abandoned = asyncio.create_task(coordinator.acquire({"ticket_id": "lost", "reservation_tokens": 100}))
    successor = asyncio.create_task(coordinator.acquire({"ticket_id": "next", "reservation_tokens": 100}))
    await _wait_until(lambda: len(coordinator._waiters) == 2)
    try:
        # Both operations run before the waiting coroutine can resume.
        if cancel_before_grant:
            abandoned.cancel()
        await coordinator.release(owner["lease_id"])
        if not cancel_before_grant:
            abandoned.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abandoned
        decision = await asyncio.wait_for(successor, 1)
        assert decision["action"] == AdmissionAction.ADMIT.value
        await coordinator.release(decision["lease_id"])
        assert (await coordinator.metrics())["budget/reserved"] == 0
    finally:
        for task in (abandoned, successor):
            task.cancel()
        await asyncio.gather(abandoned, successor, return_exceptions=True)


async def test_admission_cancelling_queued_head_unblocks_smaller_request() -> None:
    _, coordinator = _admission_coordinator()
    owner = await coordinator.acquire({"ticket_id": "owner", "reservation_tokens": 60})
    head = asyncio.create_task(coordinator.acquire({"ticket_id": "head", "reservation_tokens": 100}))
    small = asyncio.create_task(coordinator.acquire({"ticket_id": "small", "reservation_tokens": 40}))
    try:
        await _wait_until(lambda: len(coordinator._waiters) == 2)
        head.cancel()
        with pytest.raises(asyncio.CancelledError):
            await head
        # Only the 40 unreserved tokens are available until the owner releases.
        decision = await asyncio.wait_for(small, timeout=1)
        assert decision["action"] == AdmissionAction.ADMIT.value
        assert (await coordinator.metrics())["budget/reserved"] == 100
        await coordinator.release(decision["lease_id"])
    finally:
        head.cancel()
        small.cancel()
        await asyncio.gather(head, small, return_exceptions=True)
        await coordinator.release(owner["lease_id"])
    assert (await coordinator.metrics())["budget/reserved"] == 0


async def test_admission_cancelled_rpc_preserves_live_retry() -> None:
    _, coordinator = _admission_coordinator()
    owner = await coordinator.acquire({"ticket_id": "owner", "reservation_tokens": 100})
    request = {"ticket_id": "retry", "reservation_tokens": 100}
    original = asyncio.create_task(coordinator.acquire(request))
    retry = asyncio.create_task(coordinator.acquire(request))
    await asyncio.sleep(0)
    original.cancel()
    with pytest.raises(asyncio.CancelledError):
        await original
    await coordinator.release(owner["lease_id"])
    decision = await asyncio.wait_for(retry, 1)
    assert decision["action"] == AdmissionAction.ADMIT.value
    assert (await coordinator.metrics())["budget/reserved"] == 100
    await coordinator.release(decision["lease_id"])
    assert (await coordinator.metrics())["budget/reserved"] == 0


async def test_admission_retry_collects_grant_before_cancelled_rpc_resumes() -> None:
    _, coordinator = _admission_coordinator()
    owner = await coordinator.acquire({"ticket_id": "owner", "reservation_tokens": 100})
    request = {"ticket_id": "retry", "reservation_tokens": 100}
    original = asyncio.create_task(coordinator.acquire(request))
    await _wait_until(lambda: "retry" in coordinator._waiters)
    await coordinator.release(owner["lease_id"])
    decision = await coordinator.acquire(request)
    original.cancel()
    with pytest.raises(asyncio.CancelledError):
        await original
    assert (await coordinator.metrics())["budget/reserved"] == 100
    await coordinator.release(decision["lease_id"])
    assert (await coordinator.metrics())["budget/reserved"] == 0


async def test_admission_cancelled_ticket_rejoins_at_tail_on_retry() -> None:
    _, coordinator = _admission_coordinator()
    owner = await coordinator.acquire({"ticket_id": "owner", "reservation_tokens": 100})

    def queue(ticket_id):
        return asyncio.create_task(coordinator.acquire({"ticket_id": ticket_id, "reservation_tokens": 100}))

    head, lost, other = queue("head"), queue("lost"), queue("other")
    await _wait_until(lambda: len(coordinator._waiters) == 3)
    await coordinator.cancel("lost")
    assert (await lost)["reason"] == AdmissionReason.CANCELLED.value
    retry = queue("lost")
    await _wait_until(lambda: "lost" in coordinator._waiters)
    try:
        await coordinator.release(owner["lease_id"])
        for task in (head, other, retry):
            decision = await asyncio.wait_for(task, timeout=1)
            await coordinator.release(decision["lease_id"])
        assert (await coordinator.metrics())["budget/reserved"] == 0
    finally:
        for task in (head, other, retry):
            task.cancel()
        await asyncio.gather(head, other, retry, return_exceptions=True)


async def test_admission_coordinator_cancellation_removes_waiter_or_granted_lease() -> None:
    coordinator_cls, coordinator = _admission_coordinator(capacity=100)
    owner = await coordinator_cls.acquire(coordinator, {"ticket_id": "owner", "reservation_tokens": 100})
    waiter_task = asyncio.create_task(
        coordinator_cls.acquire(coordinator, {"ticket_id": "waiter", "reservation_tokens": 100})
    )
    await asyncio.sleep(0)
    await coordinator_cls.cancel(coordinator, "waiter")
    cancelled = await waiter_task
    assert cancelled["reason"] == AdmissionReason.CANCELLED.value
    assert "waiter" not in coordinator._waiters

    await coordinator_cls.release(coordinator, owner["lease_id"])
    await coordinator_cls.acquire(coordinator, {"ticket_id": "granted", "reservation_tokens": 100})
    await coordinator_cls.cancel(coordinator, "granted")
    assert coordinator._state.lease_for_ticket("granted") is None
    assert (await coordinator.metrics())["budget/reserved"] == 0

    await coordinator_cls.cancel(coordinator, "cancelled-before-acquire")
    cancelled_before_acquire = await coordinator_cls.acquire(
        coordinator,
        {"ticket_id": "cancelled-before-acquire", "reservation_tokens": 1},
    )
    assert cancelled_before_acquire["reason"] == AdmissionReason.CANCELLED.value


def _ray_task_cancellation(*, wrapped: bool) -> BaseException:
    cancellation = service_mod.ray.exceptions.TaskCancelledError(error_message="cancelled")
    if not wrapped:
        return cancellation
    return service_mod.ray.exceptions.RayTaskError("acquire", "traceback", cancellation)


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "wrapped"])
@pytest.mark.parametrize("concurrent", [False, True], ids=["later", "in_flight"])
async def test_admission_client_remote_cancellation_preserves_retry(wrapped: bool, concurrent: bool) -> None:
    _, coordinator = _admission_coordinator()
    owner = await coordinator.acquire({"ticket_id": "owner", "reservation_tokens": 100})
    request = {"ticket_id": "reused", "reservation_tokens": 100}
    retry = asyncio.create_task(coordinator.acquire(request)) if concurrent else None
    if retry is not None:
        await _wait_until(lambda: "reused" in coordinator._waiters)

    # Ray reports a cancelled RPC after the coordinator has cleaned up that caller.
    handle = SimpleNamespace(
        acquire=SimpleNamespace(remote=AsyncMock(side_effect=_ray_task_cancellation(wrapped=wrapped))),
        cancel=SimpleNamespace(remote=coordinator.cancel),
    )
    result = await RayAdmissionClient(handle).acquire(request)
    assert result["reason"] == AdmissionReason.DEGRADED.value
    await coordinator.release(owner["lease_id"])
    decision = await asyncio.wait_for(retry if retry is not None else coordinator.acquire(request), timeout=1)
    assert decision["action"] == AdmissionAction.ADMIT.value
    assert (await coordinator.metrics())["budget/reserved"] == 100
    await coordinator.release(decision["lease_id"])


async def test_admission_client_cleans_up_after_losing_grant_reply() -> None:
    _, coordinator = _admission_coordinator()

    async def lose_reply(request):
        await coordinator.acquire(request)
        raise ConnectionError("lost grant reply")

    handle = SimpleNamespace(
        acquire=SimpleNamespace(remote=lose_reply), cancel=SimpleNamespace(remote=coordinator.cancel)
    )
    result = await RayAdmissionClient(handle).acquire({"ticket_id": "lost", "reservation_tokens": 100})
    assert result["reason"] == AdmissionReason.DEGRADED.value
    assert (await coordinator.metrics())["budget/reserved"] == 0


async def test_request_permit_active_cancel_releases_without_tombstone() -> None:
    coordinator_cls = AdmissionCoordinator.__ray_metadata__.modified_class
    coordinator = object.__new__(coordinator_cls)
    coordinator._request_permits = asyncio.Semaphore(0)
    coordinator._active_request_permits = {"permit-1"}
    coordinator._cancelled_request_permits = {}

    await coordinator_cls.cancel_request_permit(coordinator, "permit-1")

    assert "permit-1" not in coordinator._active_request_permits
    assert "permit-1" not in coordinator._cancelled_request_permits
    await asyncio.wait_for(coordinator._request_permits.acquire(), timeout=0.1)


def _request_permit_shard(acquire: AsyncMock):
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard._sglang_request_limiter = SimpleNamespace(
        acquire_request_permit=SimpleNamespace(remote=acquire),
        cancel_request_permit=SimpleNamespace(remote=AsyncMock()),
        release_request_permit=SimpleNamespace(remote=AsyncMock()),
    )
    shard._permit_cleanup_tasks = set()
    return shard


@pytest.mark.parametrize("outcome", ["false", "direct", "wrapped"])
async def test_request_permit_normalizes_acquire_cancellation(outcome: str) -> None:
    acquire = (
        AsyncMock(return_value=False)
        if outcome == "false"
        else AsyncMock(side_effect=_ray_task_cancellation(wrapped=outcome == "wrapped"))
    )
    shard = _request_permit_shard(acquire)

    with pytest.raises(asyncio.CancelledError):
        async with shard._sglang_request_permit():
            raise AssertionError("cancelled permit cannot enter backend execution")

    shard._sglang_request_limiter.cancel_request_permit.remote.assert_not_awaited()
    shard._sglang_request_limiter.release_request_permit.remote.assert_not_awaited()


async def test_request_permit_lost_acquire_reply_cancels_before_retry() -> None:
    from ray.exceptions import ActorUnavailableError

    held = set()
    calls = []

    async def acquire(pid):
        assert not held
        held.add(pid)
        calls.append(pid)
        if len(calls) == 1:
            raise ActorUnavailableError("connection reset", None)
        return True

    shard = _request_permit_shard(AsyncMock(side_effect=acquire))
    limiter = shard._sglang_request_limiter
    limiter.cancel_request_permit.remote.side_effect = held.remove
    limiter.release_request_permit.remote.side_effect = held.remove
    async with shard._sglang_request_permit():
        assert len(set(calls)) == 2
        assert held == {calls[1]}
    assert not held
    limiter.cancel_request_permit.remote.assert_awaited_once_with(calls[0])
    limiter.release_request_permit.remote.assert_awaited_once_with(calls[1])


async def test_request_permit_compensation_accepts_ray_cancellation() -> None:
    acquire = AsyncMock(side_effect=_ray_task_cancellation(wrapped=True))
    shard = _request_permit_shard(AsyncMock())

    await shard._release_sglang_request_permit_after_cancel(acquire(), "permit-1")

    shard._sglang_request_limiter.cancel_request_permit.remote.assert_not_awaited()
    shard._sglang_request_limiter.release_request_permit.remote.assert_not_awaited()


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("after_cancel", [False, True])
async def test_request_permit_retries_cancelled_release_without_leaking(wrapped: bool, after_cancel: bool) -> None:
    coordinator_cls = AdmissionCoordinator.__ray_metadata__.modified_class
    coordinator = object.__new__(coordinator_cls)
    coordinator._request_permits = asyncio.BoundedSemaphore(1)
    coordinator._active_request_permits = set()
    coordinator._cancelled_request_permits = {}
    acquire = AsyncMock(side_effect=partial(coordinator_cls.acquire_request_permit, coordinator))
    shard = _request_permit_shard(acquire)
    cancelled_once = False

    async def release(permit_id):
        nonlocal cancelled_once
        if not cancelled_once:
            cancelled_once = True
            raise _ray_task_cancellation(wrapped=wrapped)
        await coordinator_cls.release_request_permit(coordinator, permit_id)

    shard._sglang_request_limiter.release_request_permit.remote = release
    if after_cancel:
        acquire_ref = asyncio.create_task(acquire("permit-1"))
        await shard._release_sglang_request_permit_after_cancel(acquire_ref, "permit-1")
    else:
        async with shard._sglang_request_permit():
            assert len(coordinator._active_request_permits) == 1
    assert not coordinator._active_request_permits
    assert not coordinator._cancelled_request_permits
    # A following request can use the returned slot, and release was not doubled.
    await asyncio.wait_for(coordinator._request_permits.acquire(), timeout=1)
    assert coordinator._request_permits.locked()
    coordinator._request_permits.release()


async def test_request_permit_finishes_retry_before_propagating_local_cancellation() -> None:
    shard = _request_permit_shard(AsyncMock(return_value=True))
    started = asyncio.Event()
    proceed = asyncio.Event()
    released = asyncio.Event()
    cancelled_once = False

    async def release(permit_id):
        nonlocal cancelled_once
        if not cancelled_once:
            cancelled_once = True
            started.set()
            await proceed.wait()
            raise _ray_task_cancellation(wrapped=False)
        released.set()

    shard._sglang_request_limiter.release_request_permit.remote = release

    async def request():
        async with shard._sglang_request_permit():
            pass

    task = asyncio.create_task(request())
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert released.is_set()
    finally:
        proceed.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("cancelled", [False, True])
async def test_request_permit_release_surfaces_unrecoverable_error(cancelled: bool) -> None:
    shard = _request_permit_shard(AsyncMock(return_value=True))
    error = _ray_task_cancellation(wrapped=True) if cancelled else ValueError("coordinator failed")
    release = AsyncMock(side_effect=error)
    shard._sglang_request_limiter.release_request_permit.remote = release

    with pytest.raises(RuntimeGroupError, match="SGLang permit release failed") as failure:
        async with shard._sglang_request_permit():
            pass
    assert failure.value.__cause__ is error
    assert release.await_count == (3 if cancelled else 1)


async def test_chat_api_maps_ray_task_cancellation_to_disconnect() -> None:
    service = SimpleNamespace()
    shard = SimpleNamespace(chat=SimpleNamespace(remote=AsyncMock(side_effect=_ray_task_cancellation(wrapped=True))))
    normalized = {
        "messages": [],
        "tools": [],
        "chat_template_kwargs": {},
        "max_completion_tokens": None,
        "stop": None,
        "seed": None,
        "logprobs": False,
    }

    response = await service_mod.AgenticChatAPIService.func_or_class._complete_generation(
        service,
        shard=shard,
        session_id="session-1",
        normalized=normalized,
    )

    assert response["_http_status"] == 499
    assert response["error"]["code"] == "client_disconnect"


async def test_admission_coordinator_ages_waiters_without_leasing_capacity() -> None:
    coordinator_cls, coordinator = _admission_coordinator(max_wait_s=0.0, capacity=100)
    owner = await coordinator_cls.acquire(coordinator, {"ticket_id": "owner", "reservation_tokens": 100})
    aged = await coordinator_cls.acquire(coordinator, {"ticket_id": "aged", "reservation_tokens": 100})
    assert aged["action"] == AdmissionAction.BYPASS.value
    assert aged["reason"] == AdmissionReason.AGED.value
    assert coordinator._state.lease_for_ticket("aged") is None
    await coordinator_cls.release(coordinator, owner["lease_id"])


async def test_admission_lease_uses_train_prefix_and_releases_after_backend_attempt() -> None:
    class RecordingAdmissionClient:
        def __init__(self) -> None:
            self.requests: list[dict[str, Any]] = []
            self.releases: list[str] = []

        async def acquire(self, request):
            self.requests.append(request)
            return {"lease_id": "lease-1"}

        async def release(self, lease_id):
            self.releases.append(lease_id)

    shard_cls = AgenticSessionShard.__ray_metadata__.modified_class
    shard = object.__new__(shard_cls)
    client = RecordingAdmissionClient()
    shard._admission_client = client
    shard.args = SimpleNamespace(
        agentic_admission_scope="all",
        agentic_admission_expected_decode_cap=20,
    )
    group = SimpleNamespace(rollout_mode="train")
    session = SimpleNamespace(group=group, protected_until_finalize=False)
    ir = InflightRequest(
        request_id="request-1",
        parent_state_hash="parent",
        rollout_id=0,
        kind=RequestKind.FRESH,
        abort_count=2,
        waiter=asyncio.get_running_loop().create_future(),
        wall_started_at=time.monotonic(),
        sampling_params={"max_new_tokens": 64},
        history_train_token_prefix=list(range(100)),
        pending_token_delta=list(range(8)),
    )

    with pytest.raises(RuntimeError, match="backend failure"):
        async with shard_cls._admission_lease(shard, session, ir):
            assert client.releases == []
            raise RuntimeError("backend failure")

    assert client.requests == [
        {
            "ticket_id": "request-1:2",
            "reservation_tokens": 128,
            "protected": False,
        }
    ]
    assert client.releases == ["lease-1"]


# --- SGLang abort and router recovery (agentic path) -------------------------


def _shard_new():
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard.args = SimpleNamespace(
        fully_async=True,
        partial_rollout=False,
        agentic_native_replay_dir=None,
        use_rollout_routing_replay=False,
    )
    shard._pending_backend_cleanups = {}
    return shard


def _requeue_ir(abort_count: int = 0, prefix=(300,)) -> InflightRequest:
    return InflightRequest(
        request_id="r1",
        parent_state_hash="hash",
        rollout_id=0,
        kind=RequestKind.FRESH,
        abort_count=abort_count,
        waiter=asyncio.get_running_loop().create_future(),
        wall_started_at=0.0,
        pending_token_delta=list(prefix),
    )


def _router_503() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://test/generate")
    response = httpx.Response(503, request=request, json={"error": {"code": "no_available_workers"}})
    return httpx.HTTPStatusError("router unavailable", request=request, response=response)


def _upstream_request_error() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://router/generate")
    response = httpx.Response(500, request=request, json={"error": {"code": "call_upstream_request_error"}})
    return httpx.HTTPStatusError("upstream request failed", request=request, response=response)


def _router_recovery_shard():
    shard = _shard_new()
    shard.args = SimpleNamespace(
        use_opd=False,
        fully_async=True,
        partial_rollout=False,
        partial_rollout_max_aborted_count=None,
        router_cb_timeout_duration_secs=0,
        agentic_native_replay_dir=None,
        use_rollout_routing_replay=False,
    )
    shard._train_generation_open = True
    shard._generation_gate_lock = asyncio.Lock()
    shard._state_revision = 0
    shard._state_changed = asyncio.Event()
    group = ResidentGroup(rollout_mode="train", group_id="g1", result_cells={}, sessions=[])
    group.ownership = GroupOwnership.RUNTIME
    session = _SessionRecord(
        group=group, session_id="s1", session_sampling_params={}, result_cell=_SessionResultCell()
    )
    session.forest = SessionForest
    group.sessions.append(session)
    group.result_cells[session.session_id] = session.result_cell
    shard._groups = {group.group_id: group}
    shard._session_records = {session.session_id: session}
    group.first_ir_seen_session_ids.add(session.session_id)
    shard._set_runtime_timeouts_active = AsyncMock()
    shard._dispatch_queued_irs_locked = lambda _session: None
    shard._notify_state_change = lambda _group=None: None

    @asynccontextmanager
    async def no_lease(*_args):
        yield

    shard._admission_lease = no_lease
    shard._sglang_request_permit = no_lease
    ir = _requeue_ir(prefix=(300,))
    ir.sampling_params = {"max_new_tokens": 8}
    session.live_irs.add(ir)
    return shard, group, session, ir


async def test_agentic_upstream_recovery_commits_one_response(monkeypatch):
    shard, _, session, ir = _router_recovery_shard()
    shard.args.agentic_reasoning_parser = shard.args.agentic_tool_call_parser = None
    shard._agent_cleanup_tasks = set()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    forest, obs = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = obs.state_hash
    ir.history_train_token_prefix = ir.history_rollout_token_prefix = [112]
    ir.pending_token_delta.clear()
    before = set(forest.nodes_by_hash)
    adapter = shard._generation_backend = _backend_adapter()
    adapter._args.agentic_max_resamples = 2
    workers = ["http://primary", "http://secondary"]
    adapter._worker_urls = AsyncMock(return_value=workers)
    generated, aborted = [], []

    async def send(url, payload, **_kwargs):
        if url.endswith("/abort_request"):
            aborted.append((url, payload["rid"]))
            return {}
        assert sorted(aborted) == sorted(
            (f"{worker}/abort_request", prev["rid"]) for prev in generated for worker in workers
        )
        for prev in generated:
            assert not (payload["rid"].startswith(prev["rid"]) or prev["rid"].startswith(payload["rid"]))
            assert payload == {**prev, "rid": payload["rid"]}
        generated.append(dict(payload))
        if len(generated) < 3:
            raise _upstream_request_error()
        return {
            "output_ids": [97],
            "meta_info": {"output_token_logprobs": [[-0.5, 97]], "finish_reason": {"type": "stop"}},
        }

    monkeypatch.setattr(runtime_mod, "post", send)
    runner = ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    await asyncio.wait_for(runner, 3)
    if session.cleanup_task is not None:
        await asyncio.wait_for(session.cleanup_task, 3)
    response = ir.waiter.result()
    assert "message" in response, response
    assert response["message"]["content"] == "a"
    assert len(generated) == 3
    (response_hash,) = set(forest.nodes_by_hash) - before
    sample = forest.build_sample(leaf_state_hash=response_hash, tokenizer=adapter.tokenizer)
    assert sample.tokens == [112, 97] and sample.rollout_log_probs == [-0.5]


@pytest.mark.parametrize("interruption", ["negative-ack", "pause"])
async def test_agentic_upstream_recovery_stops_at_interrupted_cleanup(monkeypatch, interruption):
    adapter = _backend_adapter()
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    generated, aborted = [], []
    cleanup_started, release = asyncio.Event(), asyncio.Event()

    async def send(url, payload, **_kwargs):
        if url.endswith("/generate"):
            generated.append(payload["rid"])
            assert len(generated) == 1, "Resampled before cleanup was confirmed"
            raise _upstream_request_error()
        aborted.append(payload["rid"])
        cleanup_started.set()
        if interruption == "pause":
            await release.wait()
        return {"success": interruption != "negative-ack"}

    monkeypatch.setattr(runtime_mod, "post", send)
    task = asyncio.create_task(adapter.generate(input_ids=[1], sampling_params={}, session_id="s", request_id="r"))
    try:
        if interruption == "pause":
            await asyncio.wait_for(cleanup_started.wait(), 3)
            # Let the in-flight cleanup finish after the pause has claimed the logical request.
            asyncio.get_running_loop().call_soon(release.set)
            await asyncio.wait_for(adapter.abort_request("r", retain_request=True), 3)
        with pytest.raises(httpx.HTTPStatusError, match="upstream request failed"):
            await asyncio.wait_for(task, 3)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert aborted and set(aborted) == set(generated) == {"r"}


@pytest.mark.parametrize(("budget", "expected_sends"), [(0, 1), (None, 2), (2, 3)])
async def test_agentic_resample_budget_exhaustion_retains_last_attempt(monkeypatch, budget, expected_sends):
    from uuid import UUID

    adapter = _backend_adapter()
    if budget is not None:
        adapter._args.agentic_max_resamples = budget
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    generated, aborted = [], []
    # The second candidate collides with the first wire RID "a" under SGLang prefix aborts.
    candidates = iter(UUID(hex=digit * 32) for digit in ("b", "a", "c"))
    monkeypatch.setattr(runtime_mod, "uuid", SimpleNamespace(uuid4=candidates.__next__))

    async def send(url, payload, **_kwargs):
        if url.endswith("/abort_request"):
            aborted.append(payload["rid"])
            return {}
        generated.append(payload["rid"])
        assert len(generated) <= expected_sends
        raise _upstream_request_error()

    monkeypatch.setattr(runtime_mod, "post", send)
    with pytest.raises(httpx.HTTPStatusError, match="upstream request failed"):
        await adapter.generate(input_ids=[1], sampling_params={}, session_id="s", request_id="a")
    assert len(set(generated)) == expected_sends
    assert all(not rid.startswith("a") for rid in generated[1:])
    assert aborted == generated[:-1]
    await adapter.abort_request("a")
    assert aborted == generated


async def test_agentic_resample_budget_does_not_restart_on_replacement_no_workers(monkeypatch):
    shard, _, session, ir = _router_recovery_shard()
    adapter = shard._generation_backend = _backend_adapter()
    adapter._args.agentic_max_resamples = 2
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    generated, aborted = [], []

    async def send(url, payload, **_kwargs):
        if url.endswith("/abort_request"):
            aborted.append(payload["rid"])
            return {}
        generated.append(payload["rid"])
        if len(generated) == 1:
            raise _upstream_request_error()
        raise _router_503()

    monkeypatch.setattr(runtime_mod, "post", send)
    shard._handle_infra_failure = AsyncMock()
    runner = ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    await asyncio.wait_for(runner, 4)
    assert len(generated) == len(set(generated)) == 2
    assert aborted == generated[:1]
    shard._handle_infra_failure.assert_awaited_once()


@pytest.mark.parametrize(
    "status,code,cleanup,drop",
    [
        pytest.param(502, "prefill_server_error", "unconfirmed", True, id="prefill-send-failure"),
        pytest.param(502, "prefill_server_error", None, False, id="missing-cleanup-header"),
        pytest.param(502, "decode_server_error", "unconfirmed", True, id="decode-send-failure"),
        pytest.param(502, "decode_server_error", None, False, id="decode-missing-cleanup-header"),
        pytest.param(502, "router_error", "unconfirmed", False, id="unrelated-router-error"),
        pytest.param(502, None, "unconfirmed", False, id="only-body-error-code"),
        pytest.param(503, "prefill_server_error", "unconfirmed", False, id="different-status"),
    ],
)
async def test_unconfirmed_pd_without_restart_spec_drops_group_and_releases_request_permit(
    monkeypatch, status, code, cleanup, drop
):
    from relax.utils import http_utils

    monkeypatch.delenv("RELAX_HICACHE_ADMIN_KEY_FILE", raising=False)
    shard, group, session, ir = _router_recovery_shard()
    del shard._admission_lease, shard._sglang_request_permit
    shard.args.agentic_admission_scope = "all"
    shard._admission_client = None
    shard._agent_cleanup_tasks, shard._permit_cleanup_tasks = set(), set()

    adapter = _backend_adapter()
    adapter._args.prefill_num_servers = 1
    shard._generation_backend = adapter
    coordinator_cls = AdmissionCoordinator.__ray_metadata__.modified_class
    coordinator = coordinator_cls(
        Namespace(
            agentic_program_admission=False,
            sglang_router_ip=adapter._args.sglang_router_ip,
            sglang_router_port=adapter._args.sglang_router_port,
            agentic_admission_max_wait_s=5,
            agentic_admission_headroom=1.0,
            agentic_admission_pressure_threshold=1.0,
            sglang_server_concurrency=1,
            rollout_num_gpus=1,
            rollout_num_gpus_per_engine=1,
        )
    )
    acquire = AsyncMock(wraps=coordinator.acquire_request_permit)
    release = AsyncMock(wraps=coordinator.release_request_permit)
    shard._sglang_request_limiter = SimpleNamespace(
        acquire_request_permit=SimpleNamespace(remote=acquire),
        release_request_permit=SimpleNamespace(remote=release),
        cancel_request_permit=SimpleNamespace(remote=coordinator.cancel_request_permit),
    )
    generate_rids, abort_rids = [], []
    headers = {"x-smg-error-code": code} if code is not None else {}
    if cleanup is not None:
        headers["x-sglang-pd-cleanup"] = cleanup

    def respond(request):
        if request.url.path == "/generate":
            assert request.method == "POST" and request.url.host == adapter._args.sglang_router_ip
            generate_rids.append(json.loads(request.content)["rid"])
            return httpx.Response(status, headers=headers, json={"error": {"code": code or "prefill_server_error"}})
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://prefill:8000"}]})
        assert request.url.path == "/abort_request" and request.url.host == "prefill"
        abort_rids.append(json.loads(request.content)["rid"])
        return httpx.Response(200, json={"success": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        adapter._managed_http = client
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
        try:
            await asyncio.wait_for(ir.runner_task, 3)
            assert len(generate_rids) == 1
            assert group.drop_committed and session.result_cell.terminal
            stream, results, take = _runtime_result_stream(session.session_id)
            take.return_value = (session.result_cell.take(),)
            await runtime_mod._take_session_results(stream, results)

            if drop:
                assert stream.recoverable_infra_failed
                assert stream.first_request_barrier.result() is False
                assert results[0].completion.result() is None
            else:
                assert not stream.recoverable_infra_failed
                with pytest.raises(RuntimeGroupError):
                    stream.first_request_barrier.result()
                with pytest.raises(RuntimeGroupError):
                    results[0].completion.result()
            release.assert_awaited_once_with(acquire.await_args.args[0])
            assert await asyncio.wait_for(coordinator.acquire_request_permit("next-group"), 1)
            assert coordinator._request_permits.locked()
            await coordinator.release_request_permit("next-group")

            shard._closed = True
            await asyncio.wait_for(asyncio.gather(session.cleanup_task, return_exceptions=True), 3)
            assert abort_rids == generate_rids
            assert not adapter._requests
        finally:
            shard._closed = True
            if session.cleanup_retry is not None:
                session.cleanup_retry.cancel()
            pending = tuple(shard._agent_cleanup_tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await coordinator.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_once", [False, True])
async def test_agentic_replay_cleanup_allows_backend_abort_while_storage_is_busy(monkeypatch, fail_once):
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayInventory
    from relax.distributed.replay_manager.storage import TQReplayStorage
    from tests.cpu.distributed.replay_manager.test_reference import MemoryBody

    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=8, publication_bytes=4096)
    body = MemoryBody()
    deletion_started, release = Event(), Event()

    def delete(keys):
        first = not deletion_started.is_set()
        deletion_started.set()
        assert release.wait(2), "Replay deletion blocked the session shard"
        if fail_once and first:
            raise ConnectionError("storage unavailable")
        body.delete(keys)

    inventory = ReplayInventory(config, delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    publication = store.begin_publication(kind="moe", layers=1, topk=1)
    publication.append(1, lambda _: np.array([[0]], dtype=np.int32))
    reference = publication.finish([1, 2])
    monkeypatch.setattr(service_mod.replay_manager, "replay_data_manager", SimpleNamespace(store=lambda: store))

    shard, _group, session, ir = _router_recovery_shard()
    shard._agent_cleanup_tasks = set()
    abort_called = asyncio.Event()

    async def abort_request(_request_id):
        abort_called.set()

    shard._generation_backend = SimpleNamespace(abort_request=abort_request)
    ir.backend_started = True
    session.replay.refs[reference.record] = reference
    shard._schedule_agent_cleanup(session, None)
    try:
        assert await asyncio.to_thread(deletion_started.wait, 2)
        await asyncio.wait_for(abort_called.wait(), 2)
        assert session.replay.refs == {reference.record: reference}
    finally:
        release.set()
        await asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True)
    if fail_once:
        assert shard._pending_backend_cleanups == {session.session_id: session}
        assert session.replay.refs == {reference.record: reference} and body.blocks
        shard._schedule_agent_cleanup(session, None)
        await asyncio.gather(*tuple(shard._agent_cleanup_tasks))
    assert not shard._pending_backend_cleanups
    assert not session.replay.refs and not body.blocks


@pytest.mark.asyncio
async def test_agentic_run_ir_requeues_empty_delta_abort_without_clearing_prefix():
    shard, _group, session, ir = _router_recovery_shard()
    ir.pending_logprob_delta = [-0.5]
    ir.pending_topk_token_ids_delta = [np.array([[300, 301]], dtype=np.int32)]
    ir.pending_topk_logprob_delta = [np.array([[-0.5, -2.0]], dtype=np.float32)]
    ir.pending_weight_version_delta = ["v1"]
    ir.pending_spec_info.add({"completion_tokens": 1})
    ir.pending_prefix_cache_delta["cached_tokens"] = 2

    async def generate(**_kwargs):
        return SimpleNamespace(new_tokens=[], new_log_probs=[], finish_type="abort", meta_info={}, elapsed=0.1)

    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=_FakeTokenizer())
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    assert list(session.queued_irs) == [ir]
    assert ir.pending_token_delta == [300] and ir.abort_count == 1
    assert ir.pending_logprob_delta == [-0.5]
    np.testing.assert_array_equal(ir.pending_topk_token_ids_delta[0], [[300, 301]])
    np.testing.assert_array_equal(ir.pending_topk_logprob_delta[0], [[-0.5, -2.0]])
    assert ir.pending_weight_version_delta == ["v1"]
    assert ir.pending_spec_info.completion_token_num == 1
    assert ir.pending_prefix_cache_delta["cached_tokens"] == 2


async def test_score_centering_reserved_tokens_survive_partial_resume_and_export(monkeypatch):
    adapter = _reserved_token_backend(monkeypatch)
    adapter.compiler.processor = SimpleNamespace()
    calls = []
    attempts = iter((([97, 98], "abort"), ([99, 100], "stop")))

    async def fake_post(_url, payload, **_kwargs):
        calls.append(list(payload["input_ids"]))
        tokens, finish_type = next(attempts)
        return {
            "output_ids": tokens,
            "meta_info": {
                "prompt_tokens": len(payload["input_ids"]),
                "output_token_logprobs": [[-1.0, token, None] for token in tokens],
                "output_top_logprobs": [[[-1.0, token, None], [-2.0, 101, None]] for token in tokens],
                "finish_reason": {"type": finish_type},
            },
        }

    monkeypatch.setattr(runtime_mod, "post", fake_post)
    shard, _group, session, ir = _router_recovery_shard()
    shard.args.agentic_reasoning_parser = shard.args.agentic_tool_call_parser = None
    shard._agent_cleanup_tasks = set()
    shard._generation_backend = adapter
    forest, observation = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    ir.history_train_token_prefix = ir.history_rollout_token_prefix = [112]
    ir.pending_token_delta = []
    for attempt in range(2):
        task = asyncio.create_task(shard._run_ir(session, ir))
        ir.runner_task = task
        await task
        if session.cleanup_task is not None:
            await session.cleanup_task
        if ir.waiter.done():
            ir.waiter.result()
        if attempt == 0:
            assert ir.pending_token_delta == [97, 98]
            assert ir.abort_count == 1
            assert session.queued_irs.popleft() is ir

    assert calls == [[112], [112, 97, 98]]
    assert ir not in session.live_irs and not session.queued_irs
    sample = forest.build_sample(
        leaf_state_hash=session.resp_state_hash_by_request_id[ir.request_id], tokenizer=adapter.tokenizer
    )
    assert sample.tokens == [112, 97, 98, 99, 100]
    assert sample.loss_mask == [1, 1, 1, 1]
    assert sample.rollout_log_probs == [-1.0, -1.0, -1.0, -1.0]
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[97, 101], [98, 101], [99, 101], [100, 101]])
    np.testing.assert_array_equal(sample.rollout_topk_log_probs, [[-1.0, -2.0]] * 4)
    np.testing.assert_array_equal(sample.rollout_topk_support_complete, [False] * 4)


async def _run_reasoning_request(
    parser, template, normalized, chunks, *, defaults=None, sample_kwargs=None, tool_parser=None, model_path=None
):
    pytest.importorskip("sglang.srt.parser.reasoning_parser")
    from jinja2 import Template

    from tests.cpu.agentic.test_eager_session_generation import harness

    tokenizer = _FakeTokenizer()
    tokenizer.name_or_path = model_path
    tokenizer.chat_template = template
    jinja = Template(template)
    tokenizer.apply_chat_template = lambda messages, **kwargs: jinja.render(messages=messages, **kwargs)
    sent_prompts = []

    async def generate(*, input_ids, **kwargs):
        chunk = chunks[len(sent_prompts)]
        sent_prompts.append(tokenizer.decode(input_ids))
        finish = "stop" if tool_parser else "length"
        if len(sent_prompts) < len(chunks):
            finish = "abort"
        return BackendGenerateResult(_chars(chunk), [-0.5] * len(chunk), finish, {}, 0.01)

    async with harness(
        agentic_reasoning_parser=parser,
        agentic_tool_call_parser=tool_parser,
        rollout_max_context_len=1024 if tool_parser else 100,
        rollout_max_response_len=512 if tool_parser else 32,
    ) as h:
        backend = h.shard._generation_backend
        backend.tokenizer = tokenizer
        backend.compiler = runtime_mod.SGLangMessageCompiler(
            tokenizer=tokenizer,
            processor=None,
            apply_chat_template_kwargs=defaults,
            reasoning_parser=parser,
            cpu_executor=None,
        )
        backend.tool_parser_adapter = backend.compiler.tool_parser_adapter
        backend.generate = generate
        samples = [
            Sample(prompt="p", index=i, metadata={"apply_chat_template_kwargs": sample_kwargs or {}}) for i in range(2)
        ]
        stream = await h.runtime.prepare_group(GroupInput("g", samples))
        session = h.shard._groups[stream.group_id].sessions[0]
        await h.runtime.resume_generation(0)
        await h.runtime.lease_group(stream, 0)
        response = await asyncio.wait_for(
            service_mod.AgenticChatAPIService.func_or_class._complete_generation(
                SimpleNamespace(),
                shard=h.runtime._shards[0].handle,
                session_id=session.session_id,
                normalized=normalized,
            ),
            timeout=5,
        )
        if tool_parser:
            assert response["finish_reason"] == ("tool_calls" if response["message"].get("tool_calls") else "stop")
        records = ()
        if normalized["reasoning"] is None:
            # An agent reuses its original request arguments to export a Chat Completions branch.
            records = (
                {
                    "name": "answer",
                    "messages": [*normalized["messages"], response["message"]],
                    "tools": normalized["tools"],
                    "chat_template_kwargs": normalized["chat_template_kwargs"],
                    "metadata": {},
                },
            )
        transport = h.shard._build_session_export_transport(
            session=session, reward=1.0, metadata={}, output_records=records, finalize_events={}
        )
        sample = TrainingFieldArtifact(transport.exports[0]["sample_payload"]).to_sample()
        return sent_prompts, response["message"], sample


# The original hybrid Qwen3 template only prefills an empty reasoning block when disabled.
_QWEN_HYBRID_TEMPLATE = (
    "{{ messages[-1].content }}{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


@pytest.mark.parametrize(
    "parser, template, user, kwargs, expected",
    [
        ("qwen3", _QWEN_HYBRID_TEMPLATE, "p", {}, {"content": "42"}),
        ("qwen3-thinking", _QWEN_HYBRID_TEMPLATE, "p", {}, {"content": "", "reasoning_content": "42"}),
        ("qwen3-thinking", _QWEN_HYBRID_TEMPLATE, "p", {"enable_thinking": False}, {"content": "42"}),
        ("qwen3", "{{ messages[-1].content }}", "explain <think>", {"enable_thinking": False}, {"content": "42"}),
        (
            "qwen3",
            "{{ messages[-1].content }}{% if add_generation_prompt %}<think>\n{% endif %}",
            "p",
            {},
            {"content": "", "reasoning_content": "42"},
        ),
    ],
)
async def test_agentic_qwen_response_uses_assistant_generation_prompt(parser, template, user, kwargs, expected):
    normalized = _normalized_chat_request(
        {"messages": [{"role": "user", "content": user}], "chat_template_kwargs": kwargs}
    )
    _, message, _ = await _run_reasoning_request(parser, template, normalized, ["42"])
    assert message == {"role": "assistant", **expected}


@pytest.mark.parametrize(
    "suffix, output, expected",
    [
        ("assistant\n<think>", "why</think>42", {"content": "42", "reasoning_content": "why"}),
        ("assistant\n", "42", {"content": "42"}),
    ],
)
async def test_agentic_mimo_parser_uses_assistant_prefix(suffix, output, expected):
    template = "{{ messages[-1].content }}{% if add_generation_prompt %}" + suffix + "{% endif %}"
    normalized = _normalized_chat_request({"messages": [{"role": "user", "content": "explain <think>"}]})
    _, message, _ = await _run_reasoning_request("mimo", template, normalized, [output])
    assert message == {"role": "assistant", **expected}


@pytest.mark.parametrize("protocol", ["messages", "chat"])
async def test_agentic_minimax_disables_thinking_with_native_mode(protocol):
    # MiniMax-M3 prefills a closer for disabled, an opener for enabled and neither for adaptive.
    template = (
        "{{ messages[-1].content }}{% if add_generation_prompt %}"
        "{% if thinking_mode == 'enabled' %}<mm:think>{% elif thinking_mode == 'disabled' %}</mm:think>{% endif %}"
        "{% endif %}"
    )
    messages = [{"role": "user", "content": "p"}]
    if protocol == "messages":
        normalized = service_mod._normalized_anthropic_request(
            {"messages": messages, "max_tokens": 2, "thinking": {"type": "disabled"}}
        )
        defaults, sample_kwargs = {"thinking_mode": "enabled"}, {}
    else:
        normalized = _normalized_chat_request({"messages": messages})
        defaults, sample_kwargs = {"thinking_mode": "adaptive"}, {"thinking": False}
    sent, message, sample = await _run_reasoning_request(
        "minimax-m3", template, normalized, ["42"], defaults=defaults, sample_kwargs=sample_kwargs
    )
    assert sent == ["p</mm:think>"] and message == {"role": "assistant", "content": "42"}
    assert sample.tokens == _chars("p</mm:think>42")


@pytest.mark.parametrize("protocol", ["responses", "messages", "chat", "chat_with_override"])
async def test_agentic_reasoning_request_controls_generation_and_resumed_response(protocol):
    # The template reads thinking_mode first; neither branch prefills a <think> marker.
    template = (
        "{{ messages[-1].content }}{% if add_generation_prompt %}{{ separator }}"
        "{% if thinking_mode is defined %}{{ 'reason' if thinking_mode == 'thinking' else 'answer' }}"
        "{% elif thinking %}reason{% else %}answer{% endif %}{% endif %}"
    )
    sample_kwargs = {}
    if protocol == "responses":
        normalized = service_mod._normalized_responses_request({"input": "p", "reasoning": {"effort": "high"}})
    elif protocol == "messages":
        normalized = service_mod._normalized_anthropic_request(
            {"messages": [{"role": "user", "content": "p"}], "max_tokens": 2, "thinking": {"type": "disabled"}}
        )
    else:
        request = {"messages": [{"role": "user", "content": "p"}]}
        if protocol == "chat_with_override":
            request["chat_template_kwargs"] = {"thinking": False}
            sample_kwargs = {"thinking_mode": "thinking"}
        else:
            sample_kwargs = {"thinking": True}
        normalized = _normalized_chat_request(request)

    thinking = protocol in {"responses", "chat"}
    if thinking:
        prompt, chunks = "p:reason", ["why", "</think>42"]
        expected = {"content": "42", "reasoning_content": "why"}
    else:
        prompt, chunks, expected = "p:answer", ["4", "2"], {"content": "42"}

    sent_prompts, message, sample = await _run_reasoning_request(
        "deepseek-v3",
        template,
        normalized,
        chunks,
        defaults={"thinking_mode": "chat" if thinking else "thinking", "separator": ":"},
        sample_kwargs=sample_kwargs,
    )
    assert sent_prompts == [prompt, prompt + chunks[0]]
    assert message == {"role": "assistant", **expected}
    output = "".join(chunks)
    assert sample.tokens == _chars(prompt + output)
    assert sample.rollout_log_probs == [-0.5] * len(output)


async def _run_deepseek_tool_request(
    tmp_path: Path, output: str, *, thinking: bool = True, model_type: str = "deepseek_v4"
) -> tuple[dict[str, Any], Sample]:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    function = {
        "name": "search",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
    }
    normalized = _normalized_chat_request(
        {"messages": [{"role": "user", "content": "p"}], "tools": [{"type": "function", "function": function}]}
    )
    template = "{{ messages[-1].content }}" + ("{% if add_generation_prompt %}<think>{% endif %}" if thinking else "")
    raw = ("why</think>" if thinking else "") + output
    _, message, sample = await _run_reasoning_request(
        "deepseek-v4" if thinking else None,
        template,
        normalized,
        [raw],
        tool_parser="deepseekv4",
        model_path=str(tmp_path),
    )
    assert message.get("reasoning_content") == ("why" if thinking else None)
    assert sample.tokens == _chars(("p<think>" if thinking else "p") + raw)
    assert sample.rollout_log_probs == [-0.5] * len(raw)
    return message, sample


async def test_agentic_deepseek_repairs_dsml_for_execution_only(tmp_path: Path) -> None:
    message, _ = await _run_deepseek_tool_request(
        tmp_path,
        'before<｜DSML｜tool_calls><tool_search><parameter name="query">001 &amp; 上海</parameter>'
        '<parameter name="limit">3</parameter></tool_search></｜DSML｜tool_calls>\n'
        '<｜DSML｜tool_calls><｜DSML｜invoke name="search">{"query":"\\u003c/｜DSML｜invoke>"}</｜DSML｜invoke></｜DSML｜tool_calls>'
        "<｜end▁of▁sentence｜>",
    )
    assert message["content"] == "before"
    assert [json.loads(call["function"]["arguments"]) for call in message["tool_calls"]] == [
        {"query": "001 &amp; 上海", "limit": 3},
        {"query": "</｜DSML｜invoke>"},
    ]


@pytest.mark.parametrize(
    "output, thinking",
    [
        pytest.param('<｜DSML｜invoke name="search">{"query":"unfinished', False, id="bare-no-thinking"),
        pytest.param(
            '<｜DSML｜tool_calls><｜DSML｜invoke name="search">{"query":"first"}</｜DSML｜invoke>'
            '<｜DSML｜invoke name="search">{"query":"unfinished',
            True,
            id="truncated-batch",
        ),
        pytest.param(
            '<｜DSML｜tool_calls><｜DSML｜invoke name="search"><｜DSML｜parameter name="query" string="true">'
            'a</parameter></invoke><invoke name="search"><parameter name="query" string="true">'
            "b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
            False,
            id="mixed-delimiters-across-invocations",
        ),
    ],
)
async def test_agentic_deepseek_invalid_dsml_preserves_text_without_partial_execution(
    tmp_path: Path, output: str, thinking: bool
) -> None:
    message, sample = await _run_deepseek_tool_request(tmp_path, output, thinking=thinking)
    assert message["content"] == output
    assert "tool_calls" not in message
    assert sample.metadata["response_parser"]["tool_calls_executed"] is False
    assert sample.metadata["response_parser"]["tool_parse_error"]


async def test_agentic_tool_parser_without_model_adapter_uses_native_sglang(tmp_path: Path) -> None:
    # A matching parser name alone must not enable V4's required-argument policy.
    message, sample = await _run_deepseek_tool_request(
        tmp_path, '<｜DSML｜invoke name="search"/>', model_type="deepseek_v41"
    )
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {}
    assert "response_parser" not in sample.metadata


async def test_score_centering_partial_attempts_commit_aligned_candidates() -> None:
    shard, _group, session, ir = _router_recovery_shard()
    shard.args.agentic_reasoning_parser = None
    shard.args.agentic_tool_call_parser = None
    shard._generation_backend = SimpleNamespace(tokenizer=_FakeTokenizer())
    forest, observation = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    ir.pending_token_delta = []
    for token, logprob, finish_type in ((97, 0.0, "abort"), (98, -0.5, "stop")):
        shard._apply_generate_result(
            ir,
            BackendGenerateResult(
                new_tokens=[token],
                new_log_probs=[logprob],
                finish_type=finish_type,
                meta_info={"prompt_tokens": 1},
                elapsed=0.1,
                new_topk_token_ids=np.array([[token, -1 if token == 97 else 100]], dtype=np.int32),
                new_topk_log_probs=np.array([[logprob, -np.inf if token == 97 else -2.0]], dtype=np.float32),
                new_topk_support_complete=np.array([True]) if token == 97 else None,
            ),
        )
    ir.pending_status = "completed"
    shard._terminal_response_locked(session=session, ir=ir, finish_type="stop")
    sample = forest.build_sample(
        leaf_state_hash=session.resp_state_hash_by_request_id[ir.request_id], tokenizer=_FakeTokenizer()
    )
    assert sample.tokens == [112, 97, 98]
    assert sample.rollout_log_probs == [0.0, -0.5]
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[97, -1], [98, 100]])
    np.testing.assert_array_equal(sample.rollout_topk_log_probs, [[0.0, -np.inf], [-0.5, -2.0]])
    np.testing.assert_array_equal(sample.rollout_topk_support_complete, [True, False])


@pytest.mark.parametrize("capacity_limit", ["budget", "backend_error", "zero_decode"])
async def test_agentic_context_exhaustion_preserves_partial_generation(capacity_limit: str) -> None:
    shard, _group, session, ir = _router_recovery_shard()
    shard._trajectory_recorder = ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    session.observation = SessionObservation()
    session.observation.begin_call(ir.request_id)
    shard.args.agentic_reasoning_parser = None
    shard.args.agentic_tool_call_parser = None
    shard._max_context_len = lambda _group: 100
    forest, observation = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    ir.history_train_token_prefix = [112]
    ir.history_rollout_token_prefix = [112]
    ir.pending_token_delta = []
    for token, logprob in ((97, -1.0), (98, -0.5)):
        shard._apply_generate_result(
            ir,
            BackendGenerateResult(
                new_tokens=[token],
                new_log_probs=[logprob],
                finish_type="abort",
                meta_info={"prompt_tokens": 1},
                elapsed=0.1,
                new_topk_token_ids=np.array([[token, 100]], dtype=np.int32),
                new_topk_log_probs=np.array([[logprob, -2.0]], dtype=np.float32),
            ),
        )
    generate = AsyncMock(
        side_effect=runtime_mod.BackendContextLengthExceededError("context full")
        if capacity_limit == "backend_error"
        else None,
        return_value=BackendGenerateResult(
            new_tokens=[],
            new_log_probs=[],
            finish_type="length",
            meta_info={"finish_reason": {"type": "length", "length": 0}, "prompt_tokens": 3},
            elapsed=0.1,
        ),
    )
    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=_FakeTokenizer())
    if capacity_limit == "budget":
        ir.sampling_params["max_new_tokens"] = 2
        session.queued_irs.append(ir)
        # Exercise dispatch itself; the recovery fixture normally disables it.
        del shard._dispatch_queued_irs_locked
        shard._dispatch_queued_irs_locked(session)
        generate.assert_not_awaited()
    else:
        task = asyncio.create_task(shard._run_ir(session, ir))
        ir.runner_task = task
        await task
        generate.assert_awaited_once()

    payload = ir.waiter.result()
    assert payload["finish_reason"] == "length"
    assert payload["message"]["content"] == "ab"
    assert payload["usage"]["completion_tokens"] == 2
    assert (
        session.observation.calls[ir.request_id]["resp_state_hash"]
        == session.resp_state_hash_by_request_id[ir.request_id]
    )
    assert ir not in session.live_irs and not session.queued_irs
    sample = forest.build_sample(
        leaf_state_hash=session.resp_state_hash_by_request_id[ir.request_id], tokenizer=_FakeTokenizer()
    )
    assert sample.status is Sample.Status.TRUNCATED
    assert sample.tokens == [112, 97, 98]
    assert sample.rollout_log_probs == [-1.0, -0.5]
    np.testing.assert_array_equal(sample.rollout_topk_token_ids, [[97, 100], [98, 100]])
    np.testing.assert_array_equal(sample.rollout_topk_log_probs, [[-1.0, -2.0], [-0.5, -2.0]])


async def test_agentic_observation_preserves_tool_call_finish_reason(monkeypatch) -> None:
    shard, _, session, ir = _router_recovery_shard()
    shard.args.agentic_reasoning_parser = None
    shard._trajectory_recorder = ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    session.observation = SessionObservation()
    session.observation.begin_call(ir.request_id)
    session.forest, prompt = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    ir.parent_state_hash = prompt.state_hash
    ir.pending_token_delta = []
    shard._generation_backend = SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        generate=AsyncMock(return_value=BackendGenerateResult([97], [-0.1], "stop", {}, 0.1)),
    )
    tool_call = {"id": "call-1", "type": "function", "function": {"name": "search", "arguments": "{}"}}
    message = {"role": "assistant", "content": "", "tool_calls": [tool_call]}
    monkeypatch.setattr(service_mod, "_decode_response_payload", lambda **_: ([message], True))

    ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    await ir.runner_task

    assert ir.waiter.result()["finish_reason"] == "tool_calls"
    call = session.observation.calls[ir.request_id]
    assert call["finish_reason"] == "tool_calls"
    assert call["attempts"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("backend_error", [False, True])
async def test_agentic_no_decode_capacity_returns_context_error_without_commit(backend_error: bool) -> None:
    shard, _group, session, ir = _router_recovery_shard()
    shard._trajectory_recorder = ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    session.observation = SessionObservation()
    session.observation.begin_call(ir.request_id)
    shard._max_context_len = lambda _group: 100
    ir.pending_token_delta = []
    ir.history_train_token_prefix = [112]
    ir.history_rollout_token_prefix = [112]
    forest, observation = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "p"}],
        train_token_delta=[112],
        rollout_token_delta=[112],
    )
    session.forest = forest
    ir.parent_state_hash = observation.state_hash
    initial_nodes = dict(forest.nodes_by_hash)
    generate = AsyncMock(
        side_effect=runtime_mod.BackendContextLengthExceededError("context full") if backend_error else None,
        return_value=BackendGenerateResult(
            new_tokens=[],
            new_log_probs=[],
            finish_type="length",
            meta_info={"finish_reason": {"type": "length", "length": 0}},
            elapsed=0.1,
        ),
    )
    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=_FakeTokenizer())
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    payload = ir.waiter.result()
    assert payload["error"]["code"] == "context_length_exceeded"
    if not backend_error:
        assert session.observation.calls[ir.request_id]["finish_reason"] == "length"
    assert ir not in session.live_irs and not session.queued_irs
    assert forest.nodes_by_hash == initial_nodes
    assert session.resp_state_hash_by_request_id == {}


@pytest.mark.asyncio
async def test_agentic_eval_abort_fails_instead_of_requeueing():
    shard, group, session, ir = _router_recovery_shard()
    group.rollout_mode = "eval"

    async def generate(**_kwargs):
        return SimpleNamespace(new_tokens=[], new_log_probs=[], finish_type="abort", meta_info={}, elapsed=0.1)

    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=_FakeTokenizer())
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    assert list(session.queued_irs) == []
    assert ir not in session.live_irs
    with pytest.raises(RuntimeGroupError, match="evaluation request"):
        await ir.waiter


@pytest.mark.asyncio
async def test_agentic_persistent_router_503_fails_after_one_wait(monkeypatch):
    shard, _group, session, ir = _router_recovery_shard()
    calls, failures = [], []
    adapter = _backend_adapter()
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])

    async def rejected(url, payload, **_kwargs):
        calls.append(payload["rid"])
        raise _router_503()

    async def handle_failure(_session, error):
        failures.append(error)

    async def sleep(_seconds):
        pass

    shard._generation_backend = adapter
    shard._handle_infra_failure = handle_failure
    monkeypatch.setattr(runtime_mod, "post", rejected)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    assert len(calls) == 2
    assert len(failures) == 1 and isinstance(failures[0], RuntimeGroupError)
    assert not ir.backend_started
    assert not adapter._requests


@pytest.mark.parametrize("failure", ["unclassified-503", "model-error", "transport", "no-workers"])
async def test_generation_failure_aborts_only_potentially_dispatched_requests(monkeypatch, failure):
    adapter = _backend_adapter()
    adapter._args.use_rollout_mm_embedding_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    aborted = []

    async def post(url, payload, **_kwargs):
        if url.endswith("/abort_request"):
            aborted.append(payload["rid"])
            return {}
        request = httpx.Request("POST", url)
        if failure == "transport":
            raise httpx.ConnectError("connection interrupted", request=request)
        if failure == "no-workers":
            raise _router_503()
        if failure == "model-error":
            response = httpx.Response(500, request=request, json={"error": {"code": "model_error"}})
        else:
            response = httpx.Response(503, request=request, text="Service unavailable")
        raise httpx.HTTPStatusError("unclassified failure", request=request, response=response)

    monkeypatch.setattr(runtime_mod, "post", post)
    error_type = httpx.ConnectError if failure == "transport" else httpx.HTTPStatusError
    with pytest.raises(error_type):
        await adapter.generate(input_ids=[1, 2], sampling_params={}, session_id=None, request_id="ambiguous")
    adapter._args.use_rollout_mm_embedding_replay = False
    await adapter.abort_request("ambiguous")
    assert aborted == ([] if failure == "no-workers" else ["relax-mm-ambiguous"])
    assert not adapter._requests


@pytest.mark.parametrize("fail_fast", [False, True])
async def test_routed_generation_does_not_resend_after_ambiguous_failure(monkeypatch, fail_fast):
    from relax.utils import http_utils

    adapter = _backend_adapter()
    adapter._args.use_rollout_mm_embedding_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    sends, aborted = [], []

    def handler(request):
        if request.url.path == "/abort_request":
            aborted.append(json.loads(request.content)["rid"])
            return httpx.Response(200, json={})
        sends.append(request)
        if len(sends) == 1:
            raise httpx.ReadError("response lost after possible dispatch", request=request)
        return httpx.Response(503, json={"error": {"code": "no_available_workers"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter._managed_http = client
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        with pytest.raises(httpx.ReadError):
            await adapter.generate(
                input_ids=[1, 2],
                sampling_params={},
                session_id=None,
                request_id="ambiguous-eval",
                evaluation=True,
                fail_fast_no_workers=fail_fast,
            )
        assert len(sends) == 1
        await adapter.abort_request("ambiguous-eval")
        await adapter.abort_request("ambiguous-eval")
    assert aborted == ["ambiguous-eval"]


async def test_shard_rejects_duplicate_before_dispatch_and_preserves_original_abort(monkeypatch):
    shard, group, session, ir = _router_recovery_shard()
    adapter = _backend_adapter()
    adapter._args.use_rollout_mm_embedding_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = adapter
    request_id = service_mod._backend_request_id(ir)
    generated, aborted = [], []

    async def post(url, payload, **_kwargs):
        if url.endswith("/abort_request"):
            aborted.append(payload["rid"])
            return {}
        generated.append(payload["rid"])
        if len(generated) == 1:
            raise httpx.ReadError("worker accepted but response was lost")
        request = httpx.Request("POST", url)
        response = httpx.Response(400, request=request, json={"error": {"message": "Duplicate request ID detected"}})
        response.raise_for_status()

    monkeypatch.setattr(runtime_mod, "post", post)
    with pytest.raises(httpx.ReadError):
        await adapter.generate(input_ids=[1], sampling_params={}, session_id=session.session_id, request_id=request_id)

    ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    await asyncio.wait_for(ir.runner_task, 2)
    error = ir.waiter.exception()
    assert len(generated) == 1 and generated[0] != request_id and not aborted
    assert isinstance(error, runtime_mod.BackendRequestConflictError)
    assert not ir.backend_started and session.phase is service_mod.SessionPhase.ACTIVE
    assert not session.result_cell.terminal and not group.drop_committed
    await adapter.abort_request(request_id)
    assert aborted == generated


@pytest.mark.parametrize("rollout_mode,abort_failures", [("train", 0), ("eval", 0), ("train", 1), ("eval", 2)])
async def test_shard_response_loss_aborts_original_wire_id_and_retains_failed_cleanup(
    monkeypatch, rollout_mode, abort_failures
):
    shard, group, session, ir = _router_recovery_shard()
    group.rollout_mode = rollout_mode
    shard._agent_cleanup_tasks = set()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    adapter = _backend_adapter()
    adapter._args.use_rollout_mm_embedding_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = adapter
    generated, aborted = [], []

    async def post(url, payload, **_kwargs):
        if url.endswith("/generate"):
            generated.append(payload["rid"])
            raise httpx.ReadError("worker accepted but response was lost")
        assert url.endswith("/abort_request")
        assert session.phase is service_mod.SessionPhase.FINALIZING
        assert ir.backend_started
        aborted.append(payload["rid"])
        if len(aborted) <= abort_failures:
            raise ConnectionError("abort acknowledgement unavailable")
        return {}

    monkeypatch.setattr(runtime_mod, "post", post)
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await asyncio.wait_for(runner, 2)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 2)
    assert len(generated) == 1
    assert aborted
    assert isinstance(session.result_cell.payload, RuntimeGroupError)
    assert session.live_irs == ({ir} if abort_failures else set())
    if abort_failures:
        assert ir.backend_started
        assert list(shard._pending_backend_cleanups.values()) == [session]
        assert [attempt.wire_id for attempt in adapter._requests.values()] == generated
        # The same Session cleanup owns retries and all later resource release.
        for _ in range(abort_failures):
            shard._schedule_agent_cleanup(session, session.result_cell.payload)
            while shard._agent_cleanup_tasks:
                await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 2)
    assert aborted == generated * (abort_failures + 1)
    assert not ir.backend_started
    assert not adapter._requests and not shard._pending_backend_cleanups


@pytest.mark.parametrize("finish_mode", ["concurrent-finish", "cancel-at-ack"])
async def test_shard_failed_request_cleanup_survives_finish_and_cancellation(monkeypatch, finish_mode):
    shard, _group, session, ir = _router_recovery_shard()
    shard._agent_cleanup_tasks = set()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    adapter = _backend_adapter()
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = adapter
    entered, acknowledge = asyncio.Event(), asyncio.Event()
    aborted = []

    async def post(url, payload, **_kwargs):
        if url.endswith("/generate"):
            raise httpx.ReadError("response lost after dispatch")
        aborted.append(payload["rid"])
        entered.set()
        await acknowledge.wait()
        if finish_mode == "cancel-at-ack":
            for task in tuple(shard._agent_cleanup_tasks):
                if task.get_name() == f"backend-cleanup:{session.session_id}":
                    task.cancel()
        return {}

    monkeypatch.setattr(runtime_mod, "post", post)
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await asyncio.wait_for(entered.wait(), 2)
    assert ir in session.live_irs and ir.backend_started
    assert session.result_cell.terminal
    assert shard._pending_backend_cleanups
    finishing = None
    if finish_mode == "concurrent-finish":
        finishing = asyncio.create_task(shard._finish_session(session, None))
        await asyncio.wait_for(asyncio.shield(finishing), 2)
    acknowledge.set()
    await asyncio.wait_for(asyncio.gather(runner, return_exceptions=True), 2)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 2)
    if shard._pending_backend_cleanups:
        shard._schedule_agent_cleanup(session, session.result_cell.payload)
        while shard._agent_cleanup_tasks:
            await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks)), 2)
    assert len(aborted) == 1
    assert session.result_cell.terminal
    assert not ir.backend_started and not shard._pending_backend_cleanups
    assert not adapter._requests


async def test_unresponsive_abort_does_not_block_group_after_agent_timeout(monkeypatch):
    shard, group, session, ir = _router_recovery_shard()
    shard._agent_cleanup_tasks = set()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    adapter = _backend_adapter()
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = adapter
    abort_entered = asyncio.Event()
    acknowledge = asyncio.Event()

    async def post(url, payload, **_kwargs):
        if url.endswith("/generate"):
            raise httpx.ReadError("worker accepted then disconnected")
        abort_entered.set()
        await acknowledge.wait()
        return {}

    monkeypatch.setattr(runtime_mod, "post", post)
    monkeypatch.setattr(service_mod, "_BACKEND_CONTROL_TIMEOUT_S", 0.05)
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await asyncio.wait_for(runner, 1)
    await asyncio.wait_for(abort_entered.wait(), 1)
    assert session.result_cell.terminal and group.terminal
    assert ir.backend_started and shard._pending_backend_cleanups
    # The real process watcher also sees a completed logical Session; an agent
    # timeout cannot strand a Group behind the unresponsive abort RPC.
    session.first_ir_ready.set()
    process_wait = asyncio.create_task(asyncio.sleep(0, result=service_mod.AgentExecutionError("agent timed out")))
    await asyncio.wait_for(shard._watch_agent_process(session, process_wait), 1)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 1)
    assert group.terminal and adapter._requests and shard._pending_backend_cleanups
    acknowledge.set()
    shard._schedule_agent_cleanup(session, session.result_cell.payload)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 1)
    assert not adapter._requests and not shard._pending_backend_cleanups


@pytest.mark.parametrize("timeout_before_registration", [False, True])
async def test_terminal_cleanup_aborts_generation_registered_after_first_ack(monkeypatch, timeout_before_registration):
    shard, _, session, ir = _router_recovery_shard()
    shard._agent_cleanup_tasks = set()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    backend = _backend_adapter()
    backend._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = backend
    sent, first_abort, register, stopped = (asyncio.Event() for _ in range(4))
    generated, aborted = [], []

    async def post(url, payload, **_kwargs):
        rid = payload["rid"]
        if url.endswith("/generate"):
            generated.append(rid)
            sent.set()
            await register.wait()
            await stopped.wait()
            return {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}}
        assert url == "http://worker/abort_request"
        aborted.append(rid)
        if register.is_set() and rid == generated[0]:
            stopped.set()
        first_abort.set()
        return {}

    monkeypatch.setattr(runtime_mod, "post", post)
    if timeout_before_registration:
        monkeypatch.setattr(service_mod, "_BACKEND_CONTROL_TIMEOUT_S", 0.05)
    ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    await asyncio.wait_for(sent.wait(), 2)
    await shard._finish_session(session, None)
    await asyncio.wait_for(first_abort.wait(), 2)
    assert session.result_cell.terminal and ir.backend_started
    if timeout_before_registration:
        await asyncio.wait_for(session.cleanup_task, 2)
        assert ir.runner_task is not None and not ir.runner_task.done()
        assert session.session_id in shard._pending_backend_cleanups
        shard._schedule_agent_cleanup(session, None)
    register.set()
    await asyncio.wait_for(session.cleanup_task, 2)
    assert stopped.is_set() and aborted == generated * 2
    assert not ir.backend_started and not shard._pending_backend_cleanups


async def test_pause_abort_keeps_wire_id_until_ambiguous_generation_is_cleaned_up(monkeypatch):
    shard, _, session, ir = _router_recovery_shard()
    shard._agent_cleanup_tasks = set()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    adapter = _backend_adapter()
    adapter._args.use_rollout_mm_embedding_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = adapter
    entered, acknowledged, lose_response = asyncio.Event(), asyncio.Event(), asyncio.Event()
    generated, aborted = [], []

    async def post(url, payload, **_kwargs):
        if url.endswith("/generate"):
            generated.append(payload["rid"])
            entered.set()
            await lose_response.wait()
            raise httpx.ReadError("response lost after pause acknowledged abort")
        aborted.append(payload["rid"])
        acknowledged.set()
        return {}

    monkeypatch.setattr(runtime_mod, "post", post)
    ir.runner_task = asyncio.create_task(shard._run_ir(session, ir))
    await asyncio.wait_for(entered.wait(), 2)
    pause = asyncio.create_task(shard._interrupt_running_requests())
    await asyncio.wait_for(acknowledged.wait(), 2)
    lose_response.set()
    await asyncio.wait_for(pause, 2)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks)), 2)
    assert len(generated) == 1
    assert aborted == generated * 2
    assert not ir.backend_started and not adapter._requests


@pytest.mark.parametrize("managed", [False, True])
async def test_parameter_rejection_fails_only_current_ir(monkeypatch, managed, caplog):
    shard, group, session, ir, _host, _manager = _managed_shard_session()
    if not managed:
        session.lora_key = None
    adapter = _backend_adapter()
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    shard._generation_backend = adapter
    request = httpx.Request("POST", "http://worker/generate")
    response = httpx.Response(400, request=request, json={"error": "invalid sampling parameter"})

    async def rejected(*_args, **_kwargs):
        raise httpx.HTTPStatusError("invalid parameter", request=request, response=response)

    adapter._managed_post = rejected
    monkeypatch.setattr(runtime_mod, "post", rejected)
    sibling = _requeue_ir()
    sibling.request_id = "sibling"
    session.live_irs.add(sibling)
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await asyncio.wait_for(runner, 1)
    with pytest.raises(httpx.HTTPStatusError) as exc:
        await ir.waiter
    (record,) = (r for r in caplog.records if r.exc_info and r.exc_info[1] is exc.value)
    assert record.exc_info[2] is not None
    assert session.session_id in record.getMessage() and ir.request_id in record.getMessage()
    assert session.live_irs == {sibling}
    assert session.phase is service_mod.SessionPhase.ACTIVE
    assert not session.result_cell.terminal and not group.drop_committed
    assert not adapter._requests and not shard._pending_backend_cleanups
    session.live_irs.clear()
    sibling.waiter.cancel()
    if managed:
        await shard._release_lora_session(session)


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [[], [100, 200]])
@pytest.mark.parametrize("observe", [False, True])
async def test_agentic_router_503_waits_once_without_losing_prefix(monkeypatch, tmp_path, history, observe):
    from relax.agentic.observability import SessionObservation, ShardTrajectoryRecorder
    from relax.utils.http_utils import post_observation

    shard, _group, session, ir = _router_recovery_shard()
    ir.history_rollout_token_prefix = history
    calls, sleeps = [], []
    if observe:
        session.observation = SessionObservation()
        shard._trajectory_recorder = ShardTrajectoryRecorder(
            Namespace(
                dump_agentic_obs=str(tmp_path),
                agentic_obs_run_id="retry",
                dump_agentic_obs_media=False,
            ),
            shard_ordinal=0,
        )

    async def generate(**kwargs):
        assert (post_observation.get() is not None) is observe
        calls.append(kwargs)
        if len(calls) == 1:
            raise _router_503()
        return SimpleNamespace(new_tokens=[7], new_log_probs=[], finish_type="stop", meta_info={}, elapsed=0.0)

    async def sleep(seconds):
        assert post_observation.get() is None
        sleeps.append(seconds)

    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=_FakeTokenizer())
    shard._apply_generate_result = lambda request, result, **_: request.pending_token_delta.extend(result.new_tokens)
    shard._terminal_response_locked = lambda **_kwargs: {"ok": True}
    monkeypatch.setattr(asyncio, "sleep", sleep)
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await task

    assert len(calls) == 2 and calls[0]["request_id"] == calls[1]["request_id"]
    assert calls[0]["input_ids"] == calls[1]["input_ids"] == [*history, 300]
    assert calls[0]["sampling_params"] == calls[1]["sampling_params"] == {"max_new_tokens": 7}
    assert sleeps == [2.0]
    assert ir.pending_token_delta == [300, 7]
    assert ir.waiter.result() == {"ok": True}
    if observe:
        await shard._trajectory_recorder.aclose()
        observation = session.observation
        assert observation.request_count == 1 and observation.attempt_count == 2
        assert observation.generated_tokens == 1 and observation.token_count_complete
        attempts = observation.calls[ir.request_id]["attempts"]
        assert [attempt["status"] for attempt in attempts] == ["failed", "completed"]
        assert all(attempt["started_at"] <= attempt["finished_at"] for attempt in attempts)


@pytest.mark.asyncio
async def test_agentic_router_wait_is_cancelled_as_pre_dispatch_by_pause(monkeypatch):
    shard, _group, session, ir = _router_recovery_shard()
    wait_started = asyncio.Event()
    never = asyncio.Event()

    async def generate(**_kwargs):
        raise _router_503()

    async def sleep(_seconds):
        wait_started.set()
        await never.wait()

    abort_request = AsyncMock()
    shard._generation_backend = SimpleNamespace(generate=generate, abort_request=abort_request)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await wait_started.wait()
    await asyncio.wait_for(shard.pause_generation(), timeout=1)

    assert task.done() and list(session.queued_irs) == [ir]
    assert ir.pending_token_delta == [300] and ir.backend_started is False
    abort_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_agentic_503_is_pre_dispatch_before_permit_cleanup_finishes():
    shard, _group, session, ir = _router_recovery_shard()
    release_started = asyncio.Event()
    never = asyncio.Event()

    @asynccontextmanager
    async def slow_release_permit(hint=None):
        try:
            yield
        finally:
            release_started.set()
            await never.wait()

    async def generate(**_kwargs):
        raise _router_503()

    abort_request = AsyncMock()
    shard._sglang_request_permit = slow_release_permit
    shard._generation_backend = SimpleNamespace(generate=generate, abort_request=abort_request)
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await release_started.wait()
    await asyncio.wait_for(shard.pause_generation(), timeout=1)

    assert task.done() and list(session.queued_irs) == [ir]
    assert ir.backend_started is False
    abort_request.assert_not_awaited()


def _managed_shard_session():
    shard, group, session, ir = _router_recovery_shard()
    shard._trajectory_recorder = service_mod.ShardTrajectoryRecorder(shard.args, shard_ordinal=0)
    host, manager = host_with_version()
    manager.register_shard("s", "boot")
    shard._lora_runtime = SimpleNamespace(
        bind=remote(host.bind),
        route=remote(host.route),
        release=remote(host.release),
        advance_watermark=remote(host.advance_watermark),
        close_shard=remote(host.close_shard),
    )
    shard._lora_release_lock = asyncio.Lock()
    shard._lora_shard_id = "s"
    shard._lora_instance_id = "boot"
    shard._lora_sequence = 1
    shard._lora_live_sequences = {0}
    shard._lora_pending_releases = set()
    shard._agent_cleanup_tasks = set()
    shard._permit_cleanup_tasks = set()
    shard._session_records = {session.session_id: session}
    session.lora_key = SessionKey("s", "boot", 0)
    return shard, group, session, ir, host, manager


async def test_managed_session_bind_lost_reply_retries_original_key():
    shard, _group, session, _ir, host, manager = _managed_shard_session()

    async def lost_reply(key):
        await host.bind(key)
        raise TimeoutError("lost bind reply")

    shard._lora_runtime.bind = remote(lost_reply)
    with pytest.raises(TimeoutError):
        await shard._bind_lora_session(session)
    publish(manager, 1)
    shard._lora_runtime.bind = remote(host.bind)
    bound = await shard._bind_lora_session(session)
    assert bound.version_id == 0
    assert manager.publication(0).session_count == 1
    assert manager.publication(1).session_count == 0


async def test_managed_session_finish_publishes_before_pending_bind_cleanup():
    shard, group, session, ir, host, manager = _managed_shard_session()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def delayed_bind(key):
        binding = await host.bind(key)
        entered.set()
        await resume.wait()
        return binding

    shard._lora_runtime.bind = remote(delayed_bind)
    backend = SimpleNamespace(generate=AsyncMock(), abort_request=AsyncMock(), release_routing_key=AsyncMock())
    shard._generation_backend = backend
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await entered.wait()
    closing = asyncio.create_task(shard._finish_session(session, None))
    assert await asyncio.wait_for(closing, 2) is None
    assert session.result_cell.terminal and session not in group.sessions
    assert manager.publication(0).session_count == 1
    resume.set()
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks)), 2)
    backend.generate.assert_not_awaited()
    assert manager.publication(0).session_count == 0
    assert session not in group.sessions
    assert not shard._lora_live_sequences


async def test_managed_cleanup_failure_keeps_result_and_retries_release():
    shard, group, session, _ir, host, manager = _managed_shard_session()
    await shard._bind_lora_session(session)
    shard._generation_backend = SimpleNamespace(
        release_routing_key=AsyncMock(),
        abort_request=AsyncMock(),
    )
    shard._lora_runtime.release = remote(AsyncMock(side_effect=TimeoutError("release unavailable")))
    await shard._finish_session(session, None)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 2)
    assert session.result_cell.dropped and not group.sessions
    assert shard._lora_pending_releases == {session.lora_key}
    shard._lora_runtime.release = remote(host.release)
    await shard.lora_heartbeat()
    assert not shard._lora_pending_releases and not shard._lora_live_sequences
    assert manager.publication(0).session_count == 0
    assert shard._pending_backend_cleanups == {session.session_id: session}
    shard._schedule_agent_cleanup(session, session.result_cell.payload)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks)), 2)
    assert not shard._pending_backend_cleanups


async def test_managed_release_retries_after_cleanup_cancels_pending_bind():
    shard, _group, session, _ir, _host, manager = _managed_shard_session()
    await shard._bind_lora_session(session)
    session.lora_bind_task = asyncio.create_task(asyncio.Event().wait())
    releasing = asyncio.create_task(shard._release_lora_session(session))
    try:
        await asyncio.sleep(0)
        assert shard._lora_pending_releases == {session.lora_key}
        releasing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await releasing
        assert manager.publication(0).session_count == 1
        assert shard._lora_live_sequences == {session.lora_key.sequence}
        await shard.lora_heartbeat()
        assert not shard._lora_pending_releases and not shard._lora_live_sequences
        assert manager.publication(0).session_count == 0
    finally:
        releasing.cancel()
        session.lora_bind_task.cancel()
        await asyncio.gather(releasing, session.lora_bind_task, return_exceptions=True)


async def test_managed_release_retry_watermark_preserves_unbound_prelaunch_session():
    shard, _group, session, _ir, host, manager = _managed_shard_session()
    # Sequence zero is an older prelaunch Session, not yet bound.
    session.lora_key = SessionKey("s", "boot", 1)
    shard._lora_live_sequences = {0, 1}
    shard._lora_sequence = 2
    await shard._bind_lora_session(session)

    async def lost_release(key):
        await host.release(key)
        raise TimeoutError("lost release reply")

    shard._lora_runtime.release = remote(lost_release)
    assert isinstance(await shard._release_lora_session(session), TimeoutError)
    assert shard._lora_pending_releases == {session.lora_key}
    assert shard._lora_live_sequences == {0, 1}
    shard._lora_runtime.release = remote(host.release)
    await shard.lora_heartbeat()
    assert shard._lora_live_sequences == {0}
    assert await host.bind(SessionKey("s", "boot", 0)) == session.lora_binding
    assert manager.publication(0).session_count == 1


async def test_managed_session_keeps_version_across_abort_resume_and_tool_gap():
    shard, _group, session, ir, _host, manager = _managed_shard_session()
    calls = []

    async def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            new_tokens=[], new_log_probs=[], finish_type="abort", meta_info={"weight_version": "mutable"}, elapsed=0.1
        )

    shard._generation_backend = SimpleNamespace(generate=generate, tokenizer=_FakeTokenizer())
    for iteration in range(2):
        if iteration:
            publish(manager, 1)
            session.queued_irs.clear()
        task = asyncio.create_task(shard._run_ir(session, ir))
        ir.runner_task = task
        await task
    assert len(calls) == 2
    assert calls[0]["lora_path"] == calls[1]["lora_path"] == session.lora_binding.lora_name
    assert calls[0]["engine_url"] == calls[1]["engine_url"]
    assert ir.pending_weight_version_delta == ["0", "0"]
    assert ir.latest_backend_meta["engine_weight_version"] == "mutable"
    assert manager.publication(0).session_count == 1


async def test_managed_generation_transport_error_aborts_and_ends_session():
    from relax.agentic.observability import SessionObservation

    shard, _group, session, ir, _host, manager = _managed_shard_session()
    session.observation = SessionObservation()
    backend = SimpleNamespace(
        generate=AsyncMock(side_effect=httpx.ReadError("accepted then disconnected")),
        abort_request=AsyncMock(),
        release_routing_key=AsyncMock(),
        tokenizer=_FakeTokenizer(),
    )
    shard._generation_backend = backend
    task = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = task
    await asyncio.wait_for(task, 2)
    backend.generate.assert_awaited_once()
    assert isinstance(session.result_cell.payload, RuntimeGroupError)
    assert session.session_id not in shard._session_records
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks)), 2)
    assert manager.publication(0).session_count == 0
    backend.abort_request.assert_awaited_once()
    assert backend.abort_request.call_args.args[0] == backend.generate.call_args.kwargs["request_id"]
    observation = session.observation
    assert not observation.token_count_complete
    (attempt,) = observation.calls[ir.request_id]["attempts"]
    assert attempt["status"] == "failed" and attempt["reason_code"] == "ReadError"
    assert attempt["started_at"] <= attempt["finished_at"]


async def test_managed_abort_failure_keeps_version_until_session_cleanup_retries():
    shard, _group, session, ir, _host, manager = _managed_shard_session()
    backend = SimpleNamespace(
        generate=AsyncMock(side_effect=httpx.ReadError("accepted then disconnected")),
        abort_request=AsyncMock(side_effect=[TimeoutError("abort unavailable"), None]),
        release_routing_key=AsyncMock(return_value=True),
        tokenizer=_FakeTokenizer(),
    )
    shard._generation_backend = backend
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await asyncio.wait_for(runner, 1)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 1)
    assert session.result_cell.terminal
    assert list(shard._pending_backend_cleanups.values()) == [session]
    assert manager.publication(0).session_count == 1
    shard._schedule_agent_cleanup(session, session.result_cell.payload)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks), return_exceptions=True), 1)
    assert backend.abort_request.await_count == 2
    assert manager.publication(0).session_count == 0
    assert not shard._pending_backend_cleanups


async def test_managed_backend_direct_transport_never_resends_and_retains_abort_target(monkeypatch):
    adapter = _backend_adapter()
    requests = []

    async def transport(request):
        requests.append(request)
        raise httpx.ReadError("accepted then disconnected")

    adapter._managed_http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    monkeypatch.setattr(runtime_mod, "post", AsyncMock(side_effect=AssertionError("must not resend")))
    try:
        with pytest.raises(httpx.ReadError):
            await adapter.generate(
                input_ids=[1],
                sampling_params={},
                session_id="s",
                request_id="r",
                lora_path="version",
                engine_url="http://managed",
            )
        assert len(requests) == 1
        assert json.loads(requests[0].content)["lora_path"] == "version"
        assert str(requests[0].url) == "http://managed/generate"
        cleanup = AsyncMock(side_effect=TimeoutError("cleanup unavailable"))
        monkeypatch.setattr(runtime_mod, "post", cleanup)
        with pytest.raises(TimeoutError):
            await adapter.abort_request("r")
        assert cleanup.call_args.args[0] == "http://managed/abort_request"
        assert adapter._requests["r"].targets == {"http://managed"}
    finally:
        await adapter._managed_http.aclose()


async def test_managed_transport_failure_and_concurrent_finish_do_not_wait_on_each_other():
    shard, _group, session, ir, _host, manager = _managed_shard_session()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def abort(_request_id):
        entered.set()
        await resume.wait()

    shard._generation_backend = SimpleNamespace(
        generate=AsyncMock(side_effect=httpx.ReadError("accepted then disconnected")),
        abort_request=abort,
        release_routing_key=AsyncMock(),
        tokenizer=_FakeTokenizer(),
    )
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await entered.wait()
    finishing = asyncio.create_task(shard._finish_session(session, None))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    resume.set()
    await asyncio.wait_for(asyncio.gather(runner, finishing), 2)
    while shard._agent_cleanup_tasks:
        await asyncio.wait_for(asyncio.gather(*tuple(shard._agent_cleanup_tasks)), 2)
    assert manager.publication(0).session_count == 0


async def test_managed_shard_shutdown_is_idempotent_after_host_exits():
    shard, _group, session, _ir, _host, manager = _managed_shard_session()
    shard._permit_cleanup_tasks = set()
    shard._generation_backend = SimpleNamespace(
        abort_request=AsyncMock(),
        release_routing_key=AsyncMock(),
        shutdown=AsyncMock(),
    )
    await shard._bind_lora_session(session)
    await shard.shutdown()
    assert manager.publication(0).session_count == 0
    assert shard._lora_runtime is None
    await shard.shutdown()
    shard._generation_backend.shutdown.assert_awaited_once()


async def test_managed_prepare_gate_does_not_bind_and_failed_fleet_injection_closes_all_shards():
    shard, _group, session, ir, _host, manager = _managed_shard_session()
    shard._train_generation_open = False
    shard._generation_backend = SimpleNamespace(generate=AsyncMock())
    runner = asyncio.create_task(shard._run_ir(session, ir))
    ir.runner_task = runner
    await runner
    assert session.lora_bind_task is None
    assert manager.publication(0).session_count == 0
    handles = [SimpleNamespace(set_lora_runtime=remote(AsyncMock()), shutdown=remote(AsyncMock())) for _ in range(2)]
    handles[1].set_lora_runtime.remote.side_effect = RuntimeError("failed injection")
    bindings = [SimpleNamespace(actor_name=f"shard-{i}", handle=handle) for i, handle in enumerate(handles)]
    domain = RuntimeDomain(
        Namespace(use_opd=False, agent_env=[], train_backend="megatron"), "train", bindings, concurrency=1
    )
    with pytest.raises(RuntimeError, match="failed to configure"):
        await domain.bind_lora_runtime(object())
    for handle in handles:
        handle.shutdown.remote.assert_awaited_once()


async def test_pause_abort_propagates_ordinary_error_after_finalization() -> None:
    shard, _group, session, ir = _router_recovery_shard()
    runner_done = asyncio.Event()

    async def abort_request(_request_id: str, *, retain_request: bool) -> None:
        assert retain_request
        session.phase = service_mod.SessionPhase.FINALIZING
        runner_done.set()
        raise RuntimeError("abort failed")

    shard._generation_backend = SimpleNamespace(abort_request=AsyncMock(side_effect=abort_request))
    ir.backend_started = True
    ir.runner_task = asyncio.create_task(runner_done.wait())

    with pytest.raises(RuntimeError, match="abort failed"):
        await shard._interrupt_running_requests()


@pytest.mark.asyncio
async def test_routing_replay_preserves_routes_across_partial_attempts():
    import base64

    shard, _group, session, ir = _router_recovery_shard()
    shard.args.use_rollout_routing_replay = True
    shard.args.hybrid = False
    shard.args.num_layers, shard.args.moe_router_topk = 2, 2
    ir.history_train_token_prefix = [1, 2, 3]
    ir.pending_token_delta = []
    first = np.full((4, 2, 2), 10, dtype=np.int32)
    second = np.full((6, 2, 2), 99, dtype=np.int32)
    second[4:] = 20
    stale_prefill = np.full((2, 2, 2), 77, dtype=np.int32)
    for tokens, routes in (([], stale_prefill), ([4, 5], first), ([6, 7], second)):
        shard._apply_generate_result(
            ir,
            BackendGenerateResult(
                new_tokens=tokens,
                new_log_probs=[-0.1] * len(tokens),
                finish_type="abort",
                meta_info={"routed_experts": base64.b64encode(routes.tobytes()).decode()},
                elapsed=0.1,
            ),
            session=session,
        )
    np.testing.assert_array_equal(ir.pending_routed_experts[:4], first)
    np.testing.assert_array_equal(ir.pending_routed_experts[4:], second[4:])
    shard._apply_generate_result(
        ir, BackendGenerateResult(new_tokens=[], new_log_probs=[], finish_type="abort", meta_info={}, elapsed=0.1)
    )
    assert len(ir.pending_routed_experts) == 6
    with pytest.raises(ValueError, match="omitted routed experts"):
        shard._apply_generate_result(
            ir,
            BackendGenerateResult(new_tokens=[6], new_log_probs=[-0.1], finish_type="stop", meta_info={}, elapsed=0.1),
        )


@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 1), pytest.param(0, 0, id="drop-before-transfer")])
async def test_agentic_reference_r3_resumes_and_transfers_original_routes(monkeypatch, cp_size, cp_rank):
    from megatron.core import mpu

    from relax.agentic.pipeline import TrainingFieldArtifact
    from relax.agentic.pipeline import transfer as transfer_mod
    from relax.distributed.replay_manager.backend.megatron import consumer_batch_layout
    from relax.distributed.replay_manager.backend.sglang import _wire_ref
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.consumer import ConsumerLayerReader, ConsumerTensorCache
    from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
    from relax.distributed.replay_manager.ref_data import REFERENCE_FIELD, moe_route_spans
    from relax.distributed.replay_manager.storage import TQReplayStorage
    from relax.utils import utils
    from tests.cpu.distributed.replay_manager.test_reference import MemoryBody

    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=8, publication_bytes=4096)
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    manager = ReplayManager(config=config, store_factory=lambda: store)
    for module in (service_mod.replay_manager, utils):
        monkeypatch.setattr(module, "replay_data_manager", manager)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: cp_rank)

    shard, group, session, ir = _router_recovery_shard()
    shard.args.use_rollout_routing_replay = True
    shard.args.num_layers, shard.args.moe_router_topk = 2, 2
    ir.history_train_token_prefix = ir.history_rollout_token_prefix = [1, 2, 3]
    ir.pending_token_delta = []
    forest, root = _forest_with_initial_obs(
        session_id=session.session_id,
        messages=[{"role": "user", "content": "prompt"}],
        train_token_delta=[1, 2, 3],
        rollout_token_delta=[1, 2, 3],
        index=1,
    )

    def publish(tokens, value, codec):
        rows = np.full((len(tokens) - 1, 2, 2), value, dtype=np.int32)
        publication = store.begin_publication(kind="moe", layers=2, topk=2, codec=codec)
        publication.append(len(rows), lambda layer: rows[:, layer].copy())
        return publication.finish(tokens)

    async def put(*, data, partition_id, **kwargs):
        assert partition_id == "train_8"
        assert "rollout_routed_experts" not in data.keys()
        decoded = manager.receive(REFERENCE_FIELD, data[REFERENCE_FIELD].unbind(), device="cpu")
        manager.region(partition_id).validate({REFERENCE_FIELD: decoded})
        spans = moe_route_spans(decoded[0]["moe"])
        assert [(s.ref, s.start, s.stop) for s in spans] == [(first, 0, 4), (second, 4, 6)]
        layout = consumer_batch_layout(
            Namespace(qkv_format="thd", allgather_cp=False, data_pad_size_multiplier=1),
            [first, second],
            [7],
            sequence_parallel=False,
            sample_spans=[spans],
        )
        with manager.region(partition_id).reader([first, second]) as reader:
            layer = ConsumerLayerReader(
                reader, layout, layer=1, kind="moe", device="cpu", num_experts=64, cache=ConsumerTensorCache(0)
            )
            try:
                values = [[10, 10]] * (4 if cp_size == 1 else 2) + [[20, 20]] * 2
                np.testing.assert_array_equal(layer.read().numpy()[: len(values)], values)
            finally:
                layer.release()

    try:
        first = publish([1, 2, 3, 4, 5], 10, "int32")
        second = publish([5, 6, 7], 20, "uint8")
        for result in (
            BackendGenerateResult([4, 5], [-0.1, -0.1], "abort", {"routed_experts": _wire_ref(first.to_dict())}, 0.1),
            BackendGenerateResult([], [], "abort", {}, 0.1),
            BackendGenerateResult([6, 7], [-0.1, -0.1], "stop", {"routed_experts": _wire_ref(second.to_dict())}, 0.1),
        ):
            shard._apply_generate_result(ir, result, session=session)
        response = forest.append_resp(
            parent_state_hash=root.state_hash,
            rollout_id=0,
            abort_count=1,
            messages_delta=[{"role": "assistant", "content": "response"}],
            token_delta=ir.pending_token_delta,
            logprob_delta=ir.pending_logprob_delta,
            rollout_routed_experts=ir.pending_routed_experts,
        )
        sample = forest.build_sample(leaf_state_hash=response.state_hash, tokenizer=_FakeTokenizer())
        sample.reward = 1.0
        transport = service_mod.SessionExportTransport(exports=({"sample_payload": sample.to_dict()},))
        shard._schedule_agent_cleanup = lambda *_: None
        await shard._finish_session_once(session, transport)
        assert not session.replay.refs and set(group.replay.refs.values()) == {first, second}
        if cp_size == 0:
            shard._trajectory_recorder = SimpleNamespace(record_export_failure=MagicMock())
            discard_started = asyncio.Event()
            fail_discard = asyncio.Event()

            async def discard(_refs, *, media):
                discard_started.set()
                await fail_discard.wait()
                raise TimeoutError("discard acknowledgement lost")

            with monkeypatch.context() as failure:
                failure.setattr(store, "discard_async", discard)
                dropping = asyncio.create_task(shard.drop_group(group.group_id))
                try:
                    await asyncio.wait_for(discard_started.wait(), 2)
                    with pytest.raises(RuntimeGroupError, match="group being discarded"):
                        await shard.take_session_results(group.group_id, (session.session_id,))
                    with pytest.raises(RuntimeGroupError, match="group being discarded"):
                        await shard.release_group(group.group_id)
                finally:
                    fail_discard.set()
                    with pytest.raises(TimeoutError, match="discard acknowledgement lost"):
                        await dropping
            assert set(group.replay.refs.values()) == {first, second} and body.blocks
            await shard.drop_group(group.group_id)
            assert not body.blocks and not inventory.state["objects"]
            return
        await shard.release_group(group.group_id)
        sample = TrainingFieldArtifact.from_sample(sample).to_sample()

        await transfer_mod._transfer_batch_to_data_system(
            args=Namespace(
                opd_teacher_delta_dir=None,
                opd_teacher_eos_token_id=None,
                opd_teacher_response_prefix_token_ids=None,
                opd_student_eos_token_id=None,
                opd_teacher_prompt_key=None,
                opd_teacher_image_key=None,
                train_backend="megatron",
                advantage_estimator="grpo",
                use_rollout_routing_replay=True,
                use_rollout_indexer_replay=False,
                custom_convert_samples_to_train_data_path=None,
                custom_reward_post_process_path=None,
                agentic_custom_advantage_path=None,
                reward_key=None,
                rewards_normalization=False,
                multimodal_keys=None,
                use_opd=False,
                debug_train_only=False,
                save_debug_rollout_data=None,
            ),
            batch_samples=[[sample]],
            partition_id=8,
            data_system_client=SimpleNamespace(async_put=put),
        )
        store.retire_partition("train_8")
        assert not body.blocks and not inventory.state["objects"]
    finally:
        store._writer.close()


def test_routing_replay_preserves_selected_session_branch():
    forest, root = _forest_with_initial_obs(
        session_id="routes",
        messages=[{"role": "user", "content": "prompt"}],
        train_token_delta=[1, 2, 3],
        rollout_token_delta=[1, 2, 3],
    )
    first_routes = np.full((4, 2, 2), 10, dtype=np.int32)
    first = forest.append_resp(
        parent_state_hash=root.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "first"}],
        token_delta=[4, 5],
        logprob_delta=[-0.1, -0.2],
        rollout_routed_experts=first_routes,
    )
    observation = forest.append_obs(
        parent_state_hash=first.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "user", "content": "next"}],
        train_token_delta=[6, 7],
        rollout_token_delta=[6, 7],
        multimodal_train_inputs_delta=None,
        backend_image_data_delta=[],
        backend_audio_data_delta=[],
        backend_video_data_delta=[],
        tools=None,
        chat_template_kwargs=None,
    )
    next_routes = np.full((7, 2, 2), 20, dtype=np.int32)
    next_resp = forest.append_resp(
        parent_state_hash=observation.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "second"}],
        token_delta=[8],
        logprob_delta=[-0.3],
        rollout_routed_experts=next_routes,
    )
    np.testing.assert_array_equal(next_resp.rollout_routed_experts[:4], first_routes)
    np.testing.assert_array_equal(next_resp.rollout_routed_experts[4:], next_routes[4:])
    sibling_routes = np.full((3, 2, 2), 30, dtype=np.int32)
    sibling = forest.append_resp(
        parent_state_hash=root.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[{"role": "assistant", "content": "fork"}],
        token_delta=[9],
        logprob_delta=[-0.4],
        rollout_routed_experts=sibling_routes,
    )
    np.testing.assert_array_equal(sibling.rollout_routed_experts, sibling_routes)
    np.testing.assert_array_equal(first.rollout_routed_experts, first_routes)
    np.testing.assert_array_equal(next_routes, np.full((7, 2, 2), 20, dtype=np.int32))


@pytest.mark.parametrize("retired", [False, True])
async def test_agentic_media_holds_follow_selected_lineage_and_retired_responses(monkeypatch, retired):
    import torch

    from relax.distributed.replay_manager.backend.mm_sglang import META_FIELD
    from relax.distributed.replay_manager.config import ReplayConfig
    from relax.distributed.replay_manager.core import ReplayInventory, ReplayManager
    from relax.distributed.replay_manager.mm_embedding import MMPublisher, read_mm_embedding, release_media_entries
    from relax.distributed.replay_manager.ref_data import ReplayRef
    from relax.distributed.replay_manager.storage import TQReplayStorage
    from tests.cpu.distributed.replay_manager.test_reference import MemoryBody

    config = ReplayConfig(delivery="reference", run_id="a", chunk_rows=2)
    body = MemoryBody()
    inventory = ReplayInventory(config, body.delete)
    store = TQReplayStorage(config, inventory=inventory)
    store._backend = body
    manager = ReplayManager(config=config, store_factory=lambda: store)
    monkeypatch.setattr(service_mod.replay_manager, "replay_data_manager", manager)
    shard, group, session, ir = _router_recovery_shard()
    shard.args.use_rollout_mm_embedding_replay = True
    publisher = MMPublisher(store, hidden_size=2048)
    values = np.arange(4 * 2048, dtype=np.uint16).reshape(4, 2048).view(np.uint8)
    caches = [publisher.publish(digest * 64, values, [1, 4, 4]) for digest in ("a", "b")]
    first = publisher.lookup("a" * 64, [1, 4, 4])
    second = [publisher.lookup(digest * 64, [1, 4, 4]) for digest in ("a", "b")]
    try:
        assert await session.replay.adopt_response(
            shard.args, session.session_id, {META_FIELD: [first]}, lambda: True, cleanup_timeout=2
        )
        forest, root = _forest_with_initial_obs(
            session_id=session.session_id,
            messages=[{"role": "user", "content": "image"}],
            train_token_delta=[1, 2, 3],
            rollout_token_delta=[1, 2, 3],
        )
        response = forest.append_resp(
            parent_state_hash=root.state_hash,
            rollout_id=0,
            abort_count=0,
            messages_delta=[{"role": "assistant", "content": "crop"}],
            token_delta=[4],
            logprob_delta=[-0.1],
            rollout_mm_embedding_refs={"version": 1, "media": [first]},
        )
        current = iter((True, not retired))
        accepted = await session.replay.adopt_response(
            shard.args, session.session_id, {META_FIELD: second}, lambda: next(current), cleanup_timeout=2
        )
        assert accepted is not retired
        if retired:
            assert set(session.replay.media) == {first["lease"]}
            assert all(
                entry["lease"] not in inventory.state["objects"][entry["ref"]["record"]]["readers"] for entry in second
            )
            return
        observation = forest.append_obs(
            parent_state_hash=response.state_hash,
            rollout_id=0,
            abort_count=0,
            messages_delta=[{"role": "user", "content": "new crop"}],
            train_token_delta=[5, 6],
            rollout_token_delta=[5, 6],
        )
        final = forest.append_resp(
            parent_state_hash=observation.state_hash,
            rollout_id=0,
            abort_count=0,
            messages_delta=[{"role": "assistant", "content": "answer"}],
            token_delta=[7],
            logprob_delta=[-0.2],
            rollout_mm_embedding_refs={"version": 1, "media": second},
        )
        sample = forest.build_sample(leaf_state_hash=final.state_hash, tokenizer=_FakeTokenizer())
        prior = forest.build_sample(leaf_state_hash=response.state_hash, tokenizer=_FakeTokenizer())
        assert prior.rollout_replay_refs["mm_embedding"]["media"] == [first]
        assert sample.rollout_replay_refs["mm_embedding"]["media"] == second
        shard._schedule_agent_cleanup = lambda *_: None
        await shard._finish_session_once(
            session, service_mod.SessionExportTransport(exports=({"sample_payload": sample.to_dict()},))
        )
        assert set(group.replay.media) == {entry["lease"] for entry in second}
        assert set(session.replay.media) == {first["lease"]}
        await session.replay.discard()
        await manager.region("train_0").put([sample], AsyncMock())
        refs = [ReplayRef.from_dict(entry["ref"]) for entry in second]
        leases = store.acquire_many(refs, partition="train_0")
        for entry, lease in zip(second, leases, strict=True):
            actual = read_mm_embedding(store, entry, lease=lease)
            np.testing.assert_array_equal(actual.view(torch.uint8).numpy(), values)
        manager.region("train_0").retire()
        store.release_many(refs, leases)
    finally:
        await session.replay.discard()
        release_media_entries(store, [*caches, first, *second])
        assert not body.blocks and not inventory.state["objects"]
        store._writer.close()


@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.parametrize("cancel_first", [False, True])
async def test_agentic_combined_media_routing_capture_keeps_eval_and_abort_ids(
    monkeypatch, agentic_replay_store, evaluation, cancel_first
):
    from relax.distributed.replay_manager.backend.mm_sglang import captures_request

    adapter = _backend_adapter()
    adapter._args.use_rollout_routing_replay = True
    adapter._args.use_rollout_mm_embedding_replay = True
    adapter._worker_urls = AsyncMock(return_value=["http://worker"])
    started, finish = asyncio.Event(), asyncio.Event()
    calls = []

    async def post(url, payload, **_kwargs):
        calls.append((url, payload))
        if url.endswith("/generate"):
            started.set()
            await finish.wait()
            return {"output_ids": [4], "meta_info": {"finish_reason": {"type": "stop"}}}
        finish.set()
        return {}

    monkeypatch.setattr(runtime_mod, "post", post)
    task = asyncio.create_task(
        adapter.generate(
            input_ids=[1, 2, 3], sampling_params={}, session_id="s", request_id="r", evaluation=evaluation
        )
    )
    await started.wait()
    try:
        if cancel_first:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await adapter.abort_request("r")
        request, aborted = calls
        assert aborted[1]["rid"] == request[1]["rid"]
        assert captures_request(request[1]["rid"]) is not evaluation
        assert ("cache_salt" in request[1]) is not evaluation
        assert ("return_routed_experts" in request[1]) is not evaluation
    finally:
        finish.set()
        if not task.cancelled():
            await task
    assert not adapter._requests


def _output_ids_contract_response(raw_ids, sampled_ids, encoding, *, finish_type="stop"):
    import base64

    meta = {
        "finish_reason": {"type": finish_type},
        "output_top_logprobs": [[[-1.0, token, None], [-2.0, 101, None]] for token in sampled_ids],
        "output_token_sampling_mask": [[token, 101] for token in sampled_ids],
        "output_token_sampling_logprobs": [[float(np.log(0.75)), float(np.log(0.25))] for _ in sampled_ids],
    }
    if encoding == "json":
        meta["output_token_logprobs"] = [[-1.0, token, None] for token in sampled_ids]
    else:
        meta["output_token_logprobs_val_b64"] = base64.b64encode(
            np.full(len(sampled_ids), -1.0, dtype=np.float32).tobytes()
        ).decode("ascii")
        meta["output_token_logprobs_idx_b64"] = base64.b64encode(
            np.asarray(sampled_ids, dtype=np.int32).tobytes()
        ).decode("ascii")
    return {"output_ids": list(raw_ids), "meta_info": meta}


async def _generate_output_ids_contract(monkeypatch, response, mode):
    async def fake_post(_url, _payload, **_kwargs):
        return response

    monkeypatch.setattr(runtime_mod, "post", fake_post)
    adapter = _backend_adapter()
    adapter._args.advantage_estimator = "score_centering" if mode != "none" else "grpo"
    adapter._args.rollout_top_logprobs_num = 2
    adapter._args.rollout_temperature = 1.0
    adapter._args.score_centering_vocab_size = 256
    adapter._args.sglang_sampling_backend = "pytorch"
    return await adapter.generate(
        input_ids=[10, 11],
        sampling_params={"top_k": 2 if mode == "support" else -1},
        session_id="output-ids-contract",
        request_id="output-ids-contract:0",
    )


@pytest.mark.parametrize("mode", ["none", "selected", "support"])
@pytest.mark.parametrize("encoding", ["json", "b64"])
@pytest.mark.parametrize(
    "sampled_ids", [[97, 99], [97], [], [97, 98, 99]], ids=["same_length", "short", "empty", "long"]
)
async def test_output_ids_contract_rejects_misaligned_tokens(monkeypatch, mode, encoding, sampled_ids):
    response = _output_ids_contract_response([97, 98], sampled_ids, encoding)
    with pytest.raises(ValueError, match="token IDs do not match generated output IDs"):
        await _generate_output_ids_contract(monkeypatch, response, mode)
    assert response["output_ids"] == [97, 98]


@pytest.mark.parametrize("mode", ["none", "selected", "support"])
@pytest.mark.parametrize("encoding", ["json", "b64"])
@pytest.mark.parametrize("raw_ids,finish_type", [([97, 98], "stop"), ([], "abort"), ([97], "abort")])
async def test_output_ids_contract_accepts_normal_zero_partial_abort(
    monkeypatch, mode, encoding, raw_ids, finish_type
):
    response = _output_ids_contract_response(raw_ids, raw_ids, encoding, finish_type=finish_type)
    result = await _generate_output_ids_contract(monkeypatch, response, mode)
    assert result.finish_type == finish_type
    assert result.new_tokens == result.raw_output_ids == raw_ids
    expected_logprob = float(np.log(0.75)) if mode == "support" else -1.0
    assert result.new_log_probs == pytest.approx([expected_logprob] * len(raw_ids))
    if mode == "support":
        np.testing.assert_array_equal(result.new_topk_support_complete, [True] * len(raw_ids))
    assert result.raw_output_ids is not result.new_tokens
    assert result.raw_output_ids is not response["output_ids"]
    result.new_tokens.append(104)
    assert result.raw_output_ids == response["output_ids"] == raw_ids


@pytest.mark.parametrize("mode", ["none", "selected", "support"])
@pytest.mark.parametrize("missing", [True, False], ids=["missing", "null"])
async def test_output_ids_contract_requires_independent_ids(monkeypatch, mode, missing):
    response = _output_ids_contract_response([97], [97], "json")
    if missing:
        response.pop("output_ids")
    else:
        response["output_ids"] = None
    with pytest.raises(ValueError, match="requires independent output_ids"):
        await _generate_output_ids_contract(monkeypatch, response, mode)


@pytest.mark.parametrize("raw_ids", [[], [97]])
@pytest.mark.parametrize("field_state", ["absent", "null"])
async def test_output_ids_contract_preserves_optional_absent_logprobs(monkeypatch, raw_ids, field_state):
    response = {"output_ids": raw_ids.copy(), "meta_info": {"finish_reason": {"type": "stop"}}}
    if field_state == "null":
        response["meta_info"]["output_token_logprobs"] = None
    result = await _generate_output_ids_contract(monkeypatch, response, "none")
    assert result.new_tokens == result.raw_output_ids == raw_ids
    assert result.new_log_probs == []
    assert result.new_tokens is not result.raw_output_ids


@pytest.mark.parametrize("sampled_id", [97.5, "97"])
async def test_output_ids_contract_does_not_coerce_json_ids(monkeypatch, sampled_id):
    response = _output_ids_contract_response([97], [sampled_id], "json")
    with pytest.raises(ValueError, match="malformed token row"):
        await _generate_output_ids_contract(monkeypatch, response, "none")


@pytest.mark.parametrize("malformed", ["missing_ids", "unequal_arrays", "idx_only"])
async def test_output_ids_contract_rejects_incomplete_probabilities(monkeypatch, malformed):
    response = _output_ids_contract_response([97], [97], "b64")
    meta = response["meta_info"]
    if malformed == "missing_ids":
        meta.pop("output_token_logprobs_idx_b64")
    elif malformed == "unequal_arrays":
        meta["output_token_logprobs_idx_b64"] = ""
    else:
        meta.pop("output_token_logprobs_val_b64")
    with pytest.raises(ValueError):
        await _generate_output_ids_contract(monkeypatch, response, "none")


def _center_batch_rewards(_args, samples):
    rewards = [sample.reward for sample in samples]
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]


def test_streaming_transfer_preserves_batch_wide_custom_reward_processing():
    from relax.utils.utils import post_process_rewards

    args = _transfer_args(
        fully_async=True,
        use_dynamic_batch_size=True,
        global_batch_size=4,
        n_samples_per_prompt=2,
        num_iters_per_train_update=1,
        custom_reward_post_process_path="tests.cpu.test_agentic_rollout._center_batch_rewards",
    )
    transfer = TransferDomain(args=args)
    transfer.open_partition(0, target_groups=2)
    groups = tuple(
        GroupExport(str(index), (SessionExport(tuple(SampleExport(None, Sample(reward=reward)) for _ in range(2))),))
        for index, reward in enumerate((0.0, 1.0))
    )
    transfer.accept(groups[0])
    assert transfer.detach_ready_batches() == ()
    transfer.accept(groups[1])
    ((partition, batch, is_last),) = transfer.detach_ready_batches()
    assert partition == 0 and batch == groups and is_last
    samples = [sample for group in batch for sample in group.samples]
    assert post_process_rewards(args, samples) == [-0.5, -0.5, 0.5, 0.5]


@pytest.mark.asyncio
async def test_concurrent_agentic_backend_requests_use_their_chat_headers(monkeypatch, tmp_path):
    from rl_lens import Stage
    from rl_lens import tracing as sdk_tracing

    from relax.agentic.observability import SessionObservation, ShardTrajectoryRecorder
    from relax.utils import tracing as tracing

    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.setenv("RL_LENS_RUN_ID", "agent-parent-test")
    monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", str(tmp_path))
    monkeypatch.setattr(sdk_tracing, "_TRACER_PID", None)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    parents = [Stage("relax.agentic_chatapi") for _ in range(2)]
    ready = asyncio.Event()
    entered = 0
    headers_by_prompt_token = {}
    recorders = []

    async def post(url, payload, headers=None, **kwargs):
        nonlocal entered
        entered += 1
        if entered == 2:
            ready.set()
        await ready.wait()
        headers_by_prompt_token[payload["input_ids"][0]] = dict(headers)
        return {
            "output_ids": [7],
            "meta_info": {"id": payload["rid"], "weight_version": "7", "finish_reason": {"type": "stop"}},
        }

    monkeypatch.setattr(runtime_mod, "post", post)
    tasks = []
    try:
        for index, parent in enumerate(parents):
            shard, group, session, ir = _router_recovery_shard()
            session.session_id = f"session-{index}"
            ir.request_id = f"request-{index}"
            ir.history_rollout_token_prefix = [index]
            session.observation = SessionObservation()
            ir.trace_headers = parent.headers()
            shard._trajectory_recorder = ShardTrajectoryRecorder(
                Namespace(
                    dump_agentic_obs=str(tmp_path / str(index)),
                    agentic_obs_run_id="retry",
                    dump_agentic_obs_media=False,
                ),
                shard_ordinal=index,
            )
            recorders.append(shard._trajectory_recorder)
            adapter = _backend_adapter()
            adapter._args.sglang_router_policy = "consistent_hashing"
            shard._generation_backend = adapter
            shard._terminal_response_locked = lambda **kwargs: {"ok": True}
            task = asyncio.create_task(shard._run_ir(session, ir))
            ir.runner_task = task
            tasks.extend((task, ir.waiter))
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
        headers = {}
        tracing.inject_context(headers)
        assert headers == {}
        assert entered == len(parents)
        for index, parent in enumerate(parents):
            headers = headers_by_prompt_token[index]
            context = parent.context()
            assert (
                headers["traceparent"] == f"00-{context['trace_id']}-{context['span_id']}-{context['trace_flags']:02x}"
            )
            assert headers["X-SMG-Routing-Key"] == f"session-{index}"
    finally:
        for parent in parents:
            parent.end()
        for recorder in recorders:
            await recorder.aclose()


async def test_chat_api_without_tracing_sends_no_trace_headers(monkeypatch) -> None:
    from ray import serve

    monkeypatch.setenv("RL_LENS_ENABLED", "false")
    service_cls = service_mod.AgenticChatAPIService.func_or_class
    shard = MagicMock()
    shard.chat.remote = AsyncMock(
        return_value={
            "request_id": "r1",
            "message": {"role": "assistant", "content": "4"},
            "finish_reason": "stop",
            "logprobs": None,
            "usage": {},
        }
    )
    shard.mark_chat_service_response_ready.remote = AsyncMock()
    service = SimpleNamespace(_session_shards={"s": shard})
    for name in ("_handle_generation_request", "_shard_handle", "_complete_generation"):
        setattr(service, name, getattr(service_cls, name).__get__(service))
    monkeypatch.setattr(serve, "get_replica_context", lambda: SimpleNamespace(servable_object=service))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=service_mod.app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "2+2?"}]},
            headers={"authorization": "Bearer s.session-A", "traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"},
        )
    assert response.status_code == 200
    kwargs = shard.chat.remote.await_args.kwargs
    assert kwargs["session_id"] == "s.session-A"
    assert "trace_headers" not in kwargs
