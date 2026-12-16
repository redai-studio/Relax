# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import importlib
import json
import os
import random
import re
import subprocess
import sys
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest
from rl_lens import RLTracer, current_stage, iteration_context
from rl_lens import tracing as sdk_tracing

from relax.agentic.observability import SessionObservation
from relax.utils.tracing import _advantage as advantage_trace
from relax.utils.tracing import _decorators as decorators
from relax.utils.tracing import _runtime as tracing
from relax.utils.tracing import _sample_data
from relax.utils.tracing import _train as train_trace
from relax.utils.tracing import rollout as hooks
from relax.utils.types import Sample
from tests.cpu.utils.tracing._otlp import attributes


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.delenv("RUN_NAME", raising=False)
    for name in list(os.environ):
        if name.startswith(("RL_LENS_", "OTEL_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("OTEL_EXPORTER_FILE_DIR", str(tmp_path))
    monkeypatch.setenv("RL_LENS_ENABLED", "true")
    monkeypatch.setenv("RL_LENS_EXPORTER", "file")
    monkeypatch.setattr(sdk_tracing, "_TRACER_PID", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER", None)
    monkeypatch.setattr(sdk_tracing, "_TRACER_INITIALIZATION_FAILED", False)
    monkeypatch.setattr(sdk_tracing, "_PROCESS_ATTRIBUTES", None)
    args = Namespace(
        hf_checkpoint="models/policy",
        rm_type="math",
        custom_rm_path=None,
        reward_key=None,
        dynamic_sampling_filter_path="custom.filter",
    )
    tracing.initialize_run(args)
    yield args, tmp_path / tracing.run_id()
    if sdk_tracing._TRACER_PROVIDER is not None:
        sdk_tracing._TRACER_PROVIDER.shutdown()


@pytest.fixture
def run_train():
    """Call the real decorator through model.train's six-argument interface."""

    def invoke(args, rollout_id, body, *, role="actor"):
        @train_trace.trace_model_train(step_arg="rollout_id", model_arg="model", get_args=lambda: args)
        def entry(rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches):
            return body()

        return entry(rollout_id, [SimpleNamespace(role=role)], None, None, [], [])

    return invoke


def spans(root, name=None):
    tracing.flush()
    result = []
    for path in root.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            for resource in json.loads(line)["resourceSpans"]:
                for scope in resource["scopeSpans"]:
                    assert scope["scope"] == {"name": "rl_lens", "version": "0.21.0"}
                    result.extend(scope["spans"])
    return [span for span in result if name is None or span["name"] == name]


@contextmanager
def rollout_scope(args, rollout_id):
    with (
        tracing.stages.rollout_generate(step=rollout_id, purpose="training", execution_side="rollout") as observation,
    ):
        yield observation


def attrs(span):
    return attributes(span.get("attributes", []))


def artifact(span, key):
    assert key + "_ref" not in attrs(span)
    return json.loads(attrs(span)[key])


def sample() -> Sample:
    return Sample()


def test_otlp_roots_links_resources_and_full_inline_data(run, monkeypatch):
    args, root = run
    monkeypatch.setenv("OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT", "32")
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT", "32")
    with tracing.stage("rl.rollout.generate", step=0) as generation:
        with tracing.stage(
            "rl.reward.score", step=0, parent=None, links=[generation.context(), generation.context()]
        ) as reward:
            reward.data("rl.reward.results", {"content": "全量" * 100000})
    records = spans(root)
    assert len(records) == 2
    assert len({s["traceId"] for s in records}) == 2
    for record in records:
        assert re.fullmatch("[0-9a-f]{32}", record["traceId"])
        assert re.fullmatch("[0-9a-f]{16}", record["spanId"])
        assert not record.get("parentSpanId")
        assert record["kind"] == 1
        assert attrs(record)["rl.level"] == "2"
        assert record.get("status", {}).get("code", 0) == 0
        assert attrs(record)["rl.run.id"] == tracing.run_id()
        assert attrs(record)["rl.step.id"] == "0"
    reward = next(s for s in records if s["name"] == "rl.reward.score")
    assert len(reward["links"]) == 1
    assert artifact(reward, "rl.reward.results") == {"content": "全量" * 100000}
    assert not (root / "artifacts").exists()


def test_stage_scope_starts_on_entry_and_supports_reusable_decorators(run):
    args, root = run
    scope = tracing.stage("rl.actor.train")
    assert not spans(root)
    with tracing.iteration_context(4), scope:
        assert tracing.current_stage().span.attributes["rl.step.id"] == 4

    @tracing.stage("rl.critic.train")
    def train(value):
        return value

    assert train(1) == 1
    assert train(2) == 2
    assert len(spans(root, "rl.critic.train")) == 2


@pytest.mark.parametrize("value", ["0", "false", "off", "no"])
def test_disabled_is_transparent(run, monkeypatch, value):
    _, root = run
    monkeypatch.setenv("RL_LENS_ENABLED", value)
    value_returned = object()
    calls = []

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def reward(args, value):
        calls.append(value)
        return value_returned

    assert asyncio.run(reward(Namespace(), object())) is value_returned
    assert len(calls) == 1
    assert not spans(root)


def test_trace_ids_are_independent_of_the_training_random_seed(run):
    args, _ = run
    previous = random.getstate()
    roots, children = [], []
    try:
        with tracing.stage("rl.actor.train_step") as dispatch:
            for _ in range(2):
                random.seed(42)
                initial = random.getstate()
                with tracing.stage("rl.rollout.generate", parent=None) as root:
                    roots.append(root.span.get_span_context().trace_id)
                with tracing.stage("rl.actor.train_rank", parent=dispatch) as child:
                    children.append(child.span.get_span_context().span_id)
                assert random.getstate() == initial
    finally:
        random.setstate(previous)
    assert len(set(roots)) == len(set(children)) == 2


def test_concurrent_reward_iteration_contexts(run):
    args, root = run

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def reward(args, value):
        await asyncio.sleep(0)
        return 0.0

    @tracing.trace_iteration
    async def eval_rollout(args, rollout_id):
        return await reward(args, sample())

    @tracing.trace_iteration
    async def generate_rollout_async(args, rollout_id):
        return await reward(args, sample())

    async def both():
        return await asyncio.gather(eval_rollout(args, 3), generate_rollout_async(args, 4))

    assert asyncio.run(both()) == [0.0, 0.0]
    assert {attrs(s)["rl.step.id"] for s in spans(root)} == {"3", "4"}
    assert all("rl.purpose" not in attrs(s) for s in spans(root))
    assert tracing.iteration_attributes() == {}


def test_generation_finishes_before_reward(run):
    args, root = run

    @hooks.trace_rollout_sample(args_arg="args", sample_arg="value")
    async def generate(state, args, value):
        return value

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def reward(args, value):
        return 0.0

    async def execute():
        value = await generate(None, args, sample())
        return await reward(args, value)

    asyncio.run(execute())
    (generation,) = spans(root, "rl.rollout.sample")
    (reward_span,) = spans(root, "rl.reward.score")
    assert int(generation["endTimeUnixNano"]) <= int(reward_span["startTimeUnixNano"])
    assert "reward" not in artifact(generation, "rl.sample.response")[0]
    assert not reward_span.get("links")


@pytest.mark.parametrize(
    "evaluation,reward_key,eval_reward_key,expected_key",
    [
        (False, None, None, None),
        (False, "score", "eval_score", "score"),
        (True, "score", "eval_score", "eval_score"),
        (True, "score", None, "score"),
    ],
)
def test_sample_records_known_rewards_for_each_export(run, evaluation, reward_key, eval_reward_key, expected_key):
    args, root = run
    args.reward_key = reward_key
    args.eval_reward_key = eval_reward_key
    values = [sample(), sample(), sample()]
    for export_id, value in enumerate(values):
        value.sample_export_id = export_id

    @hooks.trace_rollout_sample(args_arg="args", sample_arg="value")
    async def generate(args, value, evaluation=False):
        values[0].reward = 0.0
        values[1].reward = {"score": 0.5, "eval_score": 0.2, "format": 1.0}
        values[2].reward = None
        return values

    assert asyncio.run(generate(args, values[0], evaluation=evaluation)) is values
    (record,) = spans(root, "rl.rollout.sample")
    responses = artifact(record, "rl.sample.response")
    assert responses[0]["export_id"] == "0" and responses[0]["reward"] == 0.0
    assert responses[1]["export_id"] == "1" and responses[1]["reward"] == {
        "score": 0.5,
        "eval_score": 0.2,
        "format": 1.0,
    }
    assert responses[2]["export_id"] == "2" and "reward" not in responses[2]
    assert responses[0]["reward_key"] == responses[1]["reward_key"] == expected_key
    assert "reward_key" not in responses[2]


@pytest.mark.parametrize(
    "evaluation,eval_reward_key,expected_key,expected_score",
    [(False, "eval_score", "score", 0.8), (True, "eval_score", "eval_score", 0.2), (True, None, "score", 0.8)],
)
def test_reward_results_use_the_selected_training_or_evaluation_key(
    run, evaluation, eval_reward_key, expected_key, expected_score
):
    args, root = run
    args.reward_key, args.eval_reward_key = "score", eval_reward_key
    reward = {"score": 0.8, "eval_score": 0.2}

    async def named(config, value, evaluation=False):
        return reward

    async def forwarded(config, value, **kwargs):
        return reward

    for function in (named, forwarded):
        score = decorators.trace_reward(args_arg="config", sample_arg="value")(function)
        assert asyncio.run(score(args, sample(), evaluation=evaluation)) is reward
    records = spans(root, "rl.reward.score")
    assert len(records) == 2
    for record in records:
        (row,) = artifact(record, "rl.reward.results")
        assert row["reward"] == reward
        assert row["reward_key"] == expected_key
        assert row["score"] == expected_score
        assert row["status"] == "valid"


def test_batched_reward_suppresses_nested_spans_and_preserves_sources(run):
    args, root = run
    values = [sample(), sample()]

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def reward(args, value):
        await asyncio.sleep(0)
        return 0.0 if value is values[0] else 1.0

    @decorators.trace_reward(args_arg="args", sample_arg="samples")
    async def batch(args, samples):
        return await asyncio.gather(*(reward(args, value) for value in samples))

    with tracing.stage("rl.rollout.generate", attributes={"rl.purpose": "evaluation"}) as generation:
        for value in values:
            value.metadata["_rl_source"] = generation.context()
        sources = [dict(value.metadata["_rl_source"]) for value in values]
        assert asyncio.run(batch(args, samples=values)) == [0.0, 1.0]
    records = spans(root)
    assert len(records) == 2
    (scored,) = spans(root, "rl.reward.score")
    assert not scored.get("links")
    assert not spans(root, "rl.reward.batch")
    assert "rl.reward.name" not in attrs(scored)
    assert "rl.reward.type" not in attrs(scored)
    assert attrs(scored)["rl.purpose"] == "evaluation"
    results = artifact(scored, "rl.reward.results")
    assert [r["reward"] for r in results] == [0.0, 1.0]
    assert all(row["reward_key"] is None for row in results)
    assert all("value" not in row and "scalar_key" not in row for row in results)
    assert len({r["export_id"] for r in results}) == 2
    assert [value.metadata["_rl_source"] for value in values] == sources
    # Context reset: a later standalone call records its own span.
    assert asyncio.run(reward(args, sample())) == 1.0
    assert len(spans(root, "rl.reward.score")) == 2
    assert "rl.purpose" not in attrs(spans(root, "rl.reward.score")[-1])


@pytest.mark.parametrize("failure", [ValueError, asyncio.CancelledError])
def test_batched_reward_records_call_failure_without_waiting_for_siblings(run, failure):
    args, root = run
    original = failure("scorer failed")

    async def execute():
        release = asyncio.Event()
        values = [sample() for _ in range(3)]
        children = []

        @decorators.trace_reward(args_arg="args", sample_arg="value")
        async def reward(args, value):
            if value is values[1]:
                raise original
            if value is values[2]:
                await release.wait()
            return 1.0

        @decorators.trace_reward(args_arg="args", sample_arg="samples")
        async def batch(args, samples):
            children.extend(asyncio.create_task(reward(args, value)) for value in samples)
            return await asyncio.gather(*children)

        with pytest.raises(failure) as error:
            await batch(args, values)
        assert error.value is original
        assert not children[2].done()
        (record,) = spans(root, "rl.reward.score")
        assert record["status"]["code"] == 2
        rows = artifact(record, "rl.reward.results")
        assert len(rows) == 3
        assert all(row["status"] == "error" and "scorer failed" in row["reason"] for row in rows)
        assert all("reward" not in row for row in rows)
        assert all("score" not in row for row in rows)
        release.set()
        await asyncio.gather(*children, return_exceptions=True)
        # An exception in the outer call must also restore the tracing context.
        assert await reward(args, values[0]) == 1.0

    asyncio.run(execute())
    assert len(spans(root, "rl.reward.score")) == 2
    assert not spans(root, "rl.reward.batch")


@pytest.mark.parametrize("mode", ["generate", "resume_generate", "reuse", "resume_reward", "skipped"])
def test_sglang_sample_paths_record_mode_and_generation_steps(run, monkeypatch, mode):
    rollout = pytest.importorskip("relax.engine.rollout.sglang_rollout", exc_type=ModuleNotFoundError)
    from relax.utils.types import Sample

    args, root = run
    args.partial_rollout = args.group_rm = False
    args.custom_generate_function_path = None
    value = Sample(index=5, group_index=2, prompt="question", response="")
    if mode in ("resume_generate", "reuse", "resume_reward"):
        value.response = "existing"
        value.response_length = 1
        value.weight_versions = ["v0"]
        value.metadata["_rl_generation_start_step"] = 3
    if mode == "reuse":
        value.status, value.reward = Sample.Status.COMPLETED, 1.0
    elif mode in ("resume_generate", "resume_reward"):
        value.status = Sample.Status.ABORTED

    def restore(sample):
        sample.status = Sample.Status.COMPLETED
        return True

    partial = SimpleNamespace(restore=restore, bind=lambda sample: None, clear=lambda sample: None)
    state = SimpleNamespace(
        partial_genrm=partial if mode == "resume_reward" else None,
        semaphore=asyncio.Semaphore(1),
        aborted=mode == "skipped",
        dp_rank_context=nullcontext,
    )
    calls = []

    async def generate(args, sample, params, evaluation=False):
        calls.append("generation")
        assert tracing.inject_context()["traceparent"]
        sample.response += " answer"
        sample.status = Sample.Status.COMPLETED
        sample.weight_versions.extend(["v1", "v2", "v1"])
        return sample

    @decorators.trace_reward(args_arg="args", sample_arg="sample")
    async def reward(args, sample, **kwargs):
        calls.append("reward")
        return 1.0

    monkeypatch.setattr(rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(rollout, "generate", generate)
    monkeypatch.setattr(rollout, "async_rm", reward)
    monkeypatch.setattr(rollout.opd, "is_opd_enabled", lambda *a, **kw: False)
    monkeypatch.setattr(rollout.opd, "is_teacher_routing_enabled", lambda *a, **kw: False)
    with tracing.iteration_context(7), rollout_scope(args, 7) as parent:
        assert asyncio.run(rollout.generate_and_rm(args, value, {})) is value
    (record,) = spans(root, "rl.rollout.sample")
    assert record["parentSpanId"] == parent.span.get_span_context().span_id.to_bytes(8, "big").hex()
    assert attrs(record)["rl.sample.index"] == str(value.index)
    assert attrs(record)["rl.sample.generate.type"] == "sglang"
    assert "_rl_sample_id" not in value.metadata
    if mode == "skipped":
        assert "rl.sample.generation.mode" not in attrs(record)
    else:
        assert attrs(record)["rl.sample.generation.mode"] == mode
    assert attrs(record)["rl.step.id"] == "7"
    assert "rl.model.version" not in attrs(record)
    if mode == "skipped":
        assert "rl.model.versions" not in attrs(record)
    else:
        expected_versions = [] if mode == "generate" else ["v0"]
        if mode in ("generate", "resume_generate"):
            expected_versions.extend(["v1", "v2"])
        assert attrs(record)["rl.model.versions"] == {"values": [{"stringValue": v} for v in expected_versions]}
    assert ("generation" in calls) == (mode in ("generate", "resume_generate"))
    assert ("reward" in calls) == (mode in ("generate", "resume_generate", "resume_reward"))
    if mode == "skipped":
        assert attrs(record)["rl.sample.status"] == "aborted"
        assert "rl.sample.generation.start_step" not in attrs(record)
    else:
        assert attrs(record)["rl.sample.generation.start_step"] == ("7" if mode == "generate" else "3")
    scores = spans(root, "rl.reward.score")
    if scores:
        assert scores[0]["parentSpanId"] == record["spanId"]
        assert int(scores[0]["endTimeUnixNano"]) <= int(record["endTimeUnixNano"])
    assert tracing.inject_context() is None


def test_real_batched_reward_entrypoint_records_one_score(run, monkeypatch):
    pytest.importorskip("ray")
    from relax.engine import rewards

    args, root = run

    async def execute_batch(args, samples, **kwargs):
        return [1.0 for _ in samples]

    monkeypatch.setattr(rewards, "_get_reward_executor", lambda args: SimpleNamespace(execute_batch=execute_batch))
    assert asyncio.run(rewards.batched_async_rm(args, [sample(), sample()])) == [1.0, 1.0]
    (record,) = spans(root, "rl.reward.score")
    assert not record.get("parentSpanId")
    assert len(artifact(record, "rl.reward.results")) == 2


@pytest.mark.parametrize("structured", [False, True])
def test_filter_callable_and_normal_drop(run, structured):
    import inspect

    from relax.engine.filters.base_types import DynamicFilterOutput, call_dynamic_filter

    args, root = run
    output = DynamicFilterOutput(keep=False, reason="constant group reward") if structured else False

    class Filter:
        def __call__(self, args, values):
            return output

    functions = [Filter(), partial(lambda args, values: output)]
    wrapped = [decorators.trace_filter_function(function) for function in functions]
    assert spans(root) == []
    values = [sample(), sample()]
    with tracing.stage("filter.source") as source:
        source_context = source.context()
        for value in values:
            value.metadata["_rl_source"] = source_context
    for function, traced in zip(functions, wrapped, strict=True):
        assert inspect.signature(traced) == inspect.signature(function)
        result = call_dynamic_filter(traced, args, values)
        if structured:
            assert result is output
        else:
            assert result.keep is output
    assert all(value.metadata["_rl_source"] == source_context for value in values)
    assert not spans(root, "rl.data.filter.sample")
    records = spans(root, "rl.data.filter")
    assert len(records) == 2
    for record in records:
        assert record.get("status", {}).get("code", 0) == 0
        assert not record.get("links")
        assert attrs(record)["rl.filter.name"] == args.dynamic_sampling_filter_path
        assert "rl.execution.side" not in attrs(record)
        assert "rl.batch.id" not in attrs(record)
        assert "rl.batch.size" not in attrs(record)
        results = artifact(record, "rl.filter.results")
        assert len({r["export_id"] for r in results}) == 2
        assert all(r["decision"] == "drop" for r in results)
        assert {r["reason"] for r in results} == {"constant group reward" if structured else None}


def test_builtin_filter_kept_results_are_json_serializable(run):
    from relax.engine.filters.dynamic_sampling_filters import check_reward_nonzero_std
    from relax.utils.types import Sample

    args, root = run
    values = [Sample(reward=0.0), Sample(reward=1.0)]
    result = decorators.trace_filter_function(check_reward_nonzero_std)(args, values)
    assert result.keep
    (record,) = spans(root, "rl.data.filter")
    rows = artifact(record, "rl.filter.results")
    assert len(rows) == 2
    assert all(row["keep"] is True and row["decision"] == "keep" for row in rows)


@pytest.mark.parametrize("enabled", [False, True])
def test_loaded_filter_preserves_failure(run, monkeypatch, enabled):
    args, root = run
    monkeypatch.setenv("RL_LENS_ENABLED", str(enabled).lower())
    error = RuntimeError("filter failed")
    calls = []

    @decorators.trace_filter_function
    def fail(args, values):
        calls.append(values)
        raise error

    values = [sample()]
    with pytest.raises(RuntimeError) as raised:
        fail(args, values)
    assert raised.value is error
    assert calls == [values]
    records = spans(root, "rl.data.filter")
    assert len(records) == int(enabled)
    if enabled:
        assert records[0]["status"]["code"] == 2


def test_transfer_backfill_keeps_source_step_and_export_ids(run):
    args, root = run

    @decorators.trace_transfer(samples_arg="samples", partition_arg="rollout_id")
    async def transfer(args, samples, batch_count, rollout_id, client):
        return "ack"

    member = sample()
    with tracing.iteration_context(4):
        assert asyncio.run(transfer(args, [[member]], 0, 3, None)) == "ack"
    record = spans(root, "rl.data.transfer")[0]
    assert attrs(record)["rl.step.id"] == "4"
    assert attrs(record)["rl.transfer.target.step_id"] == "3"
    assert not spans(root, "rl.data.transfer.sample")
    assert artifact(record, "rl.transfer.data") == {"export_ids": [_sample_data._export_id(member)]}


@pytest.mark.parametrize("error", [TimeoutError("no ACK"), asyncio.CancelledError()])
def test_failed_transfer_preserves_error_and_records_export_ids(run, error):
    args, root = run

    @decorators.trace_transfer(samples_arg="samples", partition_arg="rollout_id")
    async def transfer(args, samples, batch_count, rollout_id, client):
        raise error

    with pytest.raises(type(error)) as raised:
        asyncio.run(transfer(args, [[sample()]], 0, 1, None))
    assert raised.value is error
    (record,) = spans(root, "rl.data.transfer")
    assert record["status"]["code"] == 2
    assert len(artifact(record, "rl.transfer.data")["export_ids"]) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_transfer_explicit_bindings_preserve_signature_defaults_and_result(run, monkeypatch, enabled):
    import inspect

    _, root = run
    monkeypatch.setenv("RL_LENS_ENABLED", str(enabled).lower())
    result = object()
    values = [[sample()]]

    async def put(marker, /, *, rows, destination=3):
        assert marker is result
        assert rows is values
        assert destination == 3
        return marker

    wrapped = decorators.trace_transfer(samples_arg="rows", partition_arg="destination")(put)
    assert inspect.signature(wrapped) == inspect.signature(put)
    assert asyncio.run(wrapped(result, rows=values)) is result
    records = spans(root, "rl.data.transfer")
    assert len(records) == int(enabled)
    if enabled:
        assert attrs(records[0])["rl.transfer.target"] == "train_3"
        assert artifact(records[0], "rl.transfer.data") == {"export_ids": [_sample_data._export_id(values[0][0])]}


@pytest.mark.parametrize("samples_arg,partition_arg", [("missing", "destination"), ("rows", "kwargs")])
def test_transfer_invalid_bindings_do_not_break_business(run, samples_arg, partition_arg):
    _, root = run
    result = object()
    calls = []
    values = [sample()]

    @decorators.trace_transfer(samples_arg=samples_arg, partition_arg=partition_arg)
    async def put(rows, destination, **kwargs):
        calls.append((rows, destination))
        return result

    assert asyncio.run(put(values, 3)) is result
    assert calls == [(values, 3)]
    assert not spans(root, "rl.data.transfer")


@pytest.mark.parametrize(
    "histories,versions",
    [([[], []], []), ([["7"], ["7"]], ["7"]), ([["7", "8", None, ""], ["8", "9"]], ["7", "8", "9"])],
)
@pytest.mark.parametrize(
    "mode,reward_key,eval_reward_key,expected_key",
    [
        ("train", None, None, None),
        ("train", "score", "eval_score", "score"),
        ("eval", "score", "eval_score", "eval_score"),
        ("eval", "score", None, "score"),
    ],
)
def test_agent_trace_preserves_branches_attempts_and_cross_step_identity(
    run, histories, versions, mode, reward_key, eval_reward_key, expected_key
):
    from relax.agentic.pipeline import SessionSpec
    from relax.utils.tracing.agentic import SessionTrace

    args, root = run
    args.reward_key = reward_key
    args.eval_reward_key = eval_reward_key
    provided_reward = 0.0 if reward_key is None else {"score": 0.8, "eval_score": 0.2}
    args.agent_command = "python agent.py"
    calls = {
        "request": {
            "request_id": "request",
            "started_at": "2026-11-09T00:00:00Z",
            "finished_at": "2026-11-09T00:00:01Z",
            "parent_state_hash": "root",
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "resp_state_hash": "c",
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            "attempts": [
                {"attempt_index": 0, "status": "aborted"},
                {
                    "attempt_index": 1,
                    "status": "completed",
                    "backend_request_id": "backend-1",
                    "backend_timing": {"inference_time": 0.5},
                    "metadata": {"weight_version": "7", "output_token_logprobs": [[0.1, 42]]},
                },
            ],
        }
    }
    node = lambda identity, parent, messages, kind="resp", request_id=None: SimpleNamespace(
        state_hash=identity,
        parent_state_hash=parent,
        kind=kind,
        messages_delta=messages,
        export_metadata_patch={"request_id": request_id} if request_id is not None else {},
        tools=[],
    )
    forest = SimpleNamespace(
        label="answer",
        static_metadata={},
        nodes_by_hash={
            "root": node("root", None, [{"role": "user", "content": "task"}], kind="obs"),
            "a": node(
                "a",
                "root",
                [
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "tool-1", "function": {"name": "search", "arguments": "{}"}}],
                    }
                ],
                request_id="tool-request",
            ),
            "b": node(
                "b", "a", [{"role": "tool", "tool_call_id": "tool-1", "content": "final tool result"}], kind="obs"
            ),
            "c": node("c", "root", [{"role": "assistant", "content": "other branch"}], request_id="request"),
        },
    )
    session = SimpleNamespace(
        session_id="session",
        observation=SessionObservation(calls=calls),
        session_sampling_params={"temperature": 0.8},
        forest=forest,
        group=SimpleNamespace(rollout_mode=mode, group_id="group", result_cells={"session": None}),
    )
    from relax.agentic.pipeline.runtime import _build_session_specs
    from relax.agentic.runner.ipc import SessionInput
    from relax.utils.types import Sample

    (spec,) = _build_session_specs([Sample(prompt="task")], session_ids=["session"], include_input_payload=True)
    session_input = SessionInput("session", "train", "group", input_payload=spec.input_payload)
    assert session_input.to_agent_payload() == {"messages": [{"role": "user", "content": "task"}]}
    trace = SessionTrace(
        args,
        group=session.group,
        spec=SessionSpec(session_id="session", index=0, group_index=2, label=forest.label),
    )
    trace.record_config(input_payload=session_input.input_payload, sampling_params=session.session_sampling_params)
    trace.finish(success=True)
    assert spans(root) == []
    trace.start()
    trace.start()
    trace.record_config(input_payload=session_input.input_payload, sampling_params=session.session_sampling_params)
    identity = trace.agent_span.context()
    trace.record_step(0)
    trace.record_step(1)
    trace.record_execution_end(None)
    trace.record_states(forest)
    exports = [
        (
            "a",
            {
                "name": "first",
                "sample_payload": Sample(
                    sample_export_id=11,
                    response_length=3,
                    reward=provided_reward,
                    weight_versions=histories[0],
                ).to_dict(),
            },
        ),
        (
            "c",
            {
                "name": "second",
                "sample_payload": Sample(
                    sample_export_id=12, response_length=3, weight_versions=histories[1]
                ).to_dict(),
            },
        ),
    ]
    trace.record_exports(exports, 1.0)
    trace.finish(success=True, observation=session.observation)

    @decorators.trace_reward(args_arg="args", sample_arg="sample")
    async def score(args, sample):
        return sample.sample_export_id / 10

    for _, payload in exports:
        asyncio.run(score(args, Sample.from_dict(payload["sample_payload"])))
    (detail,) = spans(root, "rl.rollout.sample")
    scores = spans(root, "rl.reward.score")
    responses = artifact(detail, "rl.sample.response")
    assert responses[0]["export_id"] == "11" and responses[0]["reward"] == provided_reward
    assert responses[1]["export_id"] == "12" and "reward" not in responses[1]
    assert responses[0]["reward_key"] == expected_key
    assert "reward_key" not in responses[1]
    assert "rl.model.version" not in attrs(detail)
    if versions:
        assert attrs(detail)["rl.model.versions"] == {"values": [{"stringValue": v} for v in versions]}
    else:
        assert "rl.model.versions" not in attrs(detail)
    assert "rl.prompt.id" not in attrs(detail)
    rows = [row for b in scores for row in artifact(b, "rl.reward.results")]
    assert {(r["export_id"], r["reward"]) for r in rows} == {("11", 1.1), ("12", 1.2)}
    record = spans(root)[0]
    assert identity["span_id"] == record["spanId"]
    assert attrs(record)["rl.step.id"] == "0"
    assert attrs(detail)["rl.step.id"] == "0"
    assert attrs(detail)["rl.sample.index"] == "0"
    assert attrs(detail)["rl.group.index"] == "2"
    for span in (record, detail):
        assert attrs(span)["rl.session.id"] == "session"
        assert attrs(span)["rl.group.id"] == "group"
        assert "rl.sample.id" not in attrs(span)
    assert attrs(record)["rl.group.expected_sessions"] == "1"
    assert attrs(record)["rl.session.turn_count"] == "1"
    assert attrs(record)["rl.session.export_count"] == "2"
    assert "rl.batch.id" not in attrs(detail)
    assert "rl.sample.memberships" not in attrs(detail)
    data = artifact(record, "rl.trajectory.data")
    assert "step_memberships" not in data
    assert data["input"]["model"] == "models/policy"
    assert len(data["states"]) == 4
    assert len(data["requests"][0]["attempts"]) == 2
    assert data["tools"][0]["return_message"]["content"] == "final tool result"
    assert data["requests"][0]["start_time"] == 1794182400.0
    request = data["requests"][0]
    (response_state,) = [state for state in data["states"] if state["request_id"] == request["request_id"]]
    assert response_state["hash"] == request["resp_state_hash"]
    assert response_state["parent_hash"] == request["parent_state_hash"]
    assert request == {
        "request_id": "request",
        "model": "models/policy",
        "parent_state_hash": "root",
        "resp_state_hash": "c",
        "start_time": 1794182400.0,
        "end_time": 1794182401.0,
        "input_messages": [{"role": "user", "content": "task"}],
        "response_messages": [{"role": "assistant", "content": "other branch"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        "attempts": [{}, {"backend_request_id": "backend-1"}],
    }
    assert calls["request"]["started_at"] == "2026-11-09T00:00:00Z"
    assert calls["request"]["attempts"][1]["metadata"]["output_token_logprobs"] == [[0.1, 42]]
    assert {item["export_id"] for item in data["exports"]} == {"11", "12"}


def test_agent_trace_reconstructs_messages_from_states_without_mutating_calls(run):
    from relax.agentic.pipeline import SessionSpec
    from relax.utils.tracing.agentic import SessionTrace

    args, root = run
    args.agent_command = "agent.py"
    group = SimpleNamespace(rollout_mode="train", group_id="group", result_cells={})
    trace = SessionTrace(args, group=group, spec=SessionSpec(session_id="session"))
    image_uri = "data:image/png;base64,QUJDRA=="
    image = {"type": "image_url", "image_url": {"url": image_uri}}
    observation = SessionObservation(
        calls={
            "first": {
                "request_id": "first",
                "parent_state_hash": "prompt",
                "resp_state_hash": "answer",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
            "second": {
                "request_id": "second",
                "parent_state_hash": "followup",
                "resp_state_hash": "answer-2",
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
            "missing": {
                "request_id": "missing",
                "parent_state_hash": "orphan",
                "resp_state_hash": "unavailable",
                "usage": {"prompt_tokens": 1, "completion_tokens": 3},
            },
        },
    )
    nodes = {
        identity: SimpleNamespace(
            state_hash=identity,
            parent_state_hash=parent,
            kind="resp" if role == "assistant" else "obs",
            messages_delta=[{"role": role, "content": content}],
            export_metadata_patch={},
            tools=None,
        )
        for identity, parent, role, content in (
            ("prompt", None, "user", "question"),
            ("answer", "prompt", "assistant", "answer"),
            ("followup", "answer", "user", "followup"),
            ("answer-2", "followup", "assistant", [image]),
            ("branch", "prompt", "tool", [image]),
            ("orphan", "unavailable", "user", "partial input"),
        )
    }
    nodes["branch"].messages_delta[0]["tool_call_id"] = "image-tool"
    input_payload = {"messages": [{"role": "user", "content": [{"type": "text", "text": "question"}, image]}]}
    trace.start()
    trace.record_config(input_payload=input_payload, sampling_params={})
    trace.record_states(SimpleNamespace(static_metadata={}, nodes_by_hash=nodes))
    export = {"name": "answer", "sample_payload": {"sample_export_id": 1, "response_length": 2}}
    trace.record_exports([("answer-2", export)], 1.0)
    trace.finish(success=True, observation=observation)
    (agent,) = spans(root, "rl.agent.run")
    (sample_span,) = spans(root, "rl.rollout.sample")
    data = artifact(agent, "rl.trajectory.data")
    messages = artifact(sample_span, "rl.sample.input")
    text, image_ref = messages[0]["content"]
    assert text == {"type": "text", "text": "question"}
    assert image_ref["image_url"]["url"].startswith("<media:sha256:")
    assert data["input"]["input_payload"]["messages"] == messages
    assert data["tools"][0]["return_message"]["content"] == [image_ref]
    assert image_uri not in json.dumps(data)
    assert artifact(sample_span, "rl.sample.response")[0]["messages"][0]["content"] == [image_ref]
    assert input_payload["messages"][0]["content"][-1]["image_url"]["url"] == image_uri
    assert nodes["answer-2"].messages_delta[0]["content"][0]["image_url"]["url"] == image_uri
    requests = {request["request_id"]: request for request in data["requests"]}
    assert requests["first"]["input_messages"] == [{"role": "user", "content": "question"}]
    assert requests["second"]["input_messages"] == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "followup"},
    ]
    assert "input_messages" not in requests["missing"]
    assert requests["first"]["response_messages"] == [{"role": "assistant", "content": "answer"}]
    assert requests["second"]["response_messages"] == [{"role": "assistant", "content": [image_ref]}]
    assert "response_messages" not in requests["missing"]
    assert attrs(agent)["rl.session.turn_count"] == "3"
    assert attrs(agent)["rl.session.output_tokens"] == "6"
    assert all("input_messages" not in call and "response_messages" not in call for call in observation.calls.values())


@pytest.mark.parametrize("fails", [False, True])
def test_trace_model_train_preserves_calls_outside_training_rpc(run, fails):
    _, root = run
    arguments = (3, object(), object(), object(), object(), object())
    result = object()
    failure = RuntimeError("training failed")

    def unexpected_args():
        pytest.fail("Untraced calls must not require Megatron arguments")

    @train_trace.trace_model_train(step_arg="rollout_id", model_arg="model", get_args=unexpected_args)
    def entry(rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches):
        assert (rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches) == arguments
        if fails:
            raise failure
        return result

    with tracing.stages.actor_train() as parent:
        if fails:
            with pytest.raises(RuntimeError) as raised:
                entry(*arguments)
            assert raised.value is failure
        else:
            assert entry(*arguments) is result
        assert tracing.current_stage() is parent
    assert len(spans(root, "rl.actor.train")) == 1


@pytest.mark.parametrize("call_style", ["positional", "keyword", "defaults"])
def test_trace_model_train_extracts_configured_parameters(run, call_style):
    import inspect

    from relax.utils.tracing import _train as train

    args, root = run
    model = [SimpleNamespace(role="critic")]
    result = object()

    @train.trace_model_train(step_arg="step", model_arg="models", get_args=lambda: args)
    def entry(payload, step=7, *, models=model, option=None):
        assert payload == "input" and step == 7
        assert models is model and option is result
        assert tracing.current_stage().name == "rl.critic.train"
        return result

    @train.trace_train_rank
    def execute(owner, rollout_id):
        if call_style == "positional":
            return entry("input", 7, models=model, option=result)
        if call_style == "keyword":
            return entry(payload="input", step=7, models=model, option=result)
        return entry("input", option=result)

    with tracing.stages.train_step("critic", step=7) as parent:
        assert execute(SimpleNamespace(args=args, role="critic"), 7, trace_headers=parent.headers()) is result
    (record,) = spans(root, "rl.critic.train")
    (rank,) = spans(root, "rl.critic.train_rank")
    assert record["parentSpanId"] == rank["spanId"]
    assert attrs(record)["rl.step.id"] == "7"
    assert inspect.signature(entry) == inspect.signature(entry.__wrapped__)


def test_megatron_process_topology_reaches_rank_phase_and_direct_spans(run, monkeypatch, run_train):
    from relax.backends.megatron import tracing_utils as megatron_trace
    from relax.utils.tracing import _train as train

    args, root = run
    args.advantage_estimator = "grpo"

    def dp_rank(*, with_context_parallel):
        assert with_context_parallel is False
        return 1

    mpu = SimpleNamespace(
        get_data_parallel_rank=dp_rank,
        get_context_parallel_rank=lambda: 2,
        get_tensor_model_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 3,
        get_expert_model_parallel_rank=lambda: 4,
        get_data_parallel_world_size=lambda **kwargs: 2,
        get_context_parallel_world_size=lambda: 4,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pipeline_model_parallel_world_size=lambda: 4,
        get_expert_model_parallel_world_size=lambda: 8,
        is_pipeline_last_stage=lambda **kwargs: True,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    with tracing.stage("before_process_topology"):
        pass
    for key, value in megatron_trace.process_attributes(5, 32).items():
        tracing.set_process_attribute(key, value)

    @train_trace.trace_log_probs(prefix_arg="store_prefix")
    def forward(owner, data_iterator, num_microbatches, store_prefix=""):
        return None

    @train.trace_train_rank
    def execute(owner, rollout_id):
        forward(owner, [], 1, store_prefix="ref_")
        with tracing.stages.advantage_compute():
            pass

        def train_body():
            pass

        run_train(args, rollout_id, train_body)

    with tracing.stages.train_step("actor", step=7) as dispatch:
        worker = SimpleNamespace(args=args, role="actor", _rank=5, _world_size=32)
        execute(worker, 7, trace_headers=dispatch.headers())
    records = spans(root)
    coordinates = {
        "rl.backend.name": "megatron",
        "rl.parallel.global.rank": "5",
        "rl.parallel.global.world_size": "32",
        "rl.parallel.dp.rank": "1",
        "rl.parallel.dp.world_size": "2",
        "rl.parallel.cp.rank": "2",
        "rl.parallel.cp.world_size": "4",
        "rl.parallel.tp.rank": "0",
        "rl.parallel.tp.world_size": "1",
        "rl.parallel.pp.rank": "3",
        "rl.parallel.pp.world_size": "4",
        "rl.parallel.ep.rank": "4",
        "rl.parallel.ep.world_size": "8",
    }
    early = next(record for record in records if record["name"] == "before_process_topology")
    assert coordinates.keys().isdisjoint(attrs(early))
    for name in ("rl.actor.train_rank", "rl.actor.train", "rl.advantage.compute", "rl.reference.log_probs"):
        (record,) = [record for record in records if record["name"] == name]
        assert coordinates.items() <= attrs(record).items()


@pytest.mark.parametrize("identity_kind", ["export", "index"])
def test_actor_train_records_update_membership_from_cpu_identities(run, monkeypatch, identity_kind, run_train):
    import torch

    from relax.backends.megatron import tracing_utils as megatron_trace
    from relax.utils.tracing import _train as train

    args, root = run
    args.advantage_estimator = "grpo"
    identity_field = "sample_export_ids" if identity_kind == "export" else "sample_indices"
    result_key = "export_id" if identity_kind == "export" else "sample_index"
    cp = {"rank": 0}
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_data_parallel_rank=lambda **kwargs: 0,
        get_context_parallel_rank=lambda: cp["rank"],
        get_pipeline_model_parallel_rank=lambda: 0,
        get_expert_model_parallel_rank=lambda: 0,
        get_data_parallel_world_size=lambda **kwargs: 1,
        get_context_parallel_world_size=lambda: 2,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_expert_model_parallel_world_size=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))

    @train.trace_train_rank
    def execute(owner, rollout_id):
        # Meta tensors reject host reads; tracing only needs the CPU identities.
        data = {
            identity_field: [23],
            "loss_masks": [torch.empty(4, device="meta")],
            "advantages": [torch.empty(4, device="meta")],
        }

        def train_body():
            for step in (0, 1):
                data[identity_field] = [23]
                with train.record_update(args, rollout_id, step, "actor"):
                    train.record_samples(megatron_trace.sample_identities(data))
                    train.record_samples(
                        megatron_trace.sample_identities(data)
                    )  # Repeated microbatches share one relation.
                    train.record_samples(megatron_trace.sample_identities({**data, "__is_dummy__": True}))
                    data[identity_field] = torch.empty(1, device="meta")
                    train.record_optimizer_result(step == 1, "zero_effective_tokens" if step == 0 else None)

        run_train(args, rollout_id, train_body)
        assert len(spans(root, "rl.actor.train")) == cp["rank"] + 1

    with tracing.stages.train_step("actor", step=0) as dispatch:
        for rank in (0, 1):
            cp["rank"] = rank
            for key, value in megatron_trace.process_attributes(rank, 2).items():
                tracing.set_process_attribute(key, value)
            assert execute(SimpleNamespace(args=args, role="actor"), 0, trace_headers=dispatch.headers()) is None
    rank_spans = {r["spanId"]: r for r in spans(root, "rl.actor.train_rank")}
    records = spans(root, "rl.actor.train")
    assert len(records) == len(rank_spans) == 2
    assert {attrs(record)["rl.parallel.global.rank"] for record in rank_spans.values()} == {"0", "1"}
    assert all(attrs(record)["rl.parallel.global.world_size"] == "2" for record in rank_spans.values())
    assert all(record["parentSpanId"] == dispatch.context()["span_id"] for record in rank_spans.values())
    assert not spans(root, "rl.actor.train.sample")
    for record in records:
        assert record["traceId"] == dispatch.context()["trace_id"]
        assert attrs(rank_spans[record["parentSpanId"]])["rl.parallel.cp.rank"] == attrs(record)["rl.parallel.cp.rank"]
        assert "rl.batch.size" not in attrs(record)
        assert artifact(record, "rl.train.results") == {
            "updates": [
                {"update_id": "generation:actor:0:0", "status": "skipped", "reason": "zero_effective_tokens"},
                {"update_id": "generation:actor:0:1", "status": "committed", "reason": None},
            ],
            "uses": (
                [{result_key: "23", "update_id": f"generation:actor:0:{step}"} for step in (0, 1)]
                if attrs(record)["rl.parallel.cp.rank"] == "0"
                else []
            ),
        }


@pytest.mark.parametrize("fails", [False, True])
def test_critic_train_records_only_timing(run, monkeypatch, fails, run_train):
    from relax.backends.megatron import tracing_utils as megatron_trace
    from relax.utils.tracing import _train as train

    args, root = run
    failure = RuntimeError("critic failed")

    def unexpected_collection(value):
        pytest.fail("Critic training must not collect results")

    monkeypatch.setattr(megatron_trace, "_cpu_list", unexpected_collection)

    @train.trace_train_rank
    def execute(owner, rollout_id):
        data = {"sample_export_ids": [23]}

        def train_body():
            with train.record_update(args, rollout_id, 0, "critic"):
                train.record_samples(megatron_trace.sample_identities(data))
                train.record_optimizer_result(True)
                if fails:
                    raise failure

        run_train(args, rollout_id, train_body, role="critic")

    with tracing.stages.train_step("critic", step=0) as parent:
        with pytest.raises(RuntimeError) if fails else nullcontext():
            execute(SimpleNamespace(args=args, role="critic"), 0, trace_headers=parent.headers())
    (record,) = spans(root, "rl.critic.train")
    (rank,) = spans(root, "rl.critic.train_rank")
    assert record["parentSpanId"] == rank["spanId"]
    assert "rl.train.results" not in attrs(record)
    assert "relax.observation.partial" not in attrs(record)
    assert record.get("status", {}).get("code", 0) == (2 if fails else 0)
    assert tracing.current_stage() is None


def test_actor_train_preserves_update_when_identity_capture_fails(run, monkeypatch, run_train):
    import torch

    from relax.backends.megatron import tracing_utils as megatron_trace
    from relax.utils.tracing import _train as train

    args, root = run
    args.advantage_estimator = "grpo"
    monkeypatch.setitem(
        sys.modules,
        "megatron.core",
        SimpleNamespace(
            mpu=SimpleNamespace(
                get_tensor_model_parallel_rank=lambda: 0,
                is_pipeline_last_stage=lambda: True,
                get_context_parallel_rank=lambda: 0,
            )
        ),
    )

    @train.trace_train_rank
    def execute(owner, rollout_id):
        def train_body():
            with train.record_update(args, rollout_id, 0, "actor"):
                train.record_samples(
                    megatron_trace.sample_identities({"sample_export_ids": torch.empty(1, device="meta")})
                )
                train.record_optimizer_result(True)

        run_train(args, rollout_id, train_body)

    with tracing.stages.train_step("actor", step=0) as parent:
        execute(SimpleNamespace(args=args, role="actor"), 0, trace_headers=parent.headers())
    (record,) = spans(root, "rl.actor.train")
    assert artifact(record, "rl.train.results") == {
        "updates": [{"update_id": "generation:actor:0:0", "status": "committed", "reason": None}],
        "uses": [],
    }
    assert artifact(record, "relax.observation.partial")["errors"]


def test_checkpoint_failure_preserves_finished_training_without_changing_exception(run, monkeypatch, run_train):
    from relax.utils.tracing import _train as train

    args, root = run
    args.advantage_estimator = "grpo"
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_data_parallel_rank=lambda **kwargs: 0,
        get_context_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "megatron", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    original = OSError("checkpoint failed")

    @train.trace_train_rank
    def execute(owner, rollout_id):
        def train_body():
            with train.record_update(args, rollout_id, 0, "actor"):
                train.record_optimizer_result(True)

        run_train(args, rollout_id, train_body)
        raise original

    with tracing.stage("rl.actor.train_step", step=0) as dispatch:
        with pytest.raises(OSError) as caught:
            execute(
                SimpleNamespace(args=args, role="actor", _rank=0, _world_size=1), 0, trace_headers=dispatch.headers()
            )
    assert caught.value is original
    (record,) = spans(root, "rl.actor.train")
    (worker,) = spans(root, "rl.actor.train_rank")
    assert record["parentSpanId"] == worker["spanId"]
    assert worker["status"]["code"] == 2
    assert record.get("status", {}).get("code", 0) == 0
    assert artifact(record, "rl.train.results")["updates"][0]["status"] == "committed"


def test_sample_calls_keep_identity_and_generation_history_across_steps(run):
    import copy

    args, root = run
    value = sample()
    value.index = 0
    value.prompt = [{"role": "user", "content": "question" * 10000}]
    value.response = ""
    value.response_length = 0
    headers = []

    @hooks.trace_rollout_sample(args_arg="args", sample_arg="value")
    async def process(args, value, mode):
        hooks.record_sample_mode(mode)
        headers.append(tracing.inject_context())
        if mode in ("generate", "resume_generate"):
            value.response += "partial"
            value.response_length += 1
            value.status = Sample.Status.ABORTED if value.response_length == 1 else Sample.Status.COMPLETED
        return value

    parents = []
    for step, mode in enumerate(("generate", "resume_generate", "reuse")):
        with tracing.iteration_context(step), rollout_scope(args, step) as parent:
            parents.append(parent)
            asyncio.run(process(args, value, mode))
        assert len(spans(root, "rl.rollout.sample")) == step + 1
        value = copy.deepcopy(value)  # Buffer serialization does not preserve object identity.
    records = spans(root, "rl.rollout.sample")
    assert [attrs(record)["rl.sample.generation.mode"] for record in records] == [
        "generate",
        "resume_generate",
        "reuse",
    ]
    assert [attrs(record)["rl.sample.status"] for record in records] == ["aborted", "completed", "completed"]
    assert {attrs(record)["rl.sample.index"] for record in records} == {"0"}
    assert "_rl_sample_id" not in value.metadata
    for step, (record, parent) in enumerate(zip(records, parents, strict=True)):
        assert record["parentSpanId"] == f"{parent.span.get_span_context().span_id:016x}"
        assert attrs(record)["rl.step.id"] == str(step)
        assert attrs(record)["rl.sample.generation.start_step"] == "0"
        assert attrs(record)["rl.model.name"] == "policy"
        assert "rl.sample.memberships" not in attrs(record) and not record.get("links")
        assert artifact(record, "rl.sample.input") == value.prompt
    assert len({carrier["traceparent"] for carrier in headers}) == 3
    assert len({artifact(record, "rl.sample.response")[0]["export_id"] for record in records}) == 1


def test_bad_custom_scorer_shape_does_not_replace_business_return(run):
    args, root = run
    value = [1.0]
    samples = [sample(), sample()]

    @decorators.trace_reward(args_arg="args", sample_arg="samples")
    async def score(args, samples):
        return value

    assert asyncio.run(score(args, samples)) is value
    (batch,) = spans(root, "rl.reward.score")
    assert attrs(batch)["relax.reward.result_length_conflict"] is True
    rows = artifact(batch, "rl.reward.results")
    assert [row["export_id"] for row in rows] == [_sample_data._export_id(item) for item in samples]
    assert rows[0]["status"] == "valid" and rows[0]["score"] == 1.0
    assert rows[1]["status"] == "invalid" and rows[1]["reason"]
    assert "reward" not in rows[1] and "score" not in rows[1]


@pytest.mark.parametrize("reward_key", [None, "score"])
def test_single_reward_without_value_is_invalid(run, reward_key):
    args, root = run
    args.reward_key = reward_key

    @decorators.trace_reward(args_arg="args", sample_arg="sample")
    async def reward(args, sample):
        return None

    assert asyncio.run(reward(args, sample())) is None
    (record,) = spans(root, "rl.reward.score")
    (row,) = artifact(record, "rl.reward.results")
    assert row["status"] == "invalid"
    assert "reward" not in row and "score" not in row
    assert row["reason"]


def test_batch_reward_keeps_other_results_when_score_is_missing(run):
    args, root = run
    args.reward_key = "score"
    samples = [sample() for _ in range(5)]
    rewards = [{"score": 1.0}, None, 0.5, {"other": 3.0}, {"score": 0.0}]

    @decorators.trace_reward(args_arg="args", sample_arg="samples")
    async def reward(args, samples):
        return rewards

    assert asyncio.run(reward(args, samples)) is rewards
    (record,) = spans(root, "rl.reward.score")
    rows = artifact(record, "rl.reward.results")
    assert [row["export_id"] for row in rows] == [_sample_data._export_id(item) for item in samples]
    assert [row.get("reward") for row in rows] == rewards
    assert [rows[0]["score"], rows[4]["score"]] == [1.0, 0.0]
    assert all("score" not in row for row in rows[1:4])
    assert [row["status"] for row in rows] == ["valid", "invalid", "invalid", "invalid", "valid"]
    assert all(row.get("reason") for row in rows[1:4])


def test_aborted_sample_call_ends_with_known_response(run):
    args, root = run
    value = sample()
    value.prompt, value.response = "question", "unfinished answer"
    value.status = Sample.Status.ABORTED

    @hooks.trace_rollout_sample(args_arg="args", sample_arg="value")
    async def generate(args, value):
        return value

    asyncio.run(generate(args, value))
    (detail,) = spans(root, "rl.rollout.sample")
    assert attrs(detail)["rl.sample.status"] == "aborted"
    assert artifact(detail, "rl.sample.response")[0]["messages"] == [{"role": "assistant", "content": value.response}]
    assert artifact(detail, "rl.sample.response")[0]["status"] == "aborted"


@pytest.mark.parametrize("mutable", [False, True])
def test_custom_batch_reward_keeps_final_values_without_inner_spans(run, mutable):
    args, root = run
    args.reward_key = "score" if mutable else None
    values = [sample(), sample()]

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def inner(args, value):
        return {"score": 1.0} if mutable else 1.0

    @decorators.trace_reward(args_arg="config", sample_arg="values")
    async def outer(config, values):
        results = await asyncio.gather(*(inner(config, value) for value in values))
        if mutable:
            for result in results:
                result["score"] *= 2
            return results
        return [2 * result for result in results]

    expected = [{"score": 2.0}] * 2 if mutable else [2.0, 2.0]
    assert asyncio.run(outer(args, values)) == expected
    (batch,) = spans(root, "rl.reward.score")
    assert [row["reward"] for row in artifact(batch, "rl.reward.results")] == expected
    assert [row["score"] for row in artifact(batch, "rl.reward.results")] == [2.0, 2.0]
    assert all(row["reward_key"] == args.reward_key for row in artifact(batch, "rl.reward.results"))
    assert not spans(root, "rl.reward.batch")
    assert "rl.batch.size" not in attrs(batch)
    assert all("_rl_source" not in value.metadata for value in values)


def test_inject_context_mutates_headers_and_preserves_routing(run, monkeypatch):
    from opentelemetry.trace import get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    args, _ = run
    headers = {"X-SMG-Routing-Key": "session-1", "TraceParent": "stale", "tracestate": "stale=state"}
    assert tracing.inject_context() is None
    empty_headers = {}
    assert tracing.inject_context(empty_headers) is empty_headers
    assert tracing.inject_context(headers) is headers
    assert headers["TraceParent"] == "stale"
    with tracing.stage("rl.rollout.sample") as parent:
        assert tracing.inject_context(headers) is headers
        context = get_current_span(TraceContextTextMapPropagator().extract(headers)).get_span_context()
        assert context.trace_id == parent.span.get_span_context().trace_id
        assert context.span_id == parent.span.get_span_context().span_id
        assert headers["X-SMG-Routing-Key"] == "session-1"
        assert "TraceParent" not in headers and "tracestate" not in headers
        with tracing.stage("custom.child"):
            explicit = tracing.inject_context(parent=parent)
            assert explicit["traceparent"] == headers["traceparent"]
        monkeypatch.setenv("RL_LENS_ENABLED", "0")
        untouched = {"TraceParent": "original"}
        assert tracing.inject_context(parent=parent) is None
        assert tracing.inject_context(untouched, parent=parent) is untouched
        assert untouched == {"TraceParent": "original"}
        monkeypatch.setenv("RL_LENS_ENABLED", "1")
    assert tracing.inject_context() is None
    assert tracing.inject_context(parent=parent) is None


def test_concurrent_generation_requests_inherit_their_own_sample(run):
    args, root = run
    carriers = {}

    async def execute():
        ready = asyncio.Event()
        entered = 0

        @hooks.trace_rollout_sample(args_arg="args", sample_arg="value")
        async def generate(state, args, value):
            nonlocal entered
            entered += 1
            if entered == 2:
                ready.set()
            await ready.wait()
            carriers[value.index] = tracing.inject_context({"X-SMG-Routing-Key": str(value.index)})
            await asyncio.sleep(0)
            assert tracing.inject_context()["traceparent"] == carriers[value.index]["traceparent"]
            return value

        values = [sample(), sample()]
        for index, value in enumerate(values):
            value.index = index
        tasks = [asyncio.create_task(generate(None, args, value)) for value in values]
        await asyncio.gather(*tasks)
        assert tracing.inject_context() is None

    asyncio.run(execute())
    records = spans(root, "rl.rollout.sample")
    assert len(records) == 2
    for record in records:
        index = int(attrs(record)["rl.sample.index"])
        assert carriers[index]["traceparent"].split("-")[1:3] == [record["traceId"], record["spanId"]]
        assert carriers[index]["X-SMG-Routing-Key"] == str(index)


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_generation_context_resets_after_failure(run, failure):
    args, root = run

    @hooks.trace_rollout_sample(args_arg="args", sample_arg="value")
    async def generate(state, args, value):
        assert tracing.inject_context()["traceparent"]
        value.weight_versions = ["v1"]
        raise failure("generation failed")

    async def execute():
        with pytest.raises(failure, match="generation failed"):
            await generate(None, args, sample())
        assert tracing.inject_context() is None

    asyncio.run(execute())
    (record,) = spans(root, "rl.rollout.sample")
    assert record["status"]["code"] == 2
    assert attrs(record)["rl.sample.status"] == ("cancelled" if failure is asyncio.CancelledError else "failed")
    assert "rl.model.version" not in attrs(record)
    assert attrs(record)["rl.model.versions"] == {"values": [{"stringValue": "v1"}]}


@pytest.mark.parametrize(
    "method,worker_method",
    [("async_train", "train"), ("train_hybrid", "train_hybrid"), ("train_fully_async", "train_async")],
)
def test_train_group_preserves_refs_and_forwards_explicit_headers(run, method, worker_method):
    from relax.distributed.ray.actor_group import RayTrainGroup

    args, root = run
    refs, calls = [object(), object()], []

    def submit(index, step, **kwargs):
        calls.append((step, kwargs))
        return refs[index]

    group = object.__new__(RayTrainGroup)
    group.args = args
    group._actor_handlers = [
        SimpleNamespace(**{worker_method: SimpleNamespace(remote=partial(submit, index))}) for index in range(2)
    ]
    headers = {"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"}
    call = getattr(group, method)
    assert call(3, trace_headers=headers) == refs
    assert calls == [(3, {"trace_headers": headers})] * 2
    assert call(4) == refs
    assert calls[-2:] == [(4, {})] * 2
    args.train_backend = "fsdp"
    assert call(5, trace_headers=headers) == refs
    assert calls[-2:] == [(5, {"trace_headers": headers})] * 2
    assert not spans(root)


@pytest.mark.parametrize("mode", ["colocate", "hybrid", "async", "error", "fsdp", "disabled", "warmup"])
def test_actor_component_owns_train_step_and_wait_boundary(run, monkeypatch, mode):
    from relax.components.actor import Actor
    from relax.distributed.ray.actor_group import RayTrainGroup

    args, root = run
    args.num_critic_only_steps = int(mode == "warmup")
    args.hybrid = mode == "hybrid"
    args.fully_async = mode in ("async", "error")
    args.train_backend = "fsdp" if mode == "fsdp" else "megatron"
    if mode == "disabled":
        monkeypatch.setenv("RL_LENS_ENABLED", "0")
    tracing.set_process_role("actor_service", group="actor")
    refs, calls, waited, checkpoints = [object()], [], [], []
    failure = ValueError("worker failed")

    def submit(method, step, **kwargs):
        calls.append((method, step, kwargs))
        return refs[0]

    group = object.__new__(RayTrainGroup)
    group.args = args
    group._actor_handlers = [
        SimpleNamespace(
            **{
                name: SimpleNamespace(remote=partial(submit, name))
                for name in ("train", "train_hybrid", "train_async")
            }
        )
    ]
    cls = next(cls for cls in Actor.func_or_class.__mro__ if "_execute_training" in cls.__dict__)
    component = object.__new__(cls)
    component.config, component.step, component.actor_model = args, 0, group
    component._maybe_save_model = lambda: checkpoints.append(tracing.current_stage())

    def wait(result):
        assert result == refs
        waited.append(result)
        assert not spans(root, "rl.actor.train_step")
        if mode == "error":
            raise failure

    monkeypatch.setattr("ray.get", wait)
    monkeypatch.setitem(cls._execute_training.__globals__, "complete_inference_step", lambda *args, **kwargs: None)
    component.rollout_manager = None
    component._managed_lora_publication = False
    component._recovery = SimpleNamespace(wait=wait, synchronize=lambda operation: (operation(), True)[1])
    with pytest.raises(ValueError) if mode == "error" else nullcontext():
        assert component._execute_training() is (mode != "warmup")
    records = spans(root, "rl.actor.train_step")
    if mode == "warmup":
        assert not calls and not waited and not records
        return
    expected_method = "train_hybrid" if mode == "hybrid" else "train_async" if args.fully_async else "train"
    assert calls[0][:2] == (expected_method, 0)
    assert len(waited) == 1
    assert checkpoints == ([None] if mode == "async" else [])
    if mode == "disabled":
        assert calls[0][2] == {} and not records
        return
    (record,) = records
    headers = calls[0][2]["trace_headers"]
    assert headers["traceparent"].split("-")[1:3] == [record["traceId"], record["spanId"]]
    assert attrs(record)["rl.process.role"] == "actor_service"
    assert "rl.backend.name" not in attrs(record)
    assert "rl.execution.side" not in attrs(record)
    assert attrs(record)["rl.step.id"] == "0"
    assert record.get("status", {}).get("code", 0) == (2 if mode == "error" else 0)
    assert tracing.current_stage() is None


@pytest.mark.parametrize("entry", ["background", "manual"])
@pytest.mark.parametrize("failure_at", [None, "train", "cleanup"])
def test_actor_step_covers_admitted_training_and_cleanup(run, monkeypatch, entry, failure_at):
    import threading

    from relax.components.actor import Actor

    args, root = run
    args.num_critic_only_steps = 0
    args.num_rollout = 1
    args.hybrid = args.fully_async = args.debug_train_only = False
    args.colocate = True
    args.train_backend = "fsdp"
    monkeypatch.setenv("RELAX_REPLAY_REFERENCES", "0")
    args.offload_rollout = False
    tracing.set_process_role("actor_service", group="actor")
    cls = next(cls for cls in Actor.func_or_class.__mro__ if "_execute_training" in cls.__dict__)
    component = object.__new__(cls)
    component.config, component.step = args, 0
    component._stop_event, component._lock = threading.Event(), threading.RLock()
    component._logger_instance = None
    component._peer_barrier = None
    component._pending_sft_clear = None
    refs, waits, cleared = [object()], [], []
    failure = ValueError("actor step failed")

    async def partitions():
        waits.append(tracing.current_stage())
        assert waits[-1].name == "rl.actor.step"
        return ["train_0"]

    async def clear_partition(partition_id):
        assert tracing.current_stage().name == "rl.actor.step"
        assert len(spans(root, "rl.actor.train_step")) == 1
        assert not spans(root, "rl.actor.step")
        if failure_at == "cleanup":
            raise failure
        cleared.append(partition_id)

    def submit(step, **kwargs):
        assert tracing.current_stage().name == "rl.actor.train_step"
        return refs

    def report_error(*args):
        assert tracing.current_stage() is None
        assert spans(root, "rl.actor.step")[0]["status"]["code"] == 2

    def wait(result, **kwargs):
        if result is refs and failure_at == "train":
            raise failure

    monkeypatch.setattr("relax.components.actor.time.sleep", lambda seconds: None)
    component.actor_model = SimpleNamespace(async_train=submit)
    component.data_system_client = SimpleNamespace(
        async_get_partition_list=partitions, async_clear_partition=clear_partition
    )
    component.healthy = SimpleNamespace(
        update_heartbeat=SimpleNamespace(remote=lambda *args: None),
        report_error=SimpleNamespace(remote=report_error),
    )
    monkeypatch.setattr("ray.get", wait)
    component._recovery = SimpleNamespace(wait=wait)
    if entry == "background":
        with pytest.raises(ValueError, match="actor step failed") if failure_at else nullcontext():
            component._run_training_step(0)
        assert not waits
        assert component.step == (0 if failure_at else 1)
    else:
        result = component.train(step=0)
        assert result["success"] is (failure_at is None)
        if failure_at:
            assert result["error"] == str(failure)

    (outer,) = spans(root, "rl.actor.step")
    (inner,) = spans(root, "rl.actor.train_step")
    assert inner["parentSpanId"] == outer["spanId"]
    assert inner["traceId"] == outer["traceId"]
    assert attrs(outer)["rl.step.id"] == "0"
    assert outer.get("status", {}).get("code", 0) == (2 if failure_at and entry == "background" else 0)
    assert cleared == ([] if failure_at else ["train_0"])
    assert tracing.current_stage() is None


@pytest.mark.parametrize("fails", [False, True])
def test_fsdp_training_accepts_headers_without_creating_rank_spans(run, fails):
    from relax.backends.fsdp.actor import FSDPTrainRayActor

    args, root = run
    args.loss_type, args.generation_task = "sft", "i2i"
    calls = []
    failure = ValueError("FSDP training failed")

    def train(step):
        calls.append(step)
        assert tracing.current_stage() is dispatch
        if fails:
            raise failure
        return "trained"

    worker = object.__new__(FSDPTrainRayActor)
    worker.args, worker.sft = args, SimpleNamespace(train=train)
    with tracing.stages.train_step("actor", step=3) as dispatch:
        for kwargs in ({}, {"trace_headers": dispatch.headers()}):
            if fails:
                with pytest.raises(ValueError) as raised:
                    worker.train(3, **kwargs)
                assert raised.value is failure
            else:
                assert worker.train(3, **kwargs) == "trained"
        assert tracing.current_stage() is dispatch
    assert not spans(root, "rl.actor.train_rank")
    assert calls == [3, 3]


@pytest.mark.parametrize("outcome", ["success", "error", "fire-and-forget"])
def test_critic_component_traces_only_awaited_training(run, monkeypatch, outcome):
    from unittest.mock import Mock

    from relax.components.critic import Critic
    from relax.distributed.ray.actor_group import RayTrainGroup

    args, root = run
    args.advantage_estimator = "grpo" if outcome == "fire-and-forget" else "ppo"
    args.num_rollout, args.num_critic_only_steps = 1, 0
    tracing.set_process_role("critic_service", group="critic")
    refs, calls = [object()], []

    def submit(step, **kwargs):
        calls.append((step, kwargs))
        return refs[0]

    group = object.__new__(RayTrainGroup)
    group.args = args
    group._actor_handlers = [SimpleNamespace(train=SimpleNamespace(remote=submit))]
    cls = next(cls for cls in Critic.func_or_class.__mro__ if "train" in cls.__dict__)
    component = object.__new__(cls)
    component.config, component.step, component.critic_model = args, 0, group
    component._wait_for_rollout_data, component.healthy = Mock(), Mock()

    def wait(result):
        assert result == refs
        if outcome == "error":
            raise ValueError("critic failed")

    get = Mock(side_effect=wait)
    monkeypatch.setattr("ray.get", get)
    with pytest.raises(ValueError, match="critic failed") if outcome == "error" else nullcontext():
        component.train()
    records = spans(root, "rl.critic.train_step")
    if outcome == "fire-and-forget":
        assert calls == [(0, {})] and not records
        get.assert_not_called()
    else:
        (record,) = records
        assert calls[0][1]["trace_headers"]["traceparent"].split("-")[1:3] == [record["traceId"], record["spanId"]]
        assert attrs(record)["rl.process.role"] == "critic_service"
        assert "rl.execution.side" not in attrs(record)
        assert record.get("status", {}).get("code", 0) == (2 if outcome == "error" else 0)
        component._wait_for_rollout_data.assert_called_once()
    assert component.step == (0 if outcome == "error" else 1)


@pytest.mark.parametrize(
    ("delegated", "collapse"),
    [(False, False), (True, False), (True, True)],
    ids=["direct", "nested-delegation", "collapsed-delegation"],
)
def test_rank_weight_sync_preserves_publication_and_independent_startup(run, delegated, collapse):
    from relax.utils.tracing import _train as train

    args, root = run
    operation = (
        partial(tracing.stages.weight_sync, collapse_same_name=True) if collapse else tracing.stages.weight_sync
    )
    trace_sync = tracing.traced(operation)

    @tracing.traced(tracing.stages.actor_publish_weights)
    def publish(worker):
        assert tracing.current_stage().name == "rl.actor.publish_weights"
        return worker._rank

    @trace_sync
    def update_weights_fully_async(worker, rollout_id, rollout_only=False):
        return publish(worker)

    @trace_sync
    def sync(worker):
        span = tracing.current_stage()
        if delegated:
            result = update_weights_fully_async(worker, 0, rollout_only=True)
        else:
            result = publish(worker)
        assert tracing.current_stage() is span
        assert span.span.is_recording()
        return result

    @train.trace_train_rank
    @tracing.trace_iteration
    def execute(worker, rollout_id):
        return sync(worker)

    worker = SimpleNamespace(args=args, role="actor", _rank=0, _world_size=2)
    tracing.set_process_attribute("rl.parallel.global.rank", worker._rank)
    tracing.set_process_attribute("rl.parallel.global.world_size", worker._world_size)
    assert sync(worker) == 0
    with tracing.stage("rl.actor.train_step", step=1) as dispatch:
        for rank in range(2):
            worker._rank = rank
            tracing.set_process_attribute("rl.parallel.global.rank", rank)
            assert execute(worker, 1, trace_headers=dispatch.headers()) == rank
    workers = {attrs(s)["rl.parallel.global.rank"]: s for s in spans(root, "rl.actor.train_rank")}
    syncs = spans(root, "rl.weight.sync")
    sync_by_id = {record["spanId"]: record for record in syncs}
    outer = [record for record in syncs if record.get("parentSpanId") not in sync_by_id]
    inner = [record for record in syncs if record.get("parentSpanId") in sync_by_id]
    assert len(outer) == 3
    assert len(inner) == (3 if delegated and not collapse else 0)
    for record in inner:
        assert record["traceId"] == sync_by_id[record["parentSpanId"]]["traceId"]
    standalone, first, second = outer
    assert all(attrs(s)["rl.level"] == "1" for s in outer)
    assert not standalone.get("parentSpanId")
    assert first["parentSpanId"] == workers["0"]["spanId"]
    assert second["parentSpanId"] == workers["1"]["spanId"]
    deliveries = spans(root, "rl.actor.publish_weights")
    assert len(deliveries) == 3
    for span, delivery in zip(outer, deliveries, strict=True):
        if inner:
            span = next(record for record in inner if record["parentSpanId"] == span["spanId"])
        assert attrs(delivery)["rl.level"] == "1"
        assert span["spanId"] == delivery["parentSpanId"]
        assert span["traceId"] == delivery["traceId"]
        assert int(delivery["endTimeUnixNano"]) <= int(span["endTimeUnixNano"])


def test_advantage_getters_work_without_an_observation_context(monkeypatch):
    import torch

    from relax.backends.megatron import cp_utils
    from relax.backends.megatron import tracing_utils as megatron_trace

    monkeypatch.setenv("RL_LENS_ENABLED", "false")
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_context_parallel_world_size=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setattr(cp_utils, "mpu", mpu)
    args = Namespace(qkv_format="thd")
    data = {
        "sample_export_ids": [23, 24],
        "total_lengths": [5, 5],
        "response_lengths": [3, 3],
        "loss_masks": [torch.tensor([1.0, 0.0, 2.0]), torch.zeros(3)],
        "advantages": [torch.tensor([2.0, float("nan"), 6.0]), torch.ones(3)],
    }
    expected = [
        {"export_id": "23", "token_count": 2, "mean": pytest.approx(14 / 3)},
        {"export_id": "24", "token_count": 0},
    ]
    assert advantage_trace._get_cpu_advantage_results(data, data) == expected
    read, size_bytes = megatron_trace.prepare_advantage_results(args, data, None)
    assert read() == expected
    # Account for the source and destination buffers of (token_count, mean) pairs.
    assert size_bytes == 2 * torch.empty((len(expected), 2), dtype=torch.float32).nbytes


@pytest.mark.parametrize("full_advantage", [False, True])
def test_advantage_getter_returns_each_cp_shard_with_padding(monkeypatch, full_advantage):
    import torch

    from relax.backends.megatron import cp_utils
    from relax.backends.megatron import tracing_utils as megatron_trace

    cp = {"rank": 0}
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_context_parallel_world_size=lambda: 2,
        get_context_parallel_rank=lambda: cp["rank"],
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setattr(cp_utils, "mpu", mpu)
    args = Namespace(qkv_format="thd")
    full = torch.arange(1.0, 8.0)
    rows = []
    for rank in (0, 1):
        cp["rank"] = rank
        local = full[:3] if rank == 0 else full[3:]
        read, _ = megatron_trace.prepare_advantage_results(
            args,
            {
                "sample_indices": [23],
                "total_lengths": [9],
                "response_lengths": [7],
                "loss_masks": [torch.ones(7)],
                "advantages": [full if full_advantage else local],
            },
            [16],
        )
        # The asynchronous reader must not consult live CP state after capture.
        cp["rank"] = -1
        rows.extend(read())
    assert rows == [
        {"sample_index": "23", "token_count": 3, "mean": 2.0},
        {"sample_index": "23", "token_count": 4, "mean": 5.5},
    ]


@pytest.fixture
def megatron_advantage(run, monkeypatch):
    import torch

    from relax.backends.megatron import cp_utils

    mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda **kwargs: True,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_world_size=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    loss = importlib.import_module("relax.backends.megatron.loss")
    monkeypatch.setattr(loss, "mpu", mpu)
    monkeypatch.setattr(cp_utils, "mpu", mpu)
    args, root = run
    vars(args).update(
        advantage_estimator="grpo",
        use_rollout_logprobs=False,
        qkv_format="thd",
        kl_coef=0.0,
        use_opd=False,
        normalize_advantages=False,
    )
    data = {
        "sample_indices": [23],
        "total_lengths": [5],
        "response_lengths": [3],
        "log_probs": [torch.zeros(3)],
        "rewards": [2.0],
        "loss_masks": [torch.ones(3)],
    }
    return args, root, loss, data


@pytest.mark.parametrize("outcome", ["success", "read_error", "discarded", "queue_full"])
def test_megatron_advantage_ends_after_results_without_waiting_for_rpc(megatron_advantage, monkeypatch, outcome):
    import threading

    import torch

    from relax.utils.tracing import _train as train

    args, root, loss, data = megatron_advantage
    queued = []

    def submit(function, *args, size_bytes, on_discard):
        if outcome == "queue_full":
            return False
        queued.append(on_discard if outcome == "discarded" else partial(function, *args))
        return True

    monkeypatch.setattr(advantage_trace, "_get_advantage_reader", lambda: SimpleNamespace(submit=submit))
    if outcome == "read_error":

        def fail_read():
            raise OSError("snapshot unreadable")

        monkeypatch.setattr(loss, "prepare_advantage_results", lambda *_: (fail_read, 8))

    @train.trace_train_rank
    def execute(owner, rollout_id):
        assert loss.compute_advantages_and_returns(args, data) is None

    with tracing.stages.train_step("actor", step=7) as parent:
        owner = SimpleNamespace(args=args, role="actor", _rank=0, _world_size=1)
        execute(owner, 7, trace_headers=parent.headers())
    torch.testing.assert_close(data["advantages"][0], torch.full((3,), 2.0))
    if outcome != "queue_full":
        assert not spans(root, "rl.advantage.compute")
        (finish,) = queued
        reader = threading.Thread(target=finish)
        reader.start()
        reader.join(timeout=3)
        assert not reader.is_alive()
    (record,) = spans(root, "rl.advantage.compute")
    (rank,) = spans(root, "rl.actor.train_rank")
    assert record["parentSpanId"] == rank["spanId"]
    assert attrs(record)["rl.step.id"] == "7"
    if outcome == "success":
        assert artifact(record, "rl.advantage.results") == [{"sample_index": "23", "token_count": 3, "mean": 2.0}]
    else:
        assert "rl.advantage.results" not in attrs(record)
        assert record.get("status", {}).get("code", 0) == 0
    assert int(record["endTimeUnixNano"]) <= int(rank["endTimeUnixNano"])


@pytest.mark.parametrize("mode", ["disabled", "failure", "pipeline_noop", "no_results", "prepare_error"])
def test_megatron_advantage_handles_paths_without_results(megatron_advantage, monkeypatch, mode):
    args, root, loss, data = megatron_advantage
    calls = []

    def prepare(*args):
        calls.append(True)
        if mode == "prepare_error":
            raise ValueError("invalid observation data")

    monkeypatch.setattr(loss, "prepare_advantage_results", prepare)
    if mode == "disabled":
        monkeypatch.setenv("RL_LENS_ENABLED", "false")
    elif mode == "pipeline_noop":
        monkeypatch.setattr(loss.mpu, "is_pipeline_last_stage", lambda **kwargs: False)
    elif mode == "failure":
        failure = ValueError("advantage computation failed")

        def fail(*args, **kwargs):
            raise failure

        monkeypatch.setattr(loss, "_compute_advantages_and_returns", fail)
        with pytest.raises(ValueError) as caught:
            loss.compute_advantages_and_returns(args, data)
        assert caught.value is failure
        (record,) = spans(root, "rl.advantage.compute")
        assert record["status"]["code"] == 2
    if mode != "failure":
        loss.compute_advantages_and_returns(args, data)
        records = spans(root, "rl.advantage.compute")
        if mode in {"no_results", "prepare_error"}:
            assert len(records) == 1
            assert "rl.advantage.results" not in attrs(records[0])
            assert records[0].get("status", {}).get("code", 0) == 0
        else:
            assert not records
    assert calls == ([True] if mode in {"no_results", "prepare_error"} else [])


def test_deferred_advantage_results_drain_before_process_exporter_shutdown(run):
    _, root = run
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from threading import Event
from relax.utils.agentic_obs.writers import BoundedWorker
from relax.utils.tracing import stages
from relax.utils.tracing.advantage import record_deferred_advantage_results

entered, release = Event(), Event()
original_close = BoundedWorker.close
def close(self, *args, **kwargs):
    release.set()
    return original_close(self, *args, **kwargs)
BoundedWorker.close = close
with stages.advantage_compute(end_on_exit=False) as span:
    span.freeze_end()
def read():
    entered.set()
    if not release.wait(10):
        raise TimeoutError("advantage reader did not begin shutdown")
    return [{"sample_index": "23", "token_count": 3, "mean": 2.0}]
record_deferred_advantage_results(span, lambda: (read, 8))
assert entered.wait(5)
assert not release.is_set()
""",
        ],
        check=True,
        timeout=15,
    )
    (record,) = spans(root, "rl.advantage.compute")
    assert artifact(record, "rl.advantage.results") == [{"sample_index": "23", "token_count": 3, "mean": 2.0}]


def test_async_training_starts_at_train_call_not_rpc_entry(run, monkeypatch, run_train):
    from relax.utils.tracing import _train as train

    args, root = run
    args.advantage_estimator = "grpo"
    clock = {"now": 100}
    monkeypatch.setattr(sdk_tracing.time, "time_ns", lambda: clock["now"])
    mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda **kw: True,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_rank=lambda: 0,
        get_data_parallel_rank=lambda **kw: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))

    @train.trace_train_rank
    def train_async(owner, rollout_id):
        clock["now"] = 500  # data preparation before entering actual train

        def train_body():
            clock["now"] = 600

        run_train(args, rollout_id, train_body)
        clock["now"] = 900  # checkpoint/export after train

    with tracing.stage("rl.actor.train_step", step=0) as dispatch:
        train_async(
            SimpleNamespace(args=args, role="actor", _rank=0, _world_size=1), 0, trace_headers=dispatch.headers()
        )
    (operation,) = spans(root, "rl.actor.train")
    assert int(operation["startTimeUnixNano"]) == 500
    assert int(operation["endTimeUnixNano"]) == 600
    (worker,) = spans(root, "rl.actor.train_rank")
    assert int(worker["endTimeUnixNano"]) == 900


def test_filter_excludes_result_serialization_time(run, monkeypatch):
    args, root = run
    clock = {"now": 100}
    monkeypatch.setattr(sdk_tracing.time, "time_ns", lambda: clock["now"])
    original = decorators._record_filter_results

    def record(*args):
        clock["now"] = 900
        return original(*args)

    monkeypatch.setattr(decorators, "_record_filter_results", record)

    @decorators.trace_filter_function
    def apply(args, values):
        clock["now"] = 200
        return True

    assert apply(args, [sample()]) is True
    (record,) = spans(root)
    assert int(record["endTimeUnixNano"]) == 200
    assert len(artifact(record, "rl.filter.results")) == 1


def test_reward_call_times_postprocessing_and_excludes_result_serialization(run, monkeypatch):
    args, root = run
    args.custom_rm_path = "custom.scorer"
    clock = {"now": 100}
    monkeypatch.setattr(sdk_tracing.time, "time_ns", lambda: clock["now"])
    original = decorators._record_reward_results

    def record(*args, **kwargs):
        clock["now"] = 900
        return original(*args, **kwargs)

    monkeypatch.setattr(decorators, "_record_reward_results", record)

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def one(args, value):
        clock["now"] = 200
        return 1.0

    @decorators.trace_reward(args_arg="args", sample_arg="values")
    async def batch(args, values):
        result = [await one(args, v) for v in values]
        clock["now"] = 400  # real batch work after individual scoring
        return result  # unchanged values still require the later boundary

    assert asyncio.run(batch(args, [sample()])) == [1.0]
    (record,) = spans(root, "rl.reward.score")
    assert int(record["endTimeUnixNano"]) == 400
    assert len(spans(root, "rl.reward.score")) == 1


@pytest.mark.parametrize("evaluation", [False, True])
def test_framework_rollout_owns_multiple_submissions(run, evaluation):
    import copy

    from relax.engine.rollout.base_types import call_rollout_fn
    from relax.utils.data.data import Dataset

    args, root = run
    path = root.parent / "questions.jsonl"
    path.write_text('{"text":"What is 2+2?"}\n{"text":"What is 3+3?"}\n')
    dataset = Dataset(str(path), None, None, None)
    values = [copy.deepcopy(s) for _ in range(2) for s in dataset.samples]
    for i, value in enumerate(values):
        value.index = i
        value.group_index = i % 2
        value.response = ("4", "6", "5", "7")[i]
        value.weight_versions = ["actor-7"]

    @hooks.trace_rollout_sample(args_arg="config", sample_arg="value")
    async def generate(state, config, value, *, evaluation=False):
        await asyncio.sleep(0)
        return value

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def score(args, value):
        return float(value.response in ("4", "6"))

    async def pipeline(value):
        await score(args, await generate(None, args, value, evaluation=evaluation))

    async def collect():
        for offset in range(0, 4, 2):
            tasks = [asyncio.create_task(pipeline(value)) for value in values[offset : offset + 2]]
            await asyncio.gather(*tasks)
        assert not spans(root, "rl.rollout.generate")
        return values

    with tracing.iteration_context(3), nullcontext() if evaluation else rollout_scope(args, 3):
        call_rollout_fn(lambda *a, **k: asyncio.run(collect()), args, 3, evaluation=evaluation)
    totals = spans(root, "rl.rollout.generate")
    details = spans(root, "rl.rollout.sample")
    assert sorted(attrs(s)["rl.group.index"] for s in details) == ["0", "0", "1", "1"]
    if evaluation:
        assert not totals
        assert all(not s.get("parentSpanId") for s in details)
    else:
        (batch,) = totals
        assert "rl.batch.size" not in attrs(batch)
        assert "rl.model.version" not in attrs(batch)
        assert attrs(batch)["rl.step.id"] == "3"
        assert attrs(batch)["rl.purpose"] == "training"
        assert all(s["parentSpanId"] == batch["spanId"] and s["traceId"] == batch["traceId"] for s in details)
        assert all(int(s["endTimeUnixNano"]) <= int(batch["endTimeUnixNano"]) for s in details)

    assert not spans(root, "rl.reward.batch")
    scores = spans(root, "rl.reward.score")
    assert len(scores) == 4
    expected_rewards = {_sample_data._export_id(value): float(value.response in ("4", "6")) for value in values}
    for score in scores:
        (row,) = artifact(score, "rl.reward.results")
        assert row["reward"] == row["score"] == expected_rewards[row["export_id"]]
        if evaluation:
            assert not score.get("parentSpanId")
            assert "rl.purpose" not in attrs(score)
        else:
            assert (score["traceId"], score["parentSpanId"]) == (batch["traceId"], batch["spanId"])
            assert attrs(score)["rl.purpose"] == "training"
        assert attrs(score)["rl.step.id"] == "3"
        assert not score.get("links")


@pytest.mark.parametrize("outcome", ["accepted", "rejected", "invalid_result"])
def test_custom_advantage_records_final_sample_results(run, outcome):
    from relax.agentic.pipeline import GroupExport, SampleExport, SessionExport
    from relax.agentic.pipeline.reward import RewardDomain
    from relax.utils.types import Sample

    args, root = run
    args.group_rm = False
    args.agentic_custom_advantage_path = None
    value = Sample(
        index=7,
        response_length=4,
        loss_mask=[1, 0, 1, 1],
        custom_advantage=[(0, 2), (2, 4)],
        sample_export_id=23,
    )
    group = GroupExport("g", (SessionExport((SampleExport("answer", value),)),))

    async def custom_advantage(payload):
        if outcome == "rejected":
            return None
        if outcome == "invalid_result":
            return [{"other": 1.0}]
        return [{"answer": [1.0, 3.0]}]

    reward = RewardDomain(args, "train", None)
    reward.custom_advantage_func = custom_advantage
    args.agentic_custom_advantage_path = "custom.module.advantage"
    with rollout_scope(args, 4):
        if outcome == "invalid_result":
            with pytest.raises(KeyError, match="answer"):
                asyncio.run(reward.apply_custom_advantage(group))
        else:
            assert asyncio.run(reward.apply_custom_advantage(group)) is (outcome == "accepted")
    (record,) = spans(root, "rl.advantage.compute")
    assert attrs(record)["rl.step.id"] == "4"
    assert attrs(record)["rl.advantage.estimator"] == args.agentic_custom_advantage_path
    assert attrs(record)["rl.purpose"] == "training"
    if outcome == "invalid_result":
        assert record["status"]["code"] == 2
        assert "rl.advantage.results" not in attrs(record)
    elif outcome == "rejected":
        assert artifact(record, "rl.advantage.results") == [{"export_id": "23", "sample_index": 7, "keep": False}]
    else:
        assert value.custom_advantage == [1.0, 1.0, 3.0, 3.0]
        assert artifact(record, "rl.advantage.results") == [
            {"export_id": "23", "sample_index": 7, "keep": True, "token_count": 3, "mean": pytest.approx(7 / 3)}
        ]


@pytest.mark.parametrize("agentic", [False, True], ids=["ordinary", "agentic-resume"])
def test_rollout_operations_keep_their_task_call_context(run, agentic):
    from relax.agentic.pipeline import GroupExport, SampleExport, SessionExport
    from relax.agentic.pipeline.reward import RewardDomain
    from relax.engine.filters.base_types import call_dynamic_filter
    from relax.engine.rollout.base_types import call_rollout_fn

    args, root = run
    args.use_agentic_rollout = agentic
    value = sample()
    value.response_length, value.custom_advantage, value.loss_mask = 1, 1.0, [1]
    group = GroupExport("g", (SessionExport((SampleExport("answer", value),)),))
    args.group_rm = False
    args.agentic_custom_advantage_path = None
    reward = RewardDomain(args, "train", None)
    reward.custom_advantage_func = lambda payload: [{"answer": 1.0}]

    @decorators.trace_filter_function
    def accept(args, values):
        return True

    @decorators.trace_transfer(samples_arg="samples", partition_arg="partition")
    async def ordinary_put(args, samples, count, partition):
        return "ack"

    @decorators.trace_transfer(samples_arg="batch_samples", partition_arg="partition_id")
    async def agentic_put(*, args, batch_samples, partition_id):
        return "ack"

    async def execute():
        started, resume = asyncio.Event(), asyncio.Event()

        async def work():
            started.set()
            await resume.wait()
            assert call_dynamic_filter(accept, args, [value]).keep
            if agentic:
                assert await reward.apply_custom_advantage(group)
            if agentic:
                assert await agentic_put(args=args, batch_samples=[[value]], partition_id=0) == "ack"
            else:
                assert await ordinary_put(args, [[value]], 1, 0) == "ack"

        if not agentic:
            resume.set()
            await work()
            return []
        with rollout_scope(args, 0):
            task = asyncio.create_task(work())
            await started.wait()
        with rollout_scope(args, 1):
            resume.set()
            await task

    if agentic:
        asyncio.run(execute())
    else:
        with rollout_scope(args, 1):
            call_rollout_fn(lambda *a, **kw: asyncio.run(execute()), args, 1, evaluation=False)
    roots = {attrs(s)["rl.step.id"]: s for s in spans(root, "rl.rollout.generate")}
    operations = [s for s in spans(root) if s["name"] != "rl.rollout.generate"]
    expected = {"rl.data.filter", "rl.data.transfer"}
    if agentic:
        expected.add("rl.advantage.compute")
    assert sorted(s["name"] for s in operations) == sorted(expected)
    for record in operations:
        name = record["name"]
        step = "0" if agentic else "1"
        assert (record["traceId"], record["parentSpanId"]) == (roots[step]["traceId"], roots[step]["spanId"])
        assert attrs(record)["rl.step.id"] == step
        if name not in ("rl.data.filter", "rl.data.transfer"):
            assert attrs(record)["rl.execution.side"] == "rollout"
        if name == "rl.advantage.compute":
            assert "rl.batch.id" not in attrs(record)
        if name == "rl.data.transfer":
            assert attrs(record)["rl.transfer.target.step_id"] == "0"
            assert "rl.execution.side" not in attrs(record)
            assert "rl.batch.id" not in attrs(record)


@pytest.mark.parametrize("store_prefix", ["", "ref_", "teacher_"], ids=["actor", "reference", "teacher"])
def test_megatron_log_probs_records_each_executing_rank(run, store_prefix):
    args, root = run
    owner = SimpleNamespace(args=args)

    @train_trace.trace_log_probs(prefix_arg="prefix")
    def megatron_forward(owner, data_iterator, num_microbatches, prefix=""):
        assert prefix == store_prefix
        return True

    with tracing.stage("forward.caller") as caller:
        positional = (store_prefix,) if store_prefix == "ref_" else ()
        keywords = {"prefix": store_prefix} if store_prefix == "teacher_" else {}
        assert megatron_forward(
            owner, [SimpleNamespace(rollout_data={"sample_indices": [0]})], 1, *positional, **keywords
        )
    role = {"ref_": "reference", "teacher_": "teacher"}.get(store_prefix, "actor")
    (training,) = spans(root, f"rl.{role}.log_probs")
    assert "rl.forward.purpose" not in attrs(training)
    assert "rl.forward.output" not in attrs(training)
    assert "rl.model.name" not in attrs(training)
    assert training["parentSpanId"] == caller.context()["span_id"]
    assert training["traceId"] == caller.context()["trace_id"]
    assert attrs(training)["rl.timing.scope"] == "operation"
    assert "rl.execution.side" not in attrs(training)
    assert "rl.batch.id" not in attrs(training)
    assert "rl.partition.dp_rank" not in attrs(training)
    assert "rl.batch.size" not in attrs(training)
    assert "rl.forward.results" not in attrs(training)


def test_resident_filter_keeps_task_context_and_nested_parent(run):
    from relax.engine.filters.base_types import call_dynamic_filter

    args, root = run

    @decorators.trace_filter_function
    def accept(args, values):
        return True

    # Agentic binds args after wrapping the loaded filter.
    def group_filter(values):
        return accept(args, values)

    async def execute():
        released = asyncio.Event()

        async def later():
            await released.wait()
            with tracing.stage("custom.prepare", step=7):
                call_dynamic_filter(group_filter, [sample()])
            call_dynamic_filter(group_filter, [sample()])

        with tracing.iteration_context(2), rollout_scope(args, 2):
            task = asyncio.create_task(later())
        released.set()
        await task

    asyncio.run(execute())
    nested, standalone = spans(root, "rl.data.filter")
    (nested_root,) = spans(root, "custom.prepare")
    assert (nested["traceId"], nested["parentSpanId"]) == (nested_root["traceId"], nested_root["spanId"])
    (original,) = spans(root, "rl.rollout.generate")
    assert (standalone["traceId"], standalone["parentSpanId"]) == (original["traceId"], original["spanId"])
    assert attrs(nested)["rl.step.id"] == "7"
    assert attrs(standalone)["rl.step.id"] == "2"
    assert all(attrs(span)["rl.filter.name"] == args.dynamic_sampling_filter_path for span in (nested, standalone))


def test_agentic_resident_scoring_keeps_its_task_parent(run, monkeypatch):
    from relax.agentic.pipeline.reward import RewardDomain
    from relax.engine import rewards

    args, root = run
    args.use_agentic_rollout = True
    args.group_rm = False
    args.agentic_custom_advantage_path = None
    domain = RewardDomain(args, "train", None)
    values = [sample() for _ in range(3)]
    for value in values:
        value.reward = None

    async def execute():
        started, resume = asyncio.Event(), asyncio.Event()

        async def score(args, value, **kwargs):
            if value is values[0]:
                started.set()
                await resume.wait()
            return 1.0

        async def score_batch(args, samples, **kwargs):
            return await asyncio.gather(*(score(args, value, **kwargs) for value in samples))

        monkeypatch.setattr(
            rewards, "_get_reward_executor", lambda args: SimpleNamespace(execute=score, execute_batch=score_batch)
        )

        async def score_exports():
            await domain._score_sample(values[0])
            await domain.score_group(SimpleNamespace(samples=values[1:]))

        with rollout_scope(args, 0):
            task = asyncio.create_task(score_exports())
            await asyncio.wait_for(started.wait(), timeout=5)
        with rollout_scope(args, 1):
            resume.set()
            await asyncio.wait_for(task, timeout=5)
            await domain._score_sample(values[0])  # An export with an existing reward skips the scorer.

    asyncio.run(execute())
    assert [value.reward for value in values] == [1.0, 1.0, 1.0]
    roots = {attrs(s)["rl.step.id"]: s for s in spans(root, "rl.rollout.generate")}
    scores = spans(root, "rl.reward.score")
    assert len(scores) == 2
    assert sorted(len(artifact(score, "rl.reward.results")) for score in scores) == [1, 2]
    assert not spans(root, "rl.reward.batch")
    for score in scores:
        assert attrs(score)["rl.step.id"] == "0"
        assert (score["traceId"], score["parentSpanId"]) == (roots["0"]["traceId"], roots["0"]["spanId"])


@pytest.mark.asyncio
async def test_chat_api_owns_request_traces_and_indexes_them_on_the_agent_run(run, monkeypatch):
    from unittest.mock import AsyncMock

    import httpx
    from ray import serve

    from relax.agentic.pipeline import SessionSpec
    from relax.agentic.session.service import AgenticChatAPIService, AgenticSessionShard, _SessionRecord, app
    from relax.utils.tracing.agentic import SessionTrace

    args, root = run
    args.agent_command = "agent"
    group = SimpleNamespace(group_id="group", rollout_mode="train", result_cells={})
    shard = object.__new__(AgenticSessionShard.__ray_metadata__.modified_class)
    shard._session_records = {}
    shard._chat = AsyncMock(return_value={"error": {"message": "request rejected"}})
    with rollout_scope(args, 0):
        for sid in ("A", "B"):
            spec = SessionSpec(session_id=sid, trace_headers=tracing.current_headers())
            trace = SessionTrace(args, group=group, spec=spec)
            trace.start()
            shard._session_records[sid] = _SessionRecord(group, sid, {}, None, trace=trace)

    service = SimpleNamespace(
        _session_shards={
            "A": SimpleNamespace(chat=SimpleNamespace(remote=shard.chat)),
            "B": SimpleNamespace(chat=SimpleNamespace(remote=shard.chat)),
        }
    )
    for name in ("_handle_generation_request", "_shard_handle", "_complete_generation"):
        setattr(service, name, getattr(AgenticChatAPIService.func_or_class, name).__get__(service))
    monkeypatch.setattr(serve, "get_replica_context", lambda: SimpleNamespace(servable_object=service))
    upstream = "f" * 32
    messages = {"messages": [{"role": "user", "content": "hi"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        with tracing.stage("unrelated.local.span"):
            for sid, path, payload, traceparent in [
                ("A", "chat/completions", messages, f"00-{upstream}-1111111111111111-01"),
                ("B", "responses", {"input": "hi", "stream": True}, None),
                ("A", "messages", {**messages, "max_tokens": 8}, "invalid"),
                ("A", "chat/completions", messages, f"00-{upstream}-2222222222222222-00"),
            ]:
                headers = {"authorization": f"Bearer {sid}", "x-extra": "not-forwarded"}
                if traceparent:
                    headers.update(traceparent=traceparent, tracestate="vendor=local")
                response = await client.post(f"/v1/{path}", json=payload, headers=headers)
                assert "request rejected" in response.text
            rejected = await client.post("/v1/chat/completions", content=b"{")
            assert rejected.status_code == 400

    for session in shard._session_records.values():
        session.trace.finish(success=False)

    chats = {s["spanId"]: s for s in spans(root, "relax.agentic_chatapi")}
    assert len(chats) == shard._chat.await_count == 4
    requests = []
    for call in shard._chat.await_args_list:
        headers = call.kwargs["trace_headers"]
        assert headers.keys() <= {"traceparent", "tracestate"}
        _, trace_id, span_id, _ = headers["traceparent"].split("-")
        chat = chats[span_id]
        assert chat["traceId"] == trace_id
        assert headers.get("tracestate") == ("vendor=local" if trace_id == upstream else None)
        assert chat["status"]["code"] == 2
        requests.append(chat)

    first, missing, invalid, repeated = requests
    assert (first["traceId"], first["parentSpanId"]) == (upstream, "1" * 16)
    assert (repeated["traceId"], repeated["parentSpanId"]) == (upstream, "2" * 16)
    assert not missing.get("parentSpanId") and not invalid.get("parentSpanId")
    assert len({missing["traceId"], invalid["traceId"], upstream}) == 3
    (batch,) = spans(root, "rl.rollout.generate")
    samples = {attrs(s)["rl.session.id"]: s for s in spans(root, "rl.rollout.sample")}
    agents = {attrs(s)["rl.session.id"]: s for s in spans(root, "rl.agent.run")}
    for sid, expected in [("A", [upstream, invalid["traceId"]]), ("B", [missing["traceId"]])]:
        assert samples[sid]["parentSpanId"] == batch["spanId"]
        assert agents[sid]["parentSpanId"] == samples[sid]["spanId"]
        assert agents[sid]["traceId"] not in expected
        assert attrs(agents[sid])["rl.agent_trace_ids"] == {"values": [{"stringValue": value} for value in expected]}


@pytest.mark.parametrize("batch_parent", [False, True])
def test_prefetched_agent_keeps_first_parent_when_consumed_later(run, batch_parent):
    from relax.agentic.pipeline import SessionSpec
    from relax.utils.tracing.agentic import SessionTrace

    args, root = run
    args.agent_command = "agent.py"
    args.use_agentic_rollout = True
    with rollout_scope(args, 0) if batch_parent else tracing.stage("custom.prepare", step=0):
        session = SimpleNamespace(
            session_id="prefetched",
            session_sampling_params={},
            observation=SessionObservation(),
            forest=None,
            group=SimpleNamespace(group_id="g", result_cells={}, rollout_mode="train"),
        )
        origin_carrier = tracing.current_headers()
    agent = SessionTrace(
        args, group=session.group, spec=SessionSpec(session_id=session.session_id, trace_headers=origin_carrier)
    )
    agent.start()
    agent.record_config(input_payload={}, sampling_params=session.session_sampling_params)
    with rollout_scope(args, 1) if batch_parent else tracing.stage("custom.prepare", step=1):
        agent.record_step(1)
        agent.record_step(2)
        agent.finish(success=True, observation=session.observation)
    parent_name = "rl.rollout.generate" if batch_parent else "custom.prepare"
    roots = {attrs(s)["rl.step.id"]: s for s in spans(root, parent_name)}
    (detail,) = spans(root, "rl.rollout.sample")
    assert detail["parentSpanId"] == roots["0"]["spanId"]
    assert attrs(detail)["rl.sample.generate.type"] == "agentic"
    assert not detail.get("links")
    assert "rl.batch.id" not in attrs(detail)
    assert "rl.sample.memberships" not in attrs(detail)
    assert attrs(detail)["rl.step.id"] == "1"


def test_service_init_records_constructor_outcome_and_process_identity(run):
    args, root = run
    program = """
import asyncio, inspect, os, sys
from types import SimpleNamespace
from fastapi import FastAPI
from ray import serve
from relax.components.base import Base
from relax.utils.tracing import stage

serve.get_replica_context = lambda: SimpleNamespace(app_name="actor")

class Replica(Base):
    def __init__(self):
        super().__init__()
        if sys.argv[1] == "kill":
            os._exit(9)

class FailingReplica(Base):
    async def __init__(self):
        await asyncio.sleep(0)
        raise RuntimeError("constructor failed")

ingress = serve.ingress(FastAPI())(FailingReplica if sys.argv[1] == "raise" else Replica)
assert inspect.iscoroutinefunction(ingress.__init__)
asyncio.run(ingress.__init__(ingress.__new__(ingress)))
with stage("replica.after_init"):
    pass
"""
    for mode, code in (("kill", 9), ("raise", 1), ("ready", 0)):
        result = subprocess.run([sys.executable, "-c", program, mode], capture_output=True, timeout=30)
        assert result.returncode == code, result.stderr
    records = spans(root)
    inits = [s for s in records if s["name"] == "service.init.actor"]
    assert len(inits) == len({s["traceId"] for s in inits}) == 2
    assert {s.get("status", {}).get("code", 0) for s in inits} == {0, 2}
    assert all(not s.get("parentSpanId") and not s.get("links") for s in inits)
    assert all(attrs(s)["rl.level"] == "1" for s in inits)
    assert all("rl.step.id" not in attrs(s) for s in inits)
    (after_init,) = [s for s in records if s["name"] == "replica.after_init"]
    for record in [*inits, after_init]:
        assert attrs(record)["rl.process.role"] == "actor_service"
        assert attrs(record)["rl.process.group"] == "actor"


def test_native_megatron_step_inherits_rank_local_training_window(run, monkeypatch, run_train):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from relax.backends.megatron import telemetry
    from relax.utils.tracing import _train as train

    args, root = run
    args.advantage_estimator = "grpo"
    mpu = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda **kwargs: True,
        get_data_parallel_rank=lambda **kwargs: 0,
        get_context_parallel_rank=lambda: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("native-test")
    # Exercise the production hook with a real independent SDK provider, without installing Megatron/Lens.
    monkeypatch.setattr(telemetry, "_handle", SimpleNamespace(is_exporting=True))
    monkeypatch.setattr(telemetry, "span", lambda group, name, **attrs: tracer.start_as_current_span(name))
    previous = trace.get_current_span()

    @train_trace.trace_log_probs(prefix_arg="store_prefix")
    def forward(owner, data_iterator, num_microbatches, store_prefix=""):
        with tracer.start_as_current_span("megatron.microbatch.forward"):
            pass

    @train.trace_train_rank
    def execute(owner, rollout_id):
        forward(owner, [SimpleNamespace(rollout_data={"sample_indices": [23]})], 1, store_prefix="ref_")
        with tracer.start_as_current_span("between_phases"):
            pass

        def train_body():
            with telemetry.observe_step(rollout_id, 0, "actor"):
                with tracer.start_as_current_span("megatron.microbatch.backward"):
                    raise RuntimeError("failed backward")

        run_train(args, rollout_id, train_body)

    with tracing.stage("rl.actor.train_step") as dispatch:
        owner = SimpleNamespace(args=args, role="actor", _rank=0, _world_size=1)
        with pytest.raises(RuntimeError, match="failed backward"):
            execute(owner, 2, trace_headers=dispatch.headers())

    (rank,) = spans(root, "rl.actor.train_rank")
    (operation,) = spans(root, "rl.actor.train")
    native = {s.name: s for s in exporter.get_finished_spans()}
    step = native["relax.train.step"]
    assert attrs(operation)["rl.level"] == "1"
    assert attrs(rank)["rl.level"] == "1"
    assert operation["parentSpanId"] == rank["spanId"]
    assert operation["traceId"] == f"{step.context.trace_id:032x}"
    assert operation["spanId"] == f"{step.parent.span_id:016x}"
    assert native["megatron.microbatch.backward"].parent == step.context
    (reference,) = spans(root, "rl.reference.log_probs")
    assert attrs(reference)["rl.level"] == "1"
    assert attrs(reference)["rl.timing.scope"] == "operation"
    assert "rl.execution.side" not in attrs(reference)
    assert "rl.batch.id" not in attrs(reference)
    assert "rl.partition.dp_rank" not in attrs(reference)
    assert "rl.batch.size" not in attrs(reference)
    assert "rl.forward.results" not in attrs(reference)
    for child, parent in ((native["megatron.microbatch.forward"], reference), (native["between_phases"], rank)):
        assert child.parent is not None
        assert f"{child.context.trace_id:032x}" == parent["traceId"]
        assert f"{child.parent.span_id:016x}" == parent["spanId"]
    assert trace.get_current_span() is previous
    with telemetry.observe_step(3, 0, "actor"):
        pass
    expected_parent = previous.get_span_context() if previous.get_span_context().is_valid else None
    assert exporter.get_finished_spans()[-1].parent == expected_parent
    provider.shutdown()


@pytest.mark.parametrize(
    ("module", "missing"),
    [
        ("nemo.lens", "nemo"),
        ("nemo.lens", "nemo.lens"),
        ("nemo.lens", "internal_dependency"),
        ("megatron.core.telemetry.span_groups", "megatron.core.telemetry"),
        ("megatron.core.telemetry.span_groups", "megatron.core.telemetry.span_groups"),
        ("megatron.core.telemetry.span_groups", "MegatronSpanGroup"),
        ("megatron.core.telemetry.span_groups", "internal_dependency"),
    ],
)
def test_native_megatron_skips_only_missing_telemetry_interfaces(monkeypatch, module, missing):
    import builtins

    from relax.backends.megatron import telemetry

    monkeypatch.setenv("NEMO_LENS_ENABLED", "1")
    monkeypatch.setattr(telemetry, "_handle", None)
    monkeypatch.setitem(sys.modules, "nemo.lens", SimpleNamespace(NemoLensConfig=object, setup_telemetry=object))
    original_import = builtins.__import__

    def import_without_interface(name, *args, **kwargs):
        if name == module:
            if missing == "MegatronSpanGroup":
                return ModuleType(name)
            raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_interface)
    if missing == "internal_dependency":
        with pytest.raises(ModuleNotFoundError) as error:
            telemetry.initialize(Namespace())
        assert error.value.name == missing
    else:
        telemetry.initialize(Namespace())
        assert telemetry._handle is None
        with telemetry.observe_step(0, 0, "actor") as span:
            assert span is None


@pytest.mark.parametrize("relax_enabled", [True, False])
def test_native_megatron_resource_records_parallel_topology(run, monkeypatch, relax_enabled):
    from relax.backends.megatron import telemetry

    args, _ = run
    args.rank, args.world_size = 3, 4
    args.tensor_model_parallel_size = args.pipeline_model_parallel_size = 1
    args.context_parallel_size = args.expert_model_parallel_size = 1
    monkeypatch.setenv("NEMO_LENS_ENABLED", "1")
    monkeypatch.setenv("RL_LENS_ENABLED", str(relax_enabled).lower())
    tracing.set_process_role("actor_rank", group="actor")
    tracing.set_process_attribute("rl.parallel.global.rank", 3)
    tracing.set_process_attribute("rl.parallel.global.world_size", 4)
    tracing.set_process_attribute("rl.backend.name", "megatron")
    captured = {}
    lens_config = SimpleNamespace(run_id="explicit-lens-id", exporter="console", span_groups="step")

    def setup(config, **kwargs):
        assert config is lens_config
        captured.update(kwargs)
        return SimpleNamespace(is_exporting=False, shutdown=lambda: None)

    monkeypatch.setitem(sys.modules, "megatron.core.telemetry.span_groups", SimpleNamespace(MegatronSpanGroup=object))
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(global_vars=SimpleNamespace()))
    monkeypatch.setitem(
        sys.modules,
        "nemo.lens",
        SimpleNamespace(NemoLensConfig=SimpleNamespace(from_env=lambda **kwargs: lens_config), setup_telemetry=setup),
    )
    monkeypatch.setattr(telemetry, "atexit", SimpleNamespace(register=lambda callback: None))
    monkeypatch.setattr(telemetry, "_handle", None)
    telemetry.initialize(args)

    resource = captured["resource_attributes"]
    assert (captured["rank"], captured["world_size"]) == (3, 4)
    expected = {
        "relax.run.id": "explicit-lens-id",
        "dl.tensor_parallel.size": 1,
        "dl.pipeline_parallel.size": 1,
        "dl.context_parallel.size": 1,
        "dl.expert_parallel.size": 1,
    }
    if relax_enabled:
        expected.update({"rl.run.id": tracing.run_id(), "rl.process.role": "actor_rank", "rl.process.group": "actor"})
        expected.update(
            {"rl.parallel.global.rank": 3, "rl.parallel.global.world_size": 4, "rl.backend.name": "megatron"}
        )
    assert resource == expected


def test_installed_sdk_and_relax_share_context_and_implicit_parentage(run):
    args, root = run
    tracer = RLTracer()
    with iteration_context(7), tracer.rollout_generate() as outer:
        assert tracing.current_stage() is outer
        with tracing.stages.actor_train(algorithm="grpo") as child:
            assert current_stage() is child
            assert tracing.iteration_attributes()["rl.step.id"] == 7
        assert current_stage() is outer
    assert current_stage() is None
    records = spans(root)
    assert len({span["traceId"] for span in records}) == 1
    assert (
        next(row for row in records if row["name"] == "rl.actor.train")["parentSpanId"] == outer.context()["span_id"]
    )


@pytest.mark.parametrize("exporting", [True, False])
def test_native_megatron_levels_are_defaults_on_the_exporting_provider(run, monkeypatch, exporting):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from relax.backends.megatron import telemetry

    args, _ = run
    args.rank, args.world_size = 0, 1
    args.tensor_model_parallel_size = args.pipeline_model_parallel_size = 1
    args.context_parallel_size = args.expert_model_parallel_size = 1
    monkeypatch.setenv("NEMO_LENS_ENABLED", "1")
    monkeypatch.setattr(telemetry, "_handle", None)
    monkeypatch.setattr(telemetry, "atexit", SimpleNamespace(register=lambda callback: None))
    provider = TracerProvider(shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: provider)
    config = SimpleNamespace(run_id="native-levels", exporter="otlp", span_groups="per_step,microbatch")
    setups = []

    def setup(*args, **kwargs):
        setups.append(kwargs)
        return SimpleNamespace(is_exporting=exporting, shutdown=provider.shutdown)

    monkeypatch.setitem(sys.modules, "megatron.core.telemetry.span_groups", SimpleNamespace(MegatronSpanGroup=object))
    monkeypatch.setitem(sys.modules, "megatron.training", SimpleNamespace(global_vars=SimpleNamespace()))
    monkeypatch.setitem(
        sys.modules,
        "nemo.lens",
        SimpleNamespace(NemoLensConfig=SimpleNamespace(from_env=lambda **kwargs: config), setup_telemetry=setup),
    )
    try:
        telemetry.initialize(args)
        telemetry.initialize(args)
        assert len(setups) == 1
        tracer = provider.get_tracer("nemo.lens")
        with tracer.start_as_current_span("parent", attributes={"rl.level": 1}):
            with tracer.start_as_current_span("child"):
                pass
            with tracer.start_as_current_span("explicit", attributes={"rl.level": 3}):
                pass
        exported = {span.name: span for span in exporter.get_finished_spans()}
        assert exported["parent"].attributes["rl.level"] == 1
        assert exported["explicit"].attributes["rl.level"] == 3
        if exporting:
            assert exported["child"].attributes["rl.level"] == 2
        else:
            assert "rl.level" not in exported["child"].attributes
        assert exported["child"].parent == exported["parent"].context
    finally:
        provider.shutdown()
