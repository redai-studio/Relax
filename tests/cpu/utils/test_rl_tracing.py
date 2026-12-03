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
from types import SimpleNamespace

import pytest
from rl_lens import RLTracer, current_stage, iteration_context
from rl_lens import tracing as sdk_tracing

from relax.utils import rl_advantage_trace as advantage_trace
from relax.utils import rl_decorators as decorators
from relax.utils import rl_trace_hooks as hooks
from relax.utils import rl_tracing as tracing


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
    return {entry["key"]: next(iter(entry["value"].values())) for entry in span.get("attributes", [])}


def artifact(span, key):
    assert key + "_ref" not in attrs(span)
    return json.loads(attrs(span)[key])


def sample():
    return SimpleNamespace(metadata={}, sample_export_id=-1)


def test_otlp_roots_links_resources_and_full_inline_data(run, monkeypatch):
    args, root = run
    monkeypatch.setenv("OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT", "32")
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT", "32")
    with tracing.stage(args, "rl.rollout.generate", step=0) as generation:
        with tracing.stage(
            args, "rl.reward.score", step=0, parent=None, links=[generation.context(), generation.context()]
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
        assert attrs(record)["rl.run.id"] == tracing.run_id(args)
        assert attrs(record)["rl.step.id"] == "0"
    reward = next(s for s in records if s["name"] == "rl.reward.score")
    assert len(reward["links"]) == 1
    assert artifact(reward, "rl.reward.results") == {"content": "全量" * 100000}
    assert not (root / "artifacts").exists()


def test_stage_level_is_explicit_and_does_not_inherit_from_parent(run):
    from relax.utils import rl_service_trace as lifecycle

    args, root = run
    with tracing.stage(args, "level_one", level=1, attributes={"custom": "kept"}) as parent:
        assert parent.span.attributes["rl.level"] == 1
        with tracing.stage(args, "level_two", parent=parent):
            pass
        with tracing.stage(args, "level_three", level=3, parent=parent):
            pass
        with tracing.stages.data_filter(parent=parent):
            pass
        with tracing.stage(args, "attribute_level", attributes={"rl.level": 3}):
            pass
        with tracing.stage(args, "parameter_level", level=1, attributes={"rl.level": 3}):
            pass
        with lifecycle.operation(args, "rl.service.prepare", role="actor", attributes={"rl.level": 3}):
            pass
    records = {s["name"]: s for s in spans(root)}
    assert attrs(records["level_one"])["rl.level"] == "1"
    assert attrs(records["level_one"])["custom"] == "kept"
    for name, level in (("level_two", 2), ("level_three", 3), ("rl.data.filter", 1)):
        assert attrs(records[name])["rl.level"] == str(level)
        assert records[name]["parentSpanId"] == records["level_one"]["spanId"]
    assert attrs(records["attribute_level"])["rl.level"] == "3"
    assert attrs(records["parameter_level"])["rl.level"] == "1"
    assert attrs(records["rl.service.prepare"])["rl.level"] == "3"


def test_error_preserves_exception_and_marks_span(run):
    args, root = run
    original = ValueError("actual failure")
    with pytest.raises(ValueError) as error, tracing.stage(args, "rl.actor.train"):
        raise original
    assert error.value is original
    record = spans(root)[0]
    assert record["status"] == {"message": "ValueError: actual failure", "code": 2}


def test_stage_scope_starts_on_entry_and_supports_reusable_decorators(run):
    args, root = run
    scope = tracing.stage(args, "rl.actor.train")
    assert not spans(root)
    with tracing.iteration_context(4), scope:
        assert tracing.current_stage().span.attributes["rl.step.id"] == 4

    @tracing.stage(args, "rl.critic.train")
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
        with tracing.stage(args, "rl.actor.train_step") as dispatch:
            for _ in range(2):
                random.seed(42)
                initial = random.getstate()
                with tracing.stage(args, "rl.rollout.generate", parent=None) as root:
                    roots.append(root.span.get_span_context().trace_id)
                with tracing.stage(args, "rl.actor.train_rank", parent=dispatch) as child:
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

    @hooks.trace_iteration
    async def eval_rollout(args, rollout_id):
        return await reward(args, sample())

    @hooks.trace_iteration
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

    @hooks.trace_generation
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
    assert not reward_span.get("links")


def test_generation_batch_records_128_inputs_without_waiting_for_rewards(run):
    args, root = run

    async def execute():
        release_reward = asyncio.Event()
        all_generated = asyncio.Event()
        generated = 0

        @hooks.trace_generation
        async def generate(state, args, value):
            nonlocal generated
            value.weight_versions = ["snapshot-1"]
            generated += 1
            if generated == 128:
                all_generated.set()
            return value

        @decorators.trace_reward(args_arg="args", sample_arg="value")
        async def reward(args, value):
            await release_reward.wait()
            return 0.0

        async def pipeline(value):
            value = await generate(None, args, value)
            return await reward(args, value)

        with tracing.iteration_context(0), hooks.generation_batch(args):
            tasks = []
            for _ in range(128):
                value = sample()
                tasks.append(hooks.track_generation_task(asyncio.create_task(pipeline(value)), [value]))
        await all_generated.wait()
        samples = spans(root, "rl.rollout.sample")
        assert len(samples) == 128
        assert all(attrs(item)["rl.model.version"] == "snapshot-1" for item in samples)
        assert not spans(root, "rl.rollout.generate")
        assert not any(task.done() for task in tasks)
        release_reward.set()
        assert await asyncio.gather(*tasks) == [0.0] * 128

    asyncio.run(execute())
    records = spans(root)
    assert len(records) == 256
    rewards = spans(root, "rl.reward.score")
    samples = spans(root, "rl.rollout.sample")
    assert all(not item.get("parentSpanId") for item in samples)
    assert not spans(root, "rl.reward.batch")
    assert all(not item.get("parentSpanId") and not item.get("links") for item in rewards)


@pytest.mark.parametrize("failure", ["before_dispatch", "during_generation", "during_reward", "cancel_before_start"])
def test_generation_batch_failure_keeps_running_siblings_and_native_end(run, failure):
    args, root = run
    original = ValueError(failure)

    async def execute():
        release = asyncio.Event()
        started = asyncio.Event()
        values = [sample(), sample()]
        children = []

        @hooks.trace_generation
        async def generate(state, args, value):
            if value is values[0]:
                if failure == "during_generation":
                    raise original
            else:
                started.set()
                await release.wait()
            return value

        async def pipeline(value):
            result = await generate(None, args, value)
            if value is values[0] and failure == "during_reward":
                raise original
            return result

        async def group():
            if failure == "before_dispatch":
                raise original
            for value in values:
                children.append(hooks.track_generation_task(asyncio.create_task(pipeline(value)), [value]))
            return await asyncio.gather(*children)

        with hooks.generation_batch(args):
            task = hooks.track_generation_task(asyncio.create_task(group()), values)
        if failure == "cancel_before_start":
            task.cancel()
        with pytest.raises(asyncio.CancelledError if failure == "cancel_before_start" else ValueError):
            await task
        if children:
            await started.wait()
            assert len(spans(root, "rl.rollout.sample")) == 1, "A failed group must not end a still-generating sibling"
            release.set()
            await asyncio.gather(*children, return_exceptions=True)
        await asyncio.sleep(0)

    asyncio.run(execute())
    assert not spans(root, "rl.rollout.generate")
    records = spans(root, "rl.rollout.sample")
    assert len(records) == 2
    assert sum(item.get("status", {}).get("code", 0) == 2 for item in records) == (
        0 if failure == "during_reward" else 2 if failure in ("before_dispatch", "cancel_before_start") else 1
    )


def test_generation_batches_keep_topups_eval_and_cached_members_distinct(run):
    args, root = run
    cached = sample()
    cached.status = SimpleNamespace(name="COMPLETED")
    cached.metadata["_rl_source"] = {"original": True}

    @hooks.trace_generation
    async def generate(state, args, value):
        await asyncio.sleep(0)
        value.weight_versions = ["snapshot-1"]
        return value

    async def pipeline(value):
        if value is cached:
            return value
        return await generate(None, args, value)

    @hooks.trace_generation_window
    async def evaluate(args):
        tasks = []
        for _ in range(3):
            value = sample()
            tasks.append(hooks.track_generation_task(asyncio.create_task(pipeline(value)), [value]))
        return await asyncio.gather(*tasks)

    async def execute():
        tasks = []
        with tracing.iteration_context(4):
            # Two real admissions in one iteration, plus a cached-only batch.
            for size in [2, 1, 0]:
                with hooks.generation_batch(args):
                    for value in [cached] + [sample() for _ in range(size)]:
                        tasks.append(hooks.track_generation_task(asyncio.create_task(pipeline(value)), [value]))
            tasks.append(asyncio.create_task(evaluate(args)))
        await asyncio.gather(*tasks)

    asyncio.run(execute())
    assert not spans(root, "rl.rollout.generate")
    assert len(spans(root, "rl.rollout.sample")) == 6
    assert cached.metadata["_rl_source"] == {"original": True}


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

    with tracing.stage(args, "rl.rollout.generate", attributes={"rl.purpose": "evaluation"}) as generation:
        hooks._publish_source(values, generation)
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
    assert [r["value"] for r in results] == [0.0, 1.0]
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
        assert all("value" not in row for row in rows)
        assert all("score" not in row for row in rows)
        release.set()
        await asyncio.gather(*children, return_exceptions=True)
        # An exception in the outer call must also restore the tracing context.
        assert await reward(args, values[0]) == 1.0

    asyncio.run(execute())
    assert len(spans(root, "rl.reward.score")) == 2
    assert not spans(root, "rl.reward.batch")


def test_sglang_submission_emits_one_generation_batch_with_streaming_rewards(run, monkeypatch):
    rollout = pytest.importorskip("relax.engine.rollout.sglang_rollout", exc_type=ModuleNotFoundError)
    from relax.utils.types import Sample

    args, root = run
    args.custom_generate_function_path = None
    args.group_rm = args.partial_rollout = False

    async def execute():
        release = asyncio.Event()
        generated = asyncio.Event()
        count = 0
        state = object.__new__(rollout.GenerateState)
        state.args = args
        state.sampling_params = {}
        state.semaphore = asyncio.Semaphore(128)
        state.dp_rank_context = nullcontext
        state.reset()

        async def generate(args, sample, params, evaluation=False):
            nonlocal count
            sample.status = Sample.Status.COMPLETED
            sample.weight_versions = ["1"]
            count += 1
            if count == 128:
                generated.set()
            return sample

        @decorators.trace_reward(args_arg="args", sample_arg="sample")
        async def reward(args, sample):
            await release.wait()
            return 0.0

        monkeypatch.setattr(rollout, "GenerateState", lambda args: state)
        monkeypatch.setattr(rollout, "generate", generate)
        monkeypatch.setattr(rollout, "async_rm", reward)
        monkeypatch.setattr(rollout.opd, "is_opd_enabled", lambda *a, **kw: False)
        state.submit_generate_tasks([[Sample() for _ in range(8)] for _ in range(16)])
        await generated.wait()
        assert not spans(root, "rl.rollout.generate")
        assert len(spans(root, "rl.rollout.sample")) == 128
        release.set()
        await asyncio.gather(*state.pendings)

    asyncio.run(execute())
    assert not spans(root, "rl.rollout.generate")


def test_real_batched_reward_entrypoint_records_one_score(run, monkeypatch):
    pytest.importorskip("ray")
    from relax.engine import rewards

    args, root = run

    async def execute(args, sample, **kwargs):
        return 1.0

    monkeypatch.setattr(rewards, "_get_reward_executor", lambda args: SimpleNamespace(execute=execute))
    assert asyncio.run(rewards.batched_async_rm(args, [sample(), sample()])) == [1.0, 1.0]
    (record,) = spans(root, "rl.reward.score")
    assert not record.get("parentSpanId")
    assert len(artifact(record, "rl.reward.results")) == 2


@pytest.mark.parametrize("structured", [False, True])
def test_filter_callable_and_normal_drop(run, structured):
    import inspect

    from relax.engine.filters.base_types import DynamicFilterOutput

    args, root = run
    output = DynamicFilterOutput(keep=False, reason="constant group reward") if structured else False

    class Filter:
        def __call__(self, args, values):
            return output

    functions = [Filter(), partial(lambda args, values: output)]
    wrapped = [decorators.trace_filter_function(function) for function in functions]
    assert spans(root) == []
    values = [sample(), sample()]
    with tracing.stage(args, "filter.source") as source:
        source_context = source.context()
        for value in values:
            value.metadata["_rl_source"] = source_context
    for function, traced in zip(functions, wrapped, strict=True):
        assert inspect.signature(traced) == inspect.signature(function)
        assert traced(args, values) is output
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
    assert artifact(record, "rl.transfer.data") == {"export_ids": [hooks.export_id(member)]}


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
        assert artifact(records[0], "rl.transfer.data") == {"export_ids": [hooks.export_id(values[0][0])]}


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


def test_storage_failure_does_not_break_business(run, monkeypatch):
    args, _ = run
    monkeypatch.setattr(
        sdk_tracing, "_build_trace_provider", lambda config: (_ for _ in ()).throw(OSError("disk full"))
    )
    with tracing.stage(args, "rl.actor.train") as observation:
        observation.data("rl.train.results", {"updates": []})
    assert observation.context() is None


def test_two_processes_have_separate_files_and_same_run(run):
    args, root = run
    code = "from relax.utils.rl_tracing import stage\nwith stage(None, 'rl.actor.train', step=2): pass"
    for _ in range(2):
        subprocess.run([sys.executable, "-c", code], env=os.environ.copy(), check=True)
    assert len(list(root.glob("*.jsonl"))) == 2
    assert {attrs(span)["rl.run.id"] for span in spans(root)} == {tracing.run_id(args)}


def test_restart_has_new_run_identity(run):
    args, _ = run
    previous = tracing.run_id(args)
    tracing.initialize_run(args)
    assert previous != tracing.run_id(args)


def test_agent_trace_preserves_branches_attempts_and_cross_step_identity(run):
    from relax.agentic.pipeline import SessionSpec
    from relax.utils.rl_agent_trace import SessionTrace

    args, root = run
    args.agent_command = "python agent.py"
    calls = {
        "request": {
            "request_id": "request",
            "started_at": "2026-11-09T00:00:00Z",
            "finished_at": "2026-11-09T00:00:01Z",
            "input_messages": [{"role": "user", "content": "task"}],
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "response_messages": [{"role": "assistant", "content": "done"}],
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
    node = lambda identity, parent, messages: SimpleNamespace(
        state_hash=identity,
        parent_state_hash=parent,
        kind="resp",
        messages_delta=messages,
        export_metadata_patch={"request_id": "request"},
        tools=[],
    )
    forest = SimpleNamespace(
        label="answer",
        static_metadata={},
        nodes_by_hash={
            "a": node(
                "a",
                None,
                [
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "tool-1", "function": {"name": "search", "arguments": "{}"}}],
                    }
                ],
            ),
            "b": node("b", "a", [{"role": "tool", "tool_call_id": "tool-1", "content": "final tool result"}]),
            "c": node("c", "a", [{"role": "assistant", "content": "other branch"}]),
        },
    )
    session = SimpleNamespace(
        session_id="session",
        observation=SimpleNamespace(calls=calls),
        session_sampling_params={"temperature": 0.8},
        forest=forest,
        group=SimpleNamespace(rollout_mode="train", group_id="group", result_cells={"session": None}),
    )
    from relax.agentic.pipeline.runtime import _build_session_specs
    from relax.agentic.runner.ipc import SessionInput
    from relax.utils.types import Sample

    (spec,) = _build_session_specs(
        [Sample(prompt="task", prompt_id="question-A")], session_ids=["session"], include_input_payload=True
    )
    session_input = SessionInput("session", "train", "group", input_payload=spec.input_payload)
    assert session_input.to_agent_payload() == {"messages": [{"role": "user", "content": "task"}]}
    trace = SessionTrace(args, group=session.group, spec=SessionSpec(session_id="session", label=forest.label))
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
                    sample_export_id=11, response_length=3, reward=0.0, prompt_id="question-A"
                ).to_dict(),
            },
        ),
        (
            "c",
            {
                "name": "second",
                "sample_payload": Sample(sample_export_id=12, response_length=3, prompt_id="question-A").to_dict(),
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
    assert "rl.prompt.id" not in attrs(detail)
    rows = [row for b in scores for row in artifact(b, "rl.reward.results")]
    assert {(r["export_id"], r["value"]) for r in rows} == {("11", 1.1), ("12", 1.2)}
    record = spans(root)[0]
    assert identity["span_id"] == record["spanId"]
    assert "rl.step.id" not in attrs(record)
    assert attrs(record)["rl.session.turn_count"] == "1"
    assert attrs(record)["rl.session.export_count"] == "2"
    assert "rl.batch.id" not in attrs(detail)
    assert "rl.sample.memberships" not in attrs(detail)
    data = artifact(record, "rl.trajectory.data")
    assert "step_memberships" not in data
    assert len(data["states"]) == 3
    assert len(data["requests"][0]["attempts"]) == 2
    assert data["tools"][0]["return_message"]["content"] == "final tool result"
    assert data["requests"][0]["start_time"] == 1794182400.0
    request = data["requests"][0]
    assert request == {
        "request_id": "request",
        "start_time": 1794182400.0,
        "end_time": 1794182401.0,
        "input_messages": [{"role": "user", "content": "task"}],
        "response_messages": [{"role": "assistant", "content": "done"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        "attempts": [{}, {"backend_request_id": "backend-1"}],
    }
    assert calls["request"]["started_at"] == "2026-11-09T00:00:00Z"
    assert calls["request"]["attempts"][1]["metadata"]["output_token_logprobs"] == [[0.1, 42]]
    assert {item["export_id"] for item in data["exports"]} == {"11", "12"}


def test_megatron_process_topology_reaches_rank_phase_and_direct_spans(run, monkeypatch):
    from relax.utils import rl_train_trace as train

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
    with tracing.stage(args, "before_process_topology"):
        pass
    train.set_megatron_process_attributes(5, 32)

    @train.training_rpc
    def execute(owner, rollout_id):
        with tracing.stages.advantage_compute():
            pass
        with train.window(args, "actor", rollout_id):
            pass

    with tracing.stages.train_step("actor", step=7) as dispatch:
        worker = SimpleNamespace(args=args, role="actor", _rank=5, _world_size=32)
        execute(worker, 7, trace_headers=dispatch.headers())
    records = spans(root)
    coordinates = {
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
    for name in ("rl.actor.train_rank", "rl.actor.train", "rl.advantage.compute"):
        (record,) = [record for record in records if record["name"] == name]
        assert coordinates.items() <= attrs(record).items()


@pytest.mark.parametrize("identity_kind", ["export", "index"])
@pytest.mark.parametrize("masked_value", [4.0, float("nan")])
@pytest.mark.parametrize("full_advantage", [False, True])
def test_training_rpc_retains_each_cp_shard_on_its_worker(
    run, monkeypatch, masked_value, full_advantage, identity_kind
):
    import time

    import torch

    from relax.utils import rl_train_trace as train

    args, root = run
    args.advantage_estimator = "grpo"
    args.use_agentic_rollout = identity_kind == "export"
    identity_field = "sample_export_ids" if identity_kind == "export" else "sample_indices"
    result_key = "export_id" if identity_kind == "export" else "sample_index"
    args.qkv_format = "thd"
    args.agentic_obs_train_generation_id = "generation"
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
    monkeypatch.setitem(sys.modules, "megatron", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))

    def slice_cp(mask, *args, **kwargs):
        return mask[cp["rank"] * 2 : (cp["rank"] + 1) * 2]

    monkeypatch.setitem(
        sys.modules, "relax.backends.megatron.cp_utils", SimpleNamespace(slice_log_prob_with_cp=slice_cp)
    )

    @train.training_rpc
    def execute(owner, rollout_id):
        data = {
            identity_field: [23],
            "total_lengths": [6],
            "response_lengths": [4],
            "loss_masks": [torch.ones(4)],
            "advantages": [
                torch.tensor([2.0, masked_value, 6.0, masked_value])
                if full_advantage
                else torch.tensor([2.0 if cp["rank"] == 0 else 6.0, masked_value])
            ],
        }
        with train.window(args, "actor", rollout_id, data=data):
            with train.update(args, rollout_id, 0, "actor"):
                train.prepare_batch(data)
                # Device tensors cannot be read on the host; use the CPU snapshot
                # retained before the existing batch-to-device conversion.
                data[identity_field] = torch.tensor([23], device="meta")
                train.capture(args, data, masks=[torch.tensor([1.0, 0.0, 1.0, 0.0])])
                train.optimizer_result(False, "zero_effective_tokens")
        time.sleep(0.01)  # checkpoint/offload outside the observed window
        cp["rank"] += 10  # live group queries are no longer valid after offload

    with tracing.stage(args, "rl.actor.train_step", step=0) as dispatch:
        for rank in (0, 1):
            cp["rank"] = rank
            train.set_megatron_process_attributes(rank, 2)
            worker = SimpleNamespace(args=args, role="actor", _rank=rank, _world_size=2)
            assert execute(worker, 0, trace_headers=dispatch.headers()) is None
    rank_spans = {r["spanId"]: r for r in spans(root, "rl.actor.train_rank")}
    stages = spans(root, "rl.actor.train")
    assert len(stages) == len(rank_spans) == 2
    assert not spans(root, "rl.actor.train.sample")
    for record in stages:
        rank = int(attrs(record)["rl.parallel.global.rank"])
        assert attrs(record)["rl.parallel.cp.rank"] == str(rank)
        assert record["traceId"] == dispatch.context()["trace_id"]
        assert attrs(rank_spans[record["parentSpanId"]])["rl.parallel.global.rank"] == str(rank)
        assert attrs(record)["rl.batch.size"] == "1"
        result = artifact(record, "rl.train.results")
        assert result["updates"] == [
            {"update_id": "generation:actor:0:0", "status": "skipped", "reason": "zero_effective_tokens"}
        ]
        assert result["uses"] == [
            {
                result_key: "23",
                "effective_tokens": 1,
                "update_id": "generation:actor:0:0",
                "used": True,
                "advantage_mean": 2.0 if rank == 0 else 6.0,
            }
        ]
        assert record.get("status", {}).get("code", 0) == 0


def test_checkpoint_failure_preserves_finished_training_without_changing_exception(run, monkeypatch):
    from relax.utils import rl_train_trace as train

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

    @train.training_rpc
    def execute(owner, rollout_id):
        with train.window(args, "actor", rollout_id, data={"sample_indices": [1]}):
            with train.update(args, rollout_id, 0, "actor"):
                train.optimizer_result(True)
        raise original

    with tracing.stage(args, "rl.actor.train_step", step=0) as dispatch:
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


def test_complete_sample_continues_across_windows_and_keeps_input(run):
    import copy

    args, root = run
    value = sample()
    value.prompt_id = "question-before-resume"
    value.prompt = [{"role": "user", "content": "题目" * 10000}]
    value.response = "partial"
    value.status = SimpleNamespace(name="ABORTED")

    headers = []

    @hooks.trace_generation
    async def generate(state, args, value):
        headers.append(tracing.inference_headers())
        return value

    async def window(value, iteration):
        with tracing.iteration_context(iteration), rollout_scope(args, iteration), hooks.generation_batch(args):
            task = hooks.track_generation_task(asyncio.create_task(generate(None, args, value)), [value])
        await task

    asyncio.run(window(value, 0))
    assert not spans(root, "rl.rollout.sample")
    (first,) = spans(root, "rl.rollout.generate")
    resumed = copy.deepcopy(value)  # A queue may deserialize into a different Python object.
    resumed.status = SimpleNamespace(name="PENDING")

    @hooks.trace_generation
    async def finish(state, args, value):
        headers.append(tracing.inference_headers())
        value.response = "完整答案" * 10000
        value.status = SimpleNamespace(name="COMPLETED")
        return value

    async def second():
        with tracing.iteration_context(1), rollout_scope(args, 1), hooks.generation_batch(args):
            task = hooks.track_generation_task(asyncio.create_task(finish(None, args, resumed)), [resumed])
        await task

    asyncio.run(second())
    (detail,) = spans(root, "rl.rollout.sample")
    assert detail["parentSpanId"] == first["spanId"]
    assert detail["traceId"] == first["traceId"]
    assert "rl.step.id" not in attrs(detail)
    assert len(artifact(detail, "rl.sample.memberships")) == 2
    assert artifact(detail, "rl.sample.input") == value.prompt
    assert attrs(detail)["rl.prompt.id"] == resumed.prompt_id == "question-before-resume"
    assert artifact(detail, "rl.sample.response")[0]["text"] == resumed.response
    assert len(detail["links"]) == 1

    assert len(headers) == 2 and headers[0]["traceparent"] == headers[1]["traceparent"]


def test_custom_batch_reward_keeps_results_without_synthetic_children(run):
    args, root = run
    values = [sample(), sample()]

    @decorators.trace_reward(args_arg="args", sample_arg="values")
    async def reward(args, values):
        return [0.0, 1.0]

    assert asyncio.run(reward(args, values)) == [0.0, 1.0]
    (batch,) = spans(root, "rl.reward.score")
    assert not spans(root, "rl.reward.batch")
    assert "rl.batch.size" not in attrs(batch)
    rows = artifact(batch, "rl.reward.results")
    assert [row["value"] for row in rows] == [0.0, 1.0]
    assert [row["score"] for row in rows] == [0.0, 1.0]
    assert all("_rl_source" not in value.metadata for value in values)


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
    assert [row["export_id"] for row in rows] == [hooks.export_id(item) for item in samples]
    assert rows[0]["status"] == "valid" and rows[0]["score"] == 1.0
    assert rows[1]["status"] == "invalid" and rows[1]["reason"]
    assert "value" not in rows[1] and "score" not in rows[1]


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
    assert "value" not in row and "score" not in row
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
    assert [row["export_id"] for row in rows] == [hooks.export_id(item) for item in samples]
    assert [row.get("value") for row in rows] == rewards
    assert [rows[0]["score"], rows[4]["score"]] == [1.0, 0.0]
    assert all("score" not in row for row in rows[1:4])
    assert [row["status"] for row in rows] == ["valid", "invalid", "invalid", "invalid", "valid"]
    assert all(row.get("reason") for row in rows[1:4])


def test_discarded_partial_sample_preserves_known_response(run):
    from relax.utils.rl_sample_trace import discard_samples

    args, root = run
    value = sample()
    value.prompt, value.response = "question", "unfinished answer"
    value.status = SimpleNamespace(name="ABORTED")

    @hooks.trace_generation
    async def generate(state, args, value):
        return value

    asyncio.run(generate(None, args, value))
    assert not spans(root, "rl.rollout.sample")
    discard_samples(args, [value])
    (detail,) = spans(root, "rl.rollout.sample")
    assert attrs(detail)["rl.sample.cancelled"] is True
    assert artifact(detail, "rl.sample.response")[0]["text"] == value.response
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
    assert [row["value"] for row in artifact(batch, "rl.reward.results")] == expected
    assert [row["score"] for row in artifact(batch, "rl.reward.results")] == [2.0, 2.0]
    if mutable:
        assert all(row["scalar_key"] == "score" for row in artifact(batch, "rl.reward.results"))
    assert not spans(root, "rl.reward.batch")
    assert all("_rl_source" not in value.metadata for value in values)


@pytest.mark.parametrize("role", ["actor", "teacher"])
@pytest.mark.parametrize("success", [True, False])
def test_opd_forward_uses_one_request_span_and_reports_result(run, role, success):
    args, root = run
    value = sample()
    value.response_length = 2
    owner = SimpleNamespace(args=args, topk_worker=None)
    source = tracing.Stage("rl.rollout.generate", attributes={"rl.batch.id": "source"})
    value.metadata["_rl_source"] = source.context()
    source.end()

    @hooks.trace_opd_forward(role)
    async def forward(owner, value):
        return success

    assert asyncio.run(forward(owner, value)) is success
    (record,) = spans(root, f"rl.{role}.forward")
    assert not spans(root, f"rl.{role}.forward.sample")
    assert attrs(record)["rl.execution.side"] == "rollout"
    assert attrs(record)["rl.level"] == "3"
    assert not record.get("parentSpanId")
    assert attrs(record)["rl.batch.size"] == "1"
    assert attrs(record)["rl.export.id"] == hooks.export_id(value)
    assert record["links"][0]["spanId"] == source.context()["span_id"]
    assert artifact(record, "rl.forward.results")[0]["status"] == ("valid" if success else "invalid")
    assert record.get("status", {}).get("code", 0) == (0 if success else 2)


def test_validator_rejects_synthetic_result_spans_in_new_scope(run):
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    parent = tracing.Stage("rl.data.filter", attributes={"rl.batch.id": "batch"})
    parent.result_detail("rl.filter.results", {"sample_index": "1", "decision": "keep"})
    parent.end()
    with pytest.raises(ValueError, match="Result rows must be stored on the batch"):
        tracing.flush()
        validate(root)


@pytest.mark.parametrize("world_sizes", [(2, 2), (2,), (2, 3)], ids=["complete", "missing-rank", "size-mismatch"])
def test_validator_uses_worker_world_sizes_for_training_dispatch(run, world_sizes):
    from scripts.tools.validate_rl_traces import validate

    _, root = run
    with tracing.stages.train_step("actor", step=0) as dispatch:
        for rank, world_size in enumerate(world_sizes):
            tracing.set_process_attribute("rl.parallel.global.rank", rank)
            tracing.set_process_attribute("rl.parallel.global.world_size", world_size)
            with tracing.stages.train_rank("actor", step=0, parent_headers=dispatch.headers()):
                pass
    (record,) = spans(root, "rl.actor.train_step")
    assert "rl.parallel.global.world_size" not in attrs(record)
    if world_sizes == (2, 2):
        validate(root)
    else:
        with pytest.raises(ValueError, match="missing rank spans"):
            validate(root)


def test_validator_accepts_reward_batch_parented_to_sample(run):
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    with tracing.stage(args, "rl.rollout.generate", attributes={"rl.batch.id": "rollout"}) as rollout:
        with tracing.stage(
            args,
            "rl.rollout.sample",
            parent=rollout,
            attributes={"rl.batch.id": "rollout", "rl.sample.timing": "operation"},
        ) as detail:
            with tracing.stage(args, "rl.reward.batch", parent=detail, attributes={"rl.batch.id": "reward"}):
                pass
    tracing.flush()
    validate(root)


def test_inference_headers_use_explicit_parent_without_mutating_routing(run, monkeypatch):
    from opentelemetry.trace import get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    args, _ = run
    headers = {"X-SMG-Routing-Key": "session-1", "TraceParent": "stale", "tracestate": "stale=state"}
    assert tracing.inference_headers(headers) is headers
    parent = tracing.Stage("rl.rollout.sample")
    try:
        with tracing.inference_context(parent):
            carrier = tracing.inference_headers(headers)
            context = get_current_span(TraceContextTextMapPropagator().extract(carrier)).get_span_context()
            assert context.trace_id == parent.span.get_span_context().trace_id
            assert context.span_id == parent.span.get_span_context().span_id
            assert carrier["X-SMG-Routing-Key"] == "session-1"
            assert "TraceParent" not in carrier and "tracestate" not in carrier
            assert headers["TraceParent"] == "stale"
            with tracing.inference_context(None):
                assert tracing.inference_headers() is None
            assert tracing.inference_headers()["traceparent"] == carrier["traceparent"]
            monkeypatch.setenv("RL_LENS_ENABLED", "0")
            assert tracing.inference_headers(headers) is headers
            monkeypatch.setenv("RL_LENS_ENABLED", "1")
        assert tracing.inference_headers() is None
    finally:
        parent.end()
    with tracing.inference_context(parent):
        assert tracing.inference_headers() is None


@pytest.mark.parametrize("batched", [False, True])
def test_concurrent_generation_requests_inherit_their_own_sample(run, batched):
    args, root = run
    carriers = {}

    async def execute():
        ready = asyncio.Event()
        entered = 0

        @hooks.trace_generation
        async def generate(state, args, value):
            nonlocal entered
            entered += 1
            if entered == 2:
                ready.set()
            await ready.wait()
            carriers[value.index] = tracing.inference_headers({"X-SMG-Routing-Key": str(value.index)})
            await asyncio.sleep(0)
            assert tracing.inference_headers()["traceparent"] == carriers[value.index]["traceparent"]
            return value

        values = [sample(), sample()]
        for index, value in enumerate(values):
            value.index = index
        if batched:
            with hooks.generation_batch(args):
                tasks = [
                    hooks.track_generation_task(asyncio.create_task(generate(None, args, value)), [value])
                    for value in values
                ]
        else:
            tasks = [asyncio.create_task(generate(None, args, value)) for value in values]
        await asyncio.gather(*tasks)
        assert tracing.inference_headers() is None

    asyncio.run(execute())
    records = spans(root, "rl.rollout.sample")
    assert len(records) == 2
    for record in records:
        index = int(attrs(record)["rl.sample.index"])
        assert carriers[index]["traceparent"].split("-")[1:3] == [record["traceId"], record["spanId"]]
        assert carriers[index]["X-SMG-Routing-Key"] == str(index)


def test_generation_context_resets_after_failure(run):
    args, root = run

    @hooks.trace_generation
    async def generate(state, args, value):
        assert tracing.inference_headers()["traceparent"]
        raise RuntimeError("generation failed")

    async def execute():
        with pytest.raises(RuntimeError, match="generation failed"):
            await generate(None, args, sample())
        assert tracing.inference_headers() is None

    asyncio.run(execute())
    assert spans(root, "rl.rollout.sample")[0]["status"]["code"] == 2


def test_dispatch_preserves_async_refs_errors_and_backend_arguments(run, monkeypatch):
    from concurrent.futures import Future

    from relax.utils.rl_train_trace import dispatch_training

    args, root = run
    futures = [Future(), Future()]
    refs = [SimpleNamespace(future=lambda future=future: future) for future in futures]
    calls = []

    def submit(index, step, **kwargs):
        calls.append((step, kwargs))
        return refs[index]

    group = SimpleNamespace(
        args=args,
        role="critic",
        _actor_handlers=[SimpleNamespace(train=SimpleNamespace(remote=partial(submit, i))) for i in range(2)],
    )
    assert dispatch_training(group, "train", 3) == refs
    assert calls[0] == calls[1] and "traceparent" in calls[0][1]["trace_headers"]
    futures[0].set_exception(ValueError("rank 0 failed"))
    assert not spans(root)
    futures[1].set_result(None)
    (parent,) = spans(root, "rl.critic.train_step")
    assert parent["status"]["code"] == 2
    assert "rl.parallel.global.world_size" not in attrs(parent)
    assert "rank 0 failed" in parent["status"]["message"]
    args.train_backend = "fsdp"
    assert dispatch_training(group, "train", 4) == refs
    assert calls[-2:] == [(4, {}), (4, {})]
    args.train_backend = "megatron"
    monkeypatch.setenv("RL_LENS_ENABLED", "0")
    assert dispatch_training(group, "train", 5) == refs
    assert calls[-2:] == [(5, {}), (5, {})]
    assert len(spans(root)) == 1


@pytest.mark.parametrize("delegated", [False, True], ids=["direct", "hybrid-delegation"])
def test_rank_weight_sync_preserves_publication_and_independent_startup(run, monkeypatch, delegated):
    import torch.distributed as dist

    from relax.utils import rl_train_trace as train
    from relax.utils import rl_weights_trace as weights
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    monkeypatch.setitem(sys.modules, "relax.utils.distributed_utils", SimpleNamespace(get_gloo_group=lambda: object()))
    rank = 0
    monkeypatch.setattr(dist, "get_rank", lambda group: rank)

    @weights.trace_weight_call
    def publish(worker):
        weights.begin_weights(worker)
        weights.weights_delivered(worker)

    @weights.trace_weight_sync
    def update_weights_fully_async(worker, rollout_id, rollout_only=False):
        publish(worker)

    @weights.trace_weight_sync
    def sync(worker):
        if delegated:
            update_weights_fully_async(worker, 0, rollout_only=True)
        else:
            publish(worker)

    @train.training_rpc
    @hooks.trace_iteration
    def execute(worker, rollout_id):
        sync(worker)

    worker = SimpleNamespace(
        args=args,
        role="actor",
        _rank=0,
        _world_size=2,
        weight_version=4,
        rollout_engines=[SimpleNamespace(_actor_id=b"target")],
    )
    tracing.set_process_attribute("rl.parallel.global.rank", worker._rank)
    tracing.set_process_attribute("rl.parallel.global.world_size", worker._world_size)
    sync(worker)
    with tracing.stage(args, "rl.actor.train_step", step=1) as dispatch:
        for rank in range(2):
            worker._rank = rank
            tracing.set_process_attribute("rl.parallel.global.rank", rank)
            execute(worker, 1, trace_headers=dispatch.headers())
    workers = {attrs(s)["rl.parallel.global.rank"]: s for s in spans(root, "rl.actor.train_rank")}
    standalone, first, second = spans(root, "rl.weight.sync")
    assert all(attrs(s)["rl.level"] == "1" for s in (standalone, first, second))
    assert not standalone.get("parentSpanId")
    assert first["parentSpanId"] == workers["0"]["spanId"]
    assert second["parentSpanId"] == workers["1"]["spanId"]
    deliveries = spans(root, "rl.actor.publish_weights")
    assert len(deliveries) == 2
    assert not spans(root, "rl.rollout.load_weights")
    for stage, delivery in zip((standalone, first), deliveries, strict=True):
        assert attrs(delivery)["rl.level"] == "1"
        assert stage["spanId"] == delivery["parentSpanId"]
        assert stage["traceId"] == delivery["traceId"]
        assert attrs(delivery)["rl.weight.transfer.id"]
    tracing.flush()
    validate(root)


def test_advantage_getters_work_without_an_observation_context(monkeypatch):
    import torch

    from relax.backends.megatron import cp_utils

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
    assert advantage_trace._get_megatron_advantage_results(args, data).result(timeout=3) == expected

    monkeypatch.setattr(
        advantage_trace, "_get_advantage_reader", lambda: SimpleNamespace(submit=lambda *args, **kwargs: False)
    )
    with pytest.raises(RuntimeError, match="queue is full"):
        advantage_trace._get_megatron_advantage_results(args, data).result(timeout=3)


@pytest.mark.parametrize("full_advantage", [False, True])
def test_advantage_getter_returns_each_cp_shard_with_padding(monkeypatch, full_advantage):
    import torch

    from relax.backends.megatron import cp_utils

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
        pending = advantage_trace._get_megatron_advantage_results(
            args,
            {
                "sample_indices": [23],
                "total_lengths": [9],
                "response_lengths": [7],
                "padded_total_lengths": [16],
                "loss_masks": [torch.ones(7)],
                "advantages": [full if full_advantage else local],
            },
        )
        # The asynchronous reader must not consult live CP state after capture.
        cp["rank"] = -1
        rows.extend(pending.result(timeout=3))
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


@pytest.mark.parametrize("outcome", ["success", "read_error", "cancelled"])
def test_megatron_advantage_ends_after_results_without_waiting_for_rpc(megatron_advantage, monkeypatch, outcome):
    import threading
    from concurrent.futures import Future

    import torch

    from relax.utils import rl_train_trace as train

    args, root, loss, data = megatron_advantage
    pending = Future()
    monkeypatch.setattr(advantage_trace, "_get_megatron_advantage_results", lambda *_args: pending)

    @train.training_rpc
    def execute(owner, rollout_id):
        assert loss.compute_advantages_and_returns(args, data) is None

    with tracing.stages.train_step("actor", step=7) as parent:
        owner = SimpleNamespace(args=args, role="actor", _rank=0, _world_size=1)
        execute(owner, 7, trace_headers=parent.headers())
    assert not pending.done()
    assert not spans(root, "rl.advantage.compute")
    torch.testing.assert_close(data["advantages"][0], torch.full((3,), 2.0))
    rows = [{"sample_index": "23", "token_count": 3, "mean": 2.0}]
    if outcome == "success":
        complete = lambda: pending.set_result(rows)
    elif outcome == "read_error":
        complete = lambda: pending.set_exception(OSError("snapshot unreadable"))
    else:
        complete = pending.cancel
    reader = threading.Thread(target=complete)
    reader.start()
    reader.join(timeout=3)
    assert not reader.is_alive()
    (record,) = spans(root, "rl.advantage.compute")
    (rank,) = spans(root, "rl.actor.train_rank")
    assert record["parentSpanId"] == rank["spanId"]
    assert attrs(record)["rl.step.id"] == "7"
    if outcome == "success":
        assert artifact(record, "rl.advantage.results") == rows
    else:
        assert "rl.advantage.results" not in attrs(record)
        assert record.get("status", {}).get("code", 0) == 0
    assert int(record["endTimeUnixNano"]) <= int(rank["endTimeUnixNano"])


@pytest.mark.parametrize("mode", ["disabled", "failure", "pipeline_noop", "no_results"])
def test_megatron_advantage_handles_paths_without_a_result_future(megatron_advantage, monkeypatch, mode):

    args, root, loss, data = megatron_advantage
    calls = []
    monkeypatch.setattr(advantage_trace, "_get_megatron_advantage_results", lambda *_args: calls.append(True))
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
        if mode == "no_results":
            assert len(records) == 1
            assert "rl.advantage.results" not in attrs(records[0])
        else:
            assert not records
    assert calls == ([True] if mode == "no_results" else [])


def test_deferred_advantage_results_drain_before_process_exporter_shutdown(run):
    _, root = run
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import time
from concurrent.futures import Future
from relax.utils import rl_advantage_trace as advantage_trace
from relax.utils.rl_tracing import stages

# The reader may exist before the OTel provider is initialized.
reader = advantage_trace._get_advantage_reader()
pending = Future()
with stages.advantage_compute(end_on_exit=False) as span:
    span.freeze_end()
def read():
    time.sleep(0.05)
    pending.set_result([{"sample_index": "23", "token_count": 3, "mean": 2.0}])
reader.submit(read)
advantage_trace._get_megatron_advantage_results = lambda *args: pending
advantage_trace.record_megatron_advantage_results(span, None, {})
""",
        ],
        check=True,
        timeout=15,
    )
    (record,) = spans(root, "rl.advantage.compute")
    assert artifact(record, "rl.advantage.results") == [{"sample_index": "23", "token_count": 3, "mean": 2.0}]


def test_async_training_starts_at_train_call_not_rpc_entry(run, monkeypatch):
    from relax.utils import rl_train_trace as train

    args, root = run
    args.advantage_estimator = "grpo"
    clock = {"now": 100}
    monkeypatch.setattr(train.time, "time_ns", lambda: clock["now"])
    mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda **kw: True,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_rank=lambda: 0,
        get_data_parallel_rank=lambda **kw: 0,
        get_pipeline_model_parallel_rank=lambda: 0,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))

    @train.training_rpc
    def train_async(owner, rollout_id):
        clock["now"] = 500  # data preparation before entering actual train
        with train.window(args, "actor", rollout_id):
            clock["now"] = 600
        clock["now"] = 900  # checkpoint/export after train

    with tracing.stage(args, "rl.actor.train_step", step=0) as dispatch:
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
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    path = root.parent / "questions.jsonl"
    path.write_text('{"text":"What is 2+2?"}\n{"text":"What is 3+3?"}\n')
    dataset = Dataset(
        str(path), None, None, None, record_prompt_id=True, source_split="eval" if evaluation else "train"
    )
    prompt_ids = {s.prompt_id for s in dataset.samples}
    assert len(prompt_ids) == 2 and all(re.fullmatch(r"prompt_[0-9a-f]{64}", p) for p in prompt_ids)
    values = [copy.deepcopy(s) for _ in range(2) for s in dataset.samples]
    for i, value in enumerate(values):
        value.group_index = i % 2
        value.response = ("4", "6", "5", "7")[i]
        value.weight_versions = ["actor-7"]

    @hooks.trace_generation
    async def generate(state, config, value):
        await asyncio.sleep(0)
        return value

    @decorators.trace_reward(args_arg="args", sample_arg="value")
    async def score(args, value):
        return float(value.response in ("4", "6"))

    async def pipeline(value):
        await score(args, await generate(None, args, value))

    async def collect():
        for offset in range(0, 4, 2):
            with hooks.generation_batch(args, evaluation=evaluation):
                tasks = [
                    hooks.track_generation_task(asyncio.create_task(pipeline(value)), [value])
                    for value in values[offset : offset + 2]
                ]
            await asyncio.gather(*tasks)
        assert not spans(root, "rl.rollout.generate")
        return values

    with tracing.iteration_context(3), nullcontext() if evaluation else rollout_scope(args, 3):
        call_rollout_fn(lambda *a, **k: asyncio.run(collect()), args, 3, evaluation=evaluation)
    totals = spans(root, "rl.rollout.generate")
    details = spans(root, "rl.rollout.sample")
    assert sorted(attrs(s)["rl.group.id"] for s in details) == ["0", "0", "1", "1"]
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
    answers = {attrs(item)["rl.sample.id"]: attrs(item)["rl.prompt.id"] for item in details}
    assert len(answers) == 4
    assert all(list(answers.values()).count(prompt_id) == 2 for prompt_id in prompt_ids)
    expected_rewards = {hooks.export_id(value): float(value.response in ("4", "6")) for value in values}
    for score in scores:
        (row,) = artifact(score, "rl.reward.results")
        assert row["value"] == row["score"] == expected_rewards[row["export_id"]]
        if evaluation:
            assert not score.get("parentSpanId")
            assert "rl.purpose" not in attrs(score)
        else:
            assert (score["traceId"], score["parentSpanId"]) == (batch["traceId"], batch["spanId"])
            assert attrs(score)["rl.purpose"] == "training"
        assert attrs(score)["rl.step.id"] == "3"
        assert not score.get("links")
    tracing.flush()
    validate(root)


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
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    args.use_agentic_rollout = agentic
    value = sample()
    value.response_length, value.custom_advantage, value.loss_mask = 1, 1.0, [1]
    owner = SimpleNamespace(args=args, custom_advantage_func=sum, topk_worker=None)
    group = GroupExport("g", (SessionExport((SampleExport("answer", value),)),))
    args.group_rm = False
    args.agentic_custom_advantage_path = None
    reward = RewardDomain(args, "train", None)
    reward.custom_advantage_func = lambda payload: [{"answer": 1.0}]

    @decorators.trace_filter_function
    def accept(args, values):
        return True

    async def prefill(owner, sample):
        return True

    @decorators.trace_transfer(samples_arg="samples", partition_arg="partition")
    async def ordinary_put(args, samples, count, partition):
        return "ack"

    @decorators.trace_transfer(samples_arg="batch_samples", partition_arg="partition_id")
    async def agentic_put(*, args, batch_samples, partition_id):
        return "ack"

    async def execute():
        started, resume = asyncio.Event(), asyncio.Event()

        @hooks.trace_opd_forward("teacher")
        async def teacher(owner, sample):
            started.set()
            await resume.wait()
            return True

        async def work():
            await teacher(owner, value)
            assert call_dynamic_filter(accept, args, [value]).keep
            if agentic:
                assert await reward.apply_custom_advantage(group)
            assert await hooks.trace_opd_forward("actor")(prefill)(owner, value)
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
    expected = {"rl.data.filter", "rl.data.transfer", "rl.actor.forward", "rl.teacher.forward"}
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
        if name in ("rl.actor.forward", "rl.teacher.forward"):
            assert attrs(record)["rl.batch.id"] != attrs(roots[step])["rl.batch.id"]
        elif name == "rl.advantage.compute":
            assert "rl.batch.id" not in attrs(record)
        if name == "rl.data.transfer":
            assert attrs(record)["rl.transfer.target.step_id"] == "0"
            assert "rl.execution.side" not in attrs(record)
            assert "rl.batch.id" not in attrs(record)
    tracing.flush()
    validate(root)


def test_megatron_and_sglang_student_forward_keep_distinct_origins(run, monkeypatch):
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    args.use_opd = True
    owner = SimpleNamespace(args=args)
    mpu = SimpleNamespace(
        is_pipeline_last_stage=lambda **kwargs: True,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_rank=lambda: 0,
        get_data_parallel_rank=lambda **kwargs: 0,
    )
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    value = sample()
    value.response_length = 1

    @hooks.trace_forward
    def megatron_forward(owner, data_iterator, num_microbatches, **kwargs):
        return True

    @hooks.trace_opd_forward("actor")
    async def sglang_prefill(owner, sample):
        return True

    with rollout_scope(args, 0):
        assert megatron_forward(owner, [SimpleNamespace(rollout_data={"sample_indices": [0]})], 1)
        assert asyncio.run(sglang_prefill(owner, value))
    (rollout,) = spans(root, "rl.rollout.generate")
    training, prefill = spans(root, "rl.actor.forward")
    assert attrs(training)["rl.forward.purpose"] == attrs(prefill)["rl.forward.purpose"] == "distillation"
    assert attrs(training)["rl.execution.side"] == "training" and not training.get("parentSpanId")
    assert attrs(prefill)["rl.execution.side"] == "rollout"
    assert (prefill["traceId"], prefill["parentSpanId"]) == (rollout["traceId"], rollout["spanId"])
    tracing.flush()
    validate(root)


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
            with tracing.stage(args, "custom.prepare", step=7):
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
    from scripts.tools.validate_rl_traces import validate

    validate(root)


def test_agentic_resident_scoring_keeps_its_task_parent(run, monkeypatch):
    from relax.agentic.pipeline.reward import RewardDomain
    from relax.engine import rewards
    from scripts.tools.validate_rl_traces import validate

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

        async def score(args, value):
            if value is values[0]:
                started.set()
                await resume.wait()
            return 1.0

        monkeypatch.setattr(rewards, "_get_reward_executor", lambda args: SimpleNamespace(execute=score))

        async def score_exports():
            await domain._score_sample(values[0])
            await domain.score_group(SimpleNamespace(samples=values[1:]))

        with rollout_scope(args, 0):
            task = asyncio.create_task(score_exports())
            await started.wait()
        with rollout_scope(args, 1):
            resume.set()
            await task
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
    tracing.flush()
    validate(root)


def test_agent_callback_preserves_its_call_or_falls_back_to_its_session(run):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    from relax.agentic.pipeline import SessionSpec
    from relax.engine.rollout.base_types import call_rollout_fn
    from relax.utils.rl_agent_trace import SessionTrace

    args, root = run
    args.use_agentic_rollout = True
    args.agent_command = "example"
    external = TracerProvider()
    exported = InMemorySpanExporter()
    external.add_span_processor(SimpleSpanProcessor(exported))
    tracer = external.get_tracer("test.external")
    propagator = TraceContextTextMapPropagator()

    async def simulate_session(sid):
        rollout = tracing.current_stage()

        session = SimpleNamespace(
            session_id=sid,
            observation=SimpleNamespace(calls={}),
            session_sampling_params={},
            forest=None,
            group=SimpleNamespace(rollout_mode="train", group_id="prompt", result_cells={"A": None, "B": None}),
        )
        # Ray crosses a serialization boundary, including when preparation is prefetched.
        origin = json.loads(json.dumps(tracing.current_headers()))
        agent = SessionTrace(args, group=session.group, spec=SessionSpec(session_id=sid, trace_headers=origin))
        agent.start()
        agent.record_config(input_payload={}, sampling_params=session.session_sampling_params)
        launch = agent.headers()
        with tracer.start_as_current_span("llm.call", context=propagator.extract(launch)) as app:
            callback = {}
            propagator.inject(callback)
            callback["tracestate"] = "vendor=local"
            foreign = dict(traceparent="00-" + "1" * 32 + "-" + "2" * 16 + "-01", tracestate="wrong=foreign")
            for incoming, forwarded in [
                (callback, True),
                (None, False),
                (foreign, False),
                ({"traceparent": "bad", "tracestate": "wrong=bad"}, False),
            ]:
                with agent.inference_context(incoming):
                    await asyncio.sleep(0)
                    carrier = tracing.inference_headers({"X-SMG-Routing-Key": sid})
                    assert carrier["X-SMG-Routing-Key"] == sid
                    assert carrier.get("tracestate") == ("vendor=local" if forwarded else None)
                    with tracer.start_as_current_span("Req", context=propagator.extract(carrier)) as req:
                        expected = app if forwarded else agent.agent_span.span
                        assert req.parent.span_id == expected.get_span_context().span_id
                        assert req.parent.trace_id == rollout.span.get_span_context().trace_id
            app.set_attribute("session", sid)
        agent.record_step(0)
        agent.finish(success=True, observation=session.observation)

    async def collect():
        await asyncio.gather(simulate_session("A"), simulate_session("B"))
        return []

    try:
        with rollout_scope(args, 0):
            call_rollout_fn(lambda *a, **k: asyncio.run(collect()), args, 0, evaluation=False)
        (batch,) = spans(root, "rl.rollout.generate")
        agents = {attrs(s)["rl.session.id"]: s for s in spans(root, "rl.agent.run")}
        details = {attrs(s)["rl.session.id"]: s for s in spans(root, "rl.rollout.sample")}
        calls = [s for s in exported.get_finished_spans() if s.name == "llm.call"]
        assert len(calls) == 2
        for call in calls:
            sid = call.attributes["session"]
            assert details[sid]["parentSpanId"] == batch["spanId"]
            assert agents[sid]["parentSpanId"] == details[sid]["spanId"]
            assert call.parent.span_id == int(agents[sid]["spanId"], 16)
    finally:
        external.shutdown()


@pytest.mark.parametrize("batch_parent", [False, True])
def test_prefetched_agent_keeps_first_parent_when_consumed_later(run, batch_parent):
    from relax.agentic.pipeline import SessionSpec
    from relax.utils.rl_agent_trace import SessionTrace
    from scripts.tools.validate_rl_traces import validate

    args, root = run
    args.agent_command = "agent.py"
    args.use_agentic_rollout = True
    with rollout_scope(args, 0) if batch_parent else tracing.stage(args, "custom.prepare", step=0):
        session = SimpleNamespace(
            session_id="prefetched",
            session_sampling_params={},
            observation=SimpleNamespace(calls={}),
            forest=None,
            group=SimpleNamespace(group_id="g", result_cells={}, rollout_mode="train"),
        )
        origin_carrier = tracing.current_headers()
    agent = SessionTrace(
        args, group=session.group, spec=SessionSpec(session_id=session.session_id, trace_headers=origin_carrier)
    )
    agent.start()
    agent.record_config(input_payload={}, sampling_params=session.session_sampling_params)
    with rollout_scope(args, 1) if batch_parent else tracing.stage(args, "custom.prepare", step=1):
        agent.record_step(1)
        agent.record_step(1)
        agent.finish(success=True, observation=session.observation)
    parent_name = "rl.rollout.generate" if batch_parent else "custom.prepare"
    roots = {attrs(s)["rl.step.id"]: s for s in spans(root, parent_name)}
    (detail,) = spans(root, "rl.rollout.sample")
    assert detail["parentSpanId"] == roots["0"]["spanId"]
    assert not detail.get("links")
    assert "rl.batch.id" not in attrs(detail)
    assert "rl.sample.memberships" not in attrs(detail)
    assert attrs(detail)["rl.step.id"] == "1"
    validate(root)


def test_role_startup_across_threads_and_replacement_processes(run):
    from concurrent.futures import ThreadPoolExecutor

    from relax.utils import rl_service_trace as lifecycle

    args, root = run
    args.resource = {"actor": (1, 4), "rollout": (1, 4)}
    with tracing.iteration_context(1), tracing.stage(args, "rl.actor.train_step"):
        with lifecycle.operation(args, "rl.service.startup"):

            def allocate(role):
                return role, None, "no placement group" if role == "rollout" else None

            with ThreadPoolExecutor(max_workers=2) as pool:
                prepare = lifecycle.phase_task(args, "allocate resources", allocate)
                assert list(pool.map(prepare, args.resource))[-1][2] == "no placement group"
                start = lifecycle.phase_task(
                    args, "deploy", lambda role: (role, lifecycle.deployment_config(args, role), None)
                )
                _, bound, _ = pool.submit(start, "actor").result()

    # Serve retains the bound arguments across constructor retries and process replacements.
    program = """
import json, os, sys
from argparse import Namespace
from relax.utils.rl_service_trace import trace_replica_init
from relax.utils.rl_tracing import stage

class Replica:
    @trace_replica_init
    def __init__(self, config):
        if sys.argv[2] == "kill":
            os._exit(9)
        if sys.argv[2] == "raise":
            raise RuntimeError("constructor failed")

Replica(Namespace(**json.loads(sys.argv[1])))
with stage(None, "replica.after_init"):
    pass
"""
    for mode, code in (("kill", 9), ("raise", 1), ("ready", 0)):
        result = subprocess.run([sys.executable, "-c", program, json.dumps(vars(bound)), mode], capture_output=True)
        assert result.returncode == code, result.stderr
    records = spans(root)
    (train,) = [s for s in records if s["name"] == "rl.actor.train_step"]
    (startup,) = [s for s in records if s["name"] == "start services"]
    (start,) = [s for s in records if s["name"] == "start actor"]
    prepare = [s for s in records if s["name"] == "rl.service.prepare"]
    assert not startup.get("parentSpanId") and train["traceId"] != startup["traceId"]
    assert all(
        s["parentSpanId"] == startup["spanId"] and s["traceId"] == startup["traceId"] for s in [*prepare, start]
    )
    assert next(s for s in prepare if attrs(s)["rl.service.role"] == "rollout")["status"]["code"] == 2
    assert attrs(start)["rl.process.role"] == "driver" and attrs(start)["rl.service.gpus"] == "4"
    assert attrs(start)["rl.process.group"] == "driver"
    inits = [s for s in records if s["name"] == "init actor_service"]
    assert not any(s["name"].startswith("enter ") for s in records)
    assert len(inits) == len({s["traceId"] for s in inits}) == 2
    assert {s.get("status", {}).get("code", 0) for s in inits} == {0, 2}
    assert all(attrs(s)["rl.process.role"] == "actor_service" for s in inits)
    assert all(attrs(s)["rl.process.group"] == "actor" for s in inits)
    assert all(attrs(s)["rl.service.deployment.id"] == start["spanId"] for s in inits)
    assert all(s["links"][0]["spanId"] == start["spanId"] for s in inits)
    (after_init,) = [s for s in records if s["name"] == "replica.after_init"]
    assert attrs(after_init)["rl.process.role"] == "actor_service"
    assert attrs(after_init)["rl.process.group"] == "actor"
    assert all("rl.step.id" not in attrs(s) for s in records if s is not train)
    assert all(attrs(s)["rl.level"] == "1" for s in records if s is not train and s is not after_init)
    assert not hasattr(args, "_rl_service_deployment")


def test_native_megatron_step_inherits_rank_local_training_window(run, monkeypatch):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from relax.backends.megatron import telemetry
    from relax.utils import rl_train_trace as train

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
    monkeypatch.setattr(telemetry, "flush", lambda: None)
    previous = trace.get_current_span()

    @train.training_rpc
    def execute(owner, rollout_id):
        with train.window(args, "reference", rollout_id, name="rl.reference.forward"):
            with tracer.start_as_current_span("megatron.microbatch.forward"):
                pass
        with tracer.start_as_current_span("between_phases"):
            pass
        with train.window(args, "actor", rollout_id):
            with telemetry.observe_step(rollout_id, 0, "actor"):
                with tracer.start_as_current_span("megatron.microbatch.backward"):
                    raise RuntimeError("failed backward")

    with tracing.stage(args, "rl.actor.train_step") as dispatch:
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
    (reference,) = spans(root, "rl.reference.forward")
    assert attrs(reference)["rl.level"] == "1"
    for child, parent in ((native["megatron.microbatch.forward"], reference), (native["between_phases"], rank)):
        assert child.parent is not None
        assert f"{child.context.trace_id:032x}" == parent["traceId"]
        assert f"{child.parent.span_id:016x}" == parent["spanId"]
    assert trace.get_current_span() is previous
    assert train.current_window_span() is None
    with telemetry.observe_step(3, 0, "actor"):
        pass
    expected_parent = previous.get_span_context() if previous.get_span_context().is_valid else None
    assert exporter.get_finished_spans()[-1].parent == expected_parent
    provider.shutdown()


@pytest.mark.parametrize("relax_enabled", [True, False])
def test_native_megatron_resource_preserves_lens_identity(run, monkeypatch, relax_enabled):
    from relax.backends.megatron import telemetry

    args, _ = run
    args.rank, args.world_size = 3, 4
    args.tensor_model_parallel_size = args.pipeline_model_parallel_size = 1
    args.context_parallel_size = args.expert_model_parallel_size = 1
    monkeypatch.setenv("MEGATRON_OTEL_ENABLED", "1")
    monkeypatch.setenv("RL_LENS_ENABLED", str(int(relax_enabled)))
    monkeypatch.setattr(sdk_tracing, "_PROCESS_ROLE", None)
    tracing.set_process_role("actor_rank", group="actor")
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
    assert resource["relax.run.id"] == "explicit-lens-id"
    assert ("rl.run.id" in resource) is relax_enabled
    assert ("rl.process.role" in resource) is relax_enabled
    assert ("rl.process.group" in resource) is relax_enabled
    if relax_enabled:
        assert resource["rl.run.id"] == tracing.run_id(args)
        assert resource["rl.process.role"] == "actor_rank"
        assert resource["rl.process.group"] == "actor"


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
    monkeypatch.setenv("MEGATRON_OTEL_ENABLED", "1")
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
