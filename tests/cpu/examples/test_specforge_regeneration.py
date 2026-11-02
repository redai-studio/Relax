# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU regression for regeneration, durable recovery and capture contracts."""

import asyncio
import copy
import importlib.util
import json
import os
import sqlite3
import string
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from examples.specforge.capture.data import render_corpus, validate_preformatted
from examples.specforge.corpus import normalize_row, validate_canonical_row
from examples.specforge.prepare_data import prepare_data
from examples.specforge.regen.adapter import ModelAdapter, RejectedCompletion
from examples.specforge.regen.config import GenerationConfig
from examples.specforge.regen.events import generation_events
from examples.specforge.regen.managed import GenerationServerError, ServerConfig
from examples.specforge.regen.runner import regenerate
from examples.specforge.regen.state import RunState


QWEN_TEMPLATE = """{%- for message in messages %}
{{- '<|im_start|>' + ('user' if message.role == 'tool' else message.role) + '\n' }}
{%- if message.role == 'assistant' %}
{{- '<think>\n' + (message.reasoning_content or '') + '\n</think>\n\n' }}
{%- endif %}
{%- if message.role == 'tool' %}{{- '<tool_response>\n' }}{%- endif %}
{{- message.content }}
{%- if message.tool_calls %}{{- '<tool_call>' + (message.tool_calls|tojson) + '</tool_call>' }}{%- endif %}
{%- if message.role == 'tool' %}{{- '\n</tool_response>' }}{%- endif %}
{{- '<|im_end|>\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n<think>\n' }}
{%- if not enable_thinking %}{{- '\n</think>\n\n' }}{%- endif %}
{%- endif %}"""


@pytest.fixture(autouse=True)
def managed_server(monkeypatch):
    servers = []

    class Server:
        url = "http://test"
        headers = {}

        def __init__(self, *args):
            self.urls = (
                [self.url] if args[1].num_replicas == 1 else [f"http://test-{i}" for i in range(args[1].num_replicas)]
            )
            self.closed = False
            self.failed = False
            servers.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self.closed = True

        async def check_health(self):
            if self.failed:
                raise GenerationServerError("target exited")

        async def monitor(self):
            while True:
                await self.check_health()
                await asyncio.sleep(0.001)

    monkeypatch.setattr("examples.specforge.regen.runner.ManagedGeneration", Server)
    return servers


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    symbols = list(dict.fromkeys(["[UNK]", *string.printable, *"｜▁"]))
    backend = Tokenizer(models.WordLevel({symbol: index for index, symbol in enumerate(symbols)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"],
        chat_template=QWEN_TEMPLATE,
    )


@pytest.fixture
def config():
    return GenerationConfig("qwen-dflash", "target-snapshot", "checkpoint-1", max_new_tokens=128, max_length=4096)


@pytest.fixture
def encoding_path():
    model = os.environ.get("SPECFORGE_TEST_MODEL_PATH")
    if model:
        path = Path(model) / "encoding" / "encoding_dsv4.py"
    else:
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            pytest.skip("DSv4 reference encoder needs SGLang or SPECFORGE_TEST_MODEL_PATH (CPU only)")
        path = Path(spec.origin).parent / "srt" / "entrypoints" / "openai" / "encoding_dsv4.py"
    if not path.is_file():
        pytest.skip("DSv4 reference encoding_dsv4.py is unavailable (CPU only)")
    return str(path)


def source(row_id="one", question="question"):
    return normalize_row(
        {
            "id": row_id,
            "metadata": {"origin": "test"},
            "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": "old answer"}],
        },
        "openai-chat",
    )


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def response_body(text="reason\n</think>\n\nanswer<|im_end|>", finish="stop", prompt_tokens=0):
    return {
        "text": text,
        "meta_info": {"finish_reason": {"type": finish}, "completion_tokens": 10, "prompt_tokens": prompt_tokens},
    }


def make_event(row, config, adapter):
    _, event, skipped = next(generation_events(row, config, "run"))
    assert skipped is None
    return adapter.prepare_event(event)


def test_regeneration_events_keep_original_history_and_only_current_learn(config):
    row = source()
    row["messages"][1]["content"] = "<think>history reason</think>original answer"
    row["messages"].extend(
        [
            {"role": "user", "content": "follow up", "learn": False},
            {"role": "assistant", "content": "original second", "learn": True},
        ]
    )
    original = copy.deepcopy(row)
    events = list(generation_events(row, config, "run"))
    assert len(events) == 2 and events[0][0] != events[1][0]
    history = events[1][1]["messages"]
    assert history[1]["content"] == "original answer"
    assert "reasoning_content" not in history[1]
    assert not any(message["learn"] for message in history)
    assert events[1][1]["metadata"]["origin"] == "test"
    assert row == original
    preserved = list(generation_events(row, replace(config, history_reasoning="preserve"), "run"))
    assert preserved[1][1]["messages"][1]["reasoning_content"] == "history reason"


@pytest.mark.parametrize("reasoning", ["save", "disable"])
def test_regeneration_qwen_roundtrip_and_capture(config, tokenizer, tmp_path, reasoning):
    config = replace(config, reasoning=reasoning)
    adapter = ModelAdapter(config, tokenizer)
    event = make_event(source(), config, adapter)
    prompt, ids = adapter.prompt(event)
    completion = "reason\n</think>\n\nanswer<|im_end|>" if reasoning == "save" else "answer<|im_end|>"
    canonical, rendered = adapter.complete(event, prompt, ids, response_body(completion, prompt_tokens=len(ids)))
    validate_canonical_row(canonical)
    assert [m["learn"] for m in canonical["messages"]] == [False, True]
    assert bool(canonical["messages"][-1].get("reasoning_content")) == (reasoning == "save")
    source_path, output = tmp_path / "canonical.jsonl", tmp_path / "rendered.jsonl"
    write_rows(source_path, [canonical])
    report = render_corpus(str(source_path), str(output), tokenizer, adapter.renderer)
    assert read_rows(output)[0]["text"] == rendered["text"]
    assert report["supervised_tokens"] >= rendered["supervised_tokens"]
    assert all(a >= len(prompt) and b <= len(prompt) + len(completion) for a, b in rendered["loss_spans"])
    write_rows(output, [rendered])
    assert rendered["supervised_tokens"] == validate_preformatted(str(output), tokenizer)["supervised_tokens"]


@pytest.mark.parametrize("reasoning", ["save", "disable"])
@pytest.mark.parametrize("with_tools", [False, True])
def test_regeneration_dspark_reference_prefix_and_mask(config, tokenizer, encoding_path, reasoning, with_tools):
    config = replace(config, profile="deepseek-v4-dspark", reasoning=reasoning)
    adapter = ModelAdapter(config, tokenizer, encoding_path)
    row = source()
    if with_tools:
        row["tools"] = [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
        ]
        row["messages"][1].update(
            content="", tool_calls=[{"id": "c", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
        )
        row["messages"].extend(
            [
                {"role": "tool", "tool_call_id": "c", "content": "tool result", "learn": False},
                {"role": "assistant", "content": "old final", "learn": True},
            ]
        )
    events = list(generation_events(row, config, "run"))
    if with_tools:
        assert "tool_call_target" in events[0][2]
    event = adapter.prepare_event(events[-1][1])
    prompt, ids = adapter.prompt(event)
    text = ("reason</think>" if reasoning == "save" else "") + "answer<｜end▁of▁sentence｜>"
    canonical, rendered = adapter.complete(event, prompt, ids, response_body(text, prompt_tokens=len(ids)))
    assert rendered["text"] == prompt + text
    learned = "".join(rendered["text"][a:b] for a, b in rendered["loss_spans"])
    assert "answer" in learned and "question" not in learned and "tool result" not in learned
    assert sum(m["learn"] for m in canonical["messages"]) == 1
    if with_tools:
        assert canonical["messages"][1]["tool_calls"] == row["messages"][1]["tool_calls"]


@pytest.mark.parametrize(
    "body,match",
    [
        (response_body(finish="abort"), "incomplete_generation"),
        (response_body("answer"), "missing_eos"),
        (response_body("unclosed<|im_end|>"), "missing_reasoning"),
        (response_body("</think>\n\nanswer<|im_end|>"), "missing_reasoning"),
        (response_body("reason\n</think>\n\n<tool_call>{}</tool_call><|im_end|>"), "generated_tool_call"),
    ],
)
def test_regeneration_rejects_incomplete_or_invalid_outputs(config, tokenizer, body, match):
    adapter = ModelAdapter(config, tokenizer)
    event = make_event(source(), config, adapter)
    prompt, ids = adapter.prompt(event)
    with pytest.raises(RejectedCompletion, match=match):
        adapter.complete(event, prompt, ids, {**body, "meta_info": {**body["meta_info"], "prompt_tokens": len(ids)}})


def test_regeneration_checks_context_before_request_and_separates_penalties(config, tokenizer):
    adapter = ModelAdapter(replace(config, max_length=150), tokenizer)
    event = make_event(source(question="long " * 50), config, adapter)
    with pytest.raises(RejectedCompletion, match="context_budget"):
        adapter.prompt(event)
    config = replace(config, repetition_penalty=1.2, presence_penalty=0.3)
    params = config.sampling_params("1" * 64, prompt_tokens=32)
    assert params["repetition_penalty"] == 1.2 and params["presence_penalty"] == 0.3
    assert params["skip_special_tokens"] is False and params["no_stop_trim"] is True
    assert params["sampling_seed"] == config.sampling_params("1" * 64, prompt_tokens=32)["sampling_seed"]
    assert params["sampling_seed"] != config.sampling_params("2" * 64, prompt_tokens=32)["sampling_seed"]


@pytest.mark.parametrize("fixed_budget", [None, 128])
@pytest.mark.parametrize("reasoning", ["save", "disable"])
async def test_regeneration_budgets_each_encoded_prompt_and_resumes(
    config, tokenizer, tmp_path, managed_server, fixed_budget, reasoning
):
    config = replace(config, max_new_tokens=fixed_budget, reasoning=reasoning)
    adapter = ModelAdapter(config, tokenizer)
    canonical, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(canonical, [source("short", "hi"), source("long", "longer " * 20), source("oversize", "x" * 4096)])
    budgets = []

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        payload = json.loads(request.content)
        prompt_length = len(payload["input_ids"])
        budget = payload["sampling_params"]["max_new_tokens"]
        assert budget == (fixed_budget if fixed_budget is not None else config.max_length - prompt_length - 8)
        budgets.append(budget)
        text = "answer<|im_end|>" if reasoning == "disable" else "reason\n</think>\n\nanswer<|im_end|>"
        return httpx.Response(200, json=response_body(text=text, prompt_tokens=prompt_length))

    kwargs = dict(transport=httpx.MockTransport(handler), concurrency=2)
    report = await regenerate(config, adapter, canonical, output, ServerConfig(tp_size=1), **kwargs)
    assert report["success"] == 2 and report["skipped"] == 1 and report["error"] == 0
    assert len(budgets) == 2
    assert (budgets[0] != budgets[1]) == (fixed_budget is None)
    assert (
        json.loads((output / "regen_state/manifest.json").read_text())["generation"]["max_new_tokens"] == fixed_budget
    )
    assert "context_budget" in (output / "regen_state/skipped.jsonl").read_text()
    assert validate_preformatted(str((output / (canonical.stem + "_regen.jsonl"))), tokenizer)["samples"] == 2
    await regenerate(config, adapter, canonical, output, ServerConfig(tp_size=1), resume=True, **kwargs)
    assert len(budgets) == 2 and len(managed_server) == 1
    changed = replace(config, max_new_tokens=128 if fixed_budget is None else None)
    with pytest.raises(ValueError, match="configuration"):
        await regenerate(
            changed,
            ModelAdapter(changed, tokenizer),
            canonical,
            output,
            ServerConfig(tp_size=1),
            resume=True,
            **kwargs,
        )
    assert len(managed_server) == 1


@pytest.mark.parametrize("remaining", [-1, 0, 1])
def test_regeneration_auto_budget_boundary_uses_rendered_prefix(config, tokenizer, remaining):
    config = replace(config, max_new_tokens=None)
    adapter = ModelAdapter(config, tokenizer)
    event = make_event(source(), config, adapter)
    _, ids = adapter.prompt(event)
    config = replace(config, max_length=len(ids) + 8 + remaining)
    adapter = ModelAdapter(config, tokenizer)
    if remaining < 1:
        with pytest.raises(RejectedCompletion, match="context_budget"):
            adapter.prompt(event)
    else:
        _, ids = adapter.prompt(event)
        assert config.sampling_params("1" * 64, prompt_tokens=len(ids))["max_new_tokens"] == 1


async def test_regeneration_prepare_http_capture_and_resume(config, tokenizer, tmp_path):
    raw, canonical, output = tmp_path / "raw.jsonl", tmp_path / "canonical.jsonl", tmp_path / "run"
    rows = [source("a", "first"), source("b", "second")]
    write_rows(raw, rows)
    prepare_data(raw, canonical, input_format="openai-chat")
    adapter = ModelAdapter(config, tokenizer)
    calls = []
    completion_order = []

    async def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        payload = json.loads(request.content)
        prompt = tokenizer.decode(payload["input_ids"])
        calls.append(prompt)
        if "first" in prompt:
            await asyncio.sleep(0.01)
        completion_order.append("first" if "first" in prompt else "second")
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    kwargs = dict(transport=httpx.MockTransport(handler), concurrency=2)
    report = await regenerate(config, adapter, canonical, output, ServerConfig(tp_size=1), **kwargs)
    assert report["success"] == 2 and completion_order == ["second", "first"]
    result = read_rows(output / "regen_state/dataset.jsonl")
    assert [r["metadata"]["specforge_regen"]["source_id"] for r in result] == ["a", "b"]
    audit = tmp_path / "recaptured.jsonl"
    render_corpus(str(output / "regen_state/dataset.jsonl"), str(audit), tokenizer, adapter.renderer)
    assert [r["text"] for r in read_rows(audit)] == [
        r["text"] for r in read_rows((output / (canonical.stem + "_regen.jsonl")))
    ]
    assert validate_preformatted(str((output / (canonical.stem + "_regen.jsonl"))), tokenizer)["samples"] == 2
    before = (output / "regen_state/dataset.jsonl").read_bytes()
    write_rows(canonical, list(reversed(read_rows(canonical))))
    await regenerate(config, adapter, canonical, output, ServerConfig(tp_size=1), resume=True, **kwargs)
    assert len(calls) == 2 and (output / "regen_state/dataset.jsonl").read_bytes() == before


async def test_regeneration_restart_retries_running_identity_without_duplicate_success(config, tokenizer, tmp_path):
    canonical, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(canonical, [source("a", "first"), source("b", "second")])
    adapter = ModelAdapter(config, tokenizer)
    second_done = asyncio.Event()

    async def interrupted(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        prompt = tokenizer.decode(json.loads(request.content)["input_ids"])
        if "first" in prompt:
            await asyncio.Event().wait()
        second_done.set()
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    task = asyncio.create_task(
        regenerate(
            config,
            adapter,
            canonical,
            output,
            ServerConfig(tp_size=1),
            concurrency=2,
            transport=httpx.MockTransport(interrupted),
        )
    )
    await asyncio.wait_for(second_done.wait(), 5)
    # The mock returns without another await, so the successful result is committed.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with sqlite3.connect(output / "regen_state/state.sqlite3") as db:
        assert dict(db.execute("SELECT status, COUNT(*) FROM events GROUP BY status")) == {"running": 1, "success": 1}
    calls = []

    def resumed(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        calls.append(tokenizer.decode(json.loads(request.content)["input_ids"]))
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    report = await regenerate(
        config,
        adapter,
        canonical,
        output,
        ServerConfig(tp_size=1),
        resume=True,
        transport=httpx.MockTransport(resumed),
    )
    assert report["success"] == 2 and len(calls) == 1 and "first" in calls[0]
    assert len({r["id"] for r in read_rows(output / "regen_state/dataset.jsonl")}) == 2


async def test_regeneration_errors_require_explicit_retry_and_skips_stay_excluded(config, tokenizer, tmp_path):
    canonical, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(canonical, [source("a", "first"), source("b", "second")])
    adapter = ModelAdapter(config, tokenizer)
    failing = True
    calls = []

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        prompt = tokenizer.decode(json.loads(request.content)["input_ids"])
        calls.append(prompt)
        if "second" in prompt:
            return httpx.Response(
                200, json=response_body(finish="abort", prompt_tokens=len(json.loads(request.content)["input_ids"]))
            )
        if failing:
            return httpx.Response(400, json={"error": "bad request"})
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    kwargs = dict(transport=httpx.MockTransport(handler))
    report = await regenerate(config, adapter, canonical, output, ServerConfig(tp_size=1), **kwargs)
    assert report["error"] == report["skipped"] == 1
    await regenerate(config, adapter, canonical, output, ServerConfig(tp_size=1), resume=True, **kwargs)
    assert len(calls) == 2
    failing = False
    report = await regenerate(
        config, adapter, canonical, output, ServerConfig(tp_size=1), resume=True, retry_errors=True, **kwargs
    )
    assert report["success"] == report["skipped"] == 1 and report["error"] == 0 and len(calls) == 3


def test_regeneration_state_rejects_conflicts_and_duplicate_sources(config, tmp_path):
    path = tmp_path / "input.jsonl"
    row = source()
    write_rows(path, [row])
    state = RunState(tmp_path / "run", {"generation": config.identity()}, resume=False)
    try:
        state.import_sources(path, config)
        with pytest.raises(BlockingIOError):
            RunState(tmp_path / "run", {"generation": config.identity()}, resume=True)
        write_rows(path, [row, row])
        with pytest.raises(ValueError, match="Duplicate source"):
            state.import_sources(path, config)
        row["messages"][0]["content"] = "changed"
        write_rows(path, [row])
        with pytest.raises(ValueError, match="Source changed"):
            state.import_sources(path, config)
    finally:
        state.close()
    with pytest.raises(ValueError, match="configuration"):
        RunState(tmp_path / "run", {"generation": replace(config, seed=43).identity()}, resume=True)


async def test_regeneration_refuses_wrong_target_before_generation(config, tokenizer, tmp_path):
    source_path = tmp_path / "source.jsonl"
    write_rows(source_path, [source()])
    requests = []

    def handler(request):
        requests.append(request.url.path)
        return httpx.Response(200, json={"model_path": "different-checkpoint"})

    with pytest.raises(GenerationServerError, match="different model_path"):
        await regenerate(
            config,
            ModelAdapter(config, tokenizer),
            source_path,
            tmp_path / "run",
            ServerConfig(tp_size=1),
            transport=httpx.MockTransport(handler),
        )
    assert requests == ["/get_model_info"]


def test_regeneration_qwen_preserves_generated_trailing_newline(config, tokenizer):
    adapter = ModelAdapter(config, tokenizer)
    event = make_event(source(), config, adapter)
    prompt, ids = adapter.prompt(event)
    canonical, rendered = adapter.complete(
        event, prompt, ids, response_body("reason\n</think>\n\nanswer\n<|im_end|>", prompt_tokens=len(ids))
    )
    assert canonical["messages"][-1]["content"] == "answer\n"
    assert "answer\n<|im_end|>" in rendered["text"]


def test_regeneration_accepts_matching_partial_template_settings(config, tokenizer):
    adapter = ModelAdapter(config, tokenizer)
    row = source()
    row["metadata"]["apply_chat_template_kwargs"] = {"enable_thinking": True}
    event = make_event(row, config, adapter)
    assert event["metadata"]["apply_chat_template_kwargs"] == adapter.template_kwargs
    assert row["metadata"]["apply_chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.parametrize("overrides", [{"enable_thinking": False}, {"add_generation_prompt": False}])
def test_regeneration_rejects_conflicting_template_settings(config, tokenizer, overrides):
    row = source()
    row["metadata"]["apply_chat_template_kwargs"] = overrides
    with pytest.raises(ValueError, match="conflict"):
        make_event(row, config, ModelAdapter(config, tokenizer))


@pytest.mark.parametrize("reported", [None, 1, "10"])
def test_regeneration_rejects_server_prompt_truncation(config, tokenizer, reported):
    adapter = ModelAdapter(config, tokenizer)
    event = make_event(source(), config, adapter)
    prompt, ids = adapter.prompt(event)
    with pytest.raises(RejectedCompletion, match="server_prompt_mismatch"):
        adapter.complete(event, prompt, ids, response_body(prompt_tokens=reported))


@pytest.mark.parametrize("policy", ["preserve", "drop"])
@pytest.mark.parametrize("reasoning", ["save", "disable"])
@pytest.mark.parametrize("tool_boundary", [False, True])
def test_regeneration_qwen_history_gate_matches_generation_and_capture(
    config, tokenizer, policy, reasoning, tool_boundary
):
    # Exercise the legacy ns.last_query_index gate used in Qwen templates,
    # including the existing SFT patch's explicit preserve_thinking override.
    tokenizer.chat_template = (
        "{%- set ns = namespace(last_query_index=-1) %}"
        "{%- for message in messages %}"
        "{%- if message.role == 'user' %}{%- set ns.last_query_index = loop.index0 %}{%- endif %}"
        "{%- endfor %}"
        + QWEN_TEMPLATE.replace(
            "{{- '<think>\n' + (message.reasoning_content or '') + '\n</think>\n\n' }}",
            "{%- if loop.index0 > ns.last_query_index %}"
            "{{- '<think>\n' + (message.reasoning_content or '') + '\n</think>\n\n' }}"
            "{%- endif %}",
        )
    )
    row = source()
    row["messages"][1].update(reasoning_content="historical reasoning")
    row["messages"].extend(
        [
            {"role": "user", "content": "follow up", "learn": False},
            {"role": "assistant", "content": "old last", "learn": True},
        ]
    )
    if tool_boundary:
        row["messages"].insert(
            -1,
            {
                "role": "assistant",
                "content": "",
                "learn": False,
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
            },
        )
        row["messages"].insert(-1, {"role": "tool", "content": "tool result", "tool_call_id": "c", "learn": False})
    config = replace(config, history_reasoning=policy, reasoning=reasoning)
    adapter = ModelAdapter(config, tokenizer)
    event = adapter.prepare_event(list(generation_events(row, config, "run"))[-1][1])
    prompt, ids = adapter.prompt(event)
    assert ("historical reasoning" in prompt) == (policy == "preserve")
    text = ("reason\n</think>\n\n" if reasoning == "save" else "") + "answer<|im_end|>"
    _, rendered = adapter.complete(event, prompt, ids, response_body(text, prompt_tokens=len(ids)))
    learned = "".join(rendered["text"][a:b] for a, b in rendered["loss_spans"])
    assert "historical reasoning" not in learned and "tool result" not in learned


async def test_regeneration_retries_transient_http_errors_and_records_attempts(config, tokenizer, tmp_path):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source()])
    requests = []

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(503, json={"error": "temporarily unavailable"})
        return httpx.Response(200, json=response_body(prompt_tokens=len(requests[-1]["input_ids"])))

    report = await regenerate(
        config,
        ModelAdapter(config, tokenizer),
        path,
        output,
        ServerConfig(tp_size=1),
        transport=httpx.MockTransport(handler),
    )
    assert report["success"] == 1 and requests[0] == requests[1]
    with sqlite3.connect(output / "regen_state/state.sqlite3") as db:
        assert db.execute("SELECT attempts FROM events").fetchone()[0] == 2


async def test_regeneration_invalidates_report_before_retry_transaction(config, tokenizer, tmp_path, monkeypatch):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source()])

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        return httpx.Response(400, json={"error": "invalid"})

    adapter = ModelAdapter(config, tokenizer)
    transport = httpx.MockTransport(handler)
    await regenerate(config, adapter, path, output, ServerConfig(tp_size=1), transport=transport)
    assert (output / "regen_state/report.json").exists()

    def interrupted_retry(self):
        assert not (output / "regen_state/report.json").exists()
        raise RuntimeError("interrupted")

    monkeypatch.setattr(RunState, "retry_errors", interrupted_retry)
    with pytest.raises(RuntimeError, match="interrupted"):
        await regenerate(
            config,
            adapter,
            path,
            output,
            ServerConfig(tp_size=1),
            resume=True,
            retry_errors=True,
            transport=transport,
        )
    assert not (output / "regen_state/report.json").exists()


async def test_regeneration_server_failure_preserves_success_and_resumes_by_identity(
    config,
    tokenizer,
    tmp_path,
    managed_server,
):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    rows = [source("a", "first"), source("b", "second")]
    write_rows(path, rows)
    requests = []
    fail = True

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        payload = json.loads(request.content)
        prompt = tokenizer.decode(payload["input_ids"])
        requests.append(prompt)
        if fail and "second" in prompt:
            managed_server[-1].failed = True
            raise httpx.ConnectError("target died", request=request)
        return httpx.Response(200, json=response_body(prompt_tokens=len(payload["input_ids"])))

    adapter = ModelAdapter(config, tokenizer)
    kwargs = {"transport": httpx.MockTransport(handler), "concurrency": 1}
    with pytest.raises(GenerationServerError, match="target exited"):
        await regenerate(config, adapter, path, output, ServerConfig(1), **kwargs)
    assert managed_server[-1].closed
    assert not (output / "regen_state/report.json").exists()
    with sqlite3.connect(output / "regen_state/state.sqlite3") as db:
        assert db.execute("SELECT status FROM events ORDER BY ordinal").fetchall() == [("success",), ("running",)]
    fail = False
    write_rows(path, rows[::-1])
    report = await regenerate(config, adapter, path, output, ServerConfig(1), resume=True, **kwargs)
    assert report["success"] == 2
    assert sum("first" in prompt for prompt in requests) == 1
    assert sum("second" in prompt for prompt in requests) == 2
    count = len(managed_server)
    await regenerate(config, adapter, path, output, ServerConfig(1), resume=True, **kwargs)
    assert len(managed_server) == count  # No Ray/model startup for a completed run.


async def test_regeneration_waits_for_cancelled_workers_before_closing_server(
    config,
    tokenizer,
    tmp_path,
    managed_server,
):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source()])
    cleaned = False

    async def handler(request):
        nonlocal cleaned
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        managed_server[-1].failed = True
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            assert not managed_server[-1].closed
            cleaned = True

    with pytest.raises(GenerationServerError, match="target exited"):
        await regenerate(
            config,
            ModelAdapter(config, tokenizer),
            path,
            output,
            ServerConfig(1),
            transport=httpx.MockTransport(handler),
        )
    assert cleaned and managed_server[-1].closed
    assert not (output / "regen_state/report.json").exists()


async def test_regeneration_skipped_input_never_starts_target(config, tokenizer, tmp_path, managed_server):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    row = source()
    row["messages"][-1]["learn"] = False
    write_rows(path, [row])
    report = await regenerate(config, ModelAdapter(config, tokenizer), path, output, ServerConfig(1))
    assert report["skipped"] == 1
    assert managed_server == []


@pytest.mark.parametrize(
    "change", ["duplicate", "add", "remove", "content", "namespace", "config", "tokenizer", "template"]
)
async def test_resume_rejects_identity_changes_before_starting_target(
    config, tokenizer, tmp_path, managed_server, change
):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    rows = [source("a"), source("b")]
    write_rows(path, rows)

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    transport = httpx.MockTransport(handler)
    await regenerate(config, ModelAdapter(config, tokenizer), path, output, ServerConfig(1), transport=transport)
    original = {name: (output / "regen_state" / name).read_bytes() for name in ("dataset.jsonl", "report.json")}
    server_count = len(managed_server)
    if change == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif change == "add":
        rows.append(source("c"))
    elif change == "remove":
        rows.pop()
    elif change == "content":
        rows[0]["messages"][0]["content"] = "changed question"
    elif change == "namespace":
        rows[0]["metadata"]["source_dataset"] = "different source"
    elif change == "config":
        config = replace(config, seed=config.seed + 1)
    elif change == "tokenizer":
        tokenizer.add_tokens(["new-vocabulary-entry"])
    else:
        tokenizer.chat_template += "\n"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        await regenerate(
            config, ModelAdapter(config, tokenizer), path, output, ServerConfig(1), resume=True, transport=transport
        )
    assert len(managed_server) == server_count
    assert {name: (output / "regen_state" / name).read_bytes() for name in original} == original


def test_initial_source_import_is_atomic_and_can_resume_after_validation_failure(config, tmp_path):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    rows = [source("a"), source("b")]
    path.write_text(json.dumps(rows[0]) + "\n{invalid-json\n")
    state = RunState(output, {"generation": config.identity()}, resume=False)
    try:
        with pytest.raises(ValueError):
            state.import_sources(path, config)
        assert state.db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0
        assert state.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
        assert state.db.execute("SELECT 1 FROM settings WHERE key='initialized'").fetchone() is None
    finally:
        state.close()
    write_rows(path, rows[::-1])
    resumed = RunState(output, {"generation": config.identity()}, resume=True)
    try:
        resumed.import_sources(path, config)
        assert resumed.db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 2
        assert resumed.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    finally:
        resumed.close()


async def test_resume_republishes_failed_export_without_regenerating(
    config, tokenizer, tmp_path, monkeypatch, managed_server
):
    from examples.specforge.regen import state as state_module

    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    rows = [source("a"), source("b")]
    write_rows(path, rows)
    requests = []

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(200, json=response_body(prompt_tokens=len(payload["input_ids"])))

    original_export = state_module.atomic_jsonl

    def failed_export(destination, rows):
        if destination.name == "input_regen.jsonl":
            raise OSError("disk unavailable")
        original_export(destination, rows)

    adapter = ModelAdapter(config, tokenizer)
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(state_module, "atomic_jsonl", failed_export)
    with pytest.raises(OSError, match="disk unavailable"):
        await regenerate(config, adapter, path, output, ServerConfig(1), transport=transport)
    assert not (output / "regen_state/report.json").exists() and managed_server[-1].closed
    server_count = len(managed_server)
    monkeypatch.setattr(state_module, "atomic_jsonl", original_export)
    write_rows(path, rows[::-1])
    report = await regenerate(config, adapter, path, output, ServerConfig(1), resume=True, transport=transport)
    assert report["success"] == 2 and len(requests) == 2 and len(managed_server) == server_count
    assert [
        r["metadata"]["specforge_regen"]["source_id"] for r in read_rows(output / "regen_state/dataset.jsonl")
    ] == [
        "a",
        "b",
    ]


async def test_local_rejections_yield_to_cancellation(config, tokenizer, tmp_path, monkeypatch, managed_server):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source(str(index)) for index in range(100)])
    adapter = ModelAdapter(config, tokenizer)
    rejected = 0
    first_row = asyncio.Event()

    def reject(event):
        nonlocal rejected
        rejected += 1
        first_row.set()
        raise RejectedCompletion("context_budget")

    def handler(request):
        assert request.url.path == "/get_model_info"
        return httpx.Response(200, json={"model_path": config.target_model_path})

    monkeypatch.setattr(adapter, "prompt", reject)
    task = asyncio.create_task(
        regenerate(
            config, adapter, path, output, ServerConfig(1), concurrency=1, transport=httpx.MockTransport(handler)
        )
    )
    await asyncio.wait_for(first_row.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert 0 < rejected < 100 and managed_server[-1].closed
    with sqlite3.connect(output / "regen_state/state.sqlite3") as db:
        assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 100
        assert db.execute("SELECT COUNT(*) FROM events WHERE status IN ('pending', 'running')").fetchone()[0] > 0


async def test_replica_pool_bounds_requests_and_resumes_with_new_topology(config, tokenizer, tmp_path, managed_server):
    canonical, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(canonical, [source(str(i), f"question-{i}") for i in range(12)])
    adapter = ModelAdapter(config, tokenizer)
    active, maximum, calls = {}, {}, []

    async def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        host = request.url.host
        calls.append(host)
        active[host] = active.get(host, 0) + 1
        maximum[host] = max(maximum.get(host, 0), active[host])
        await asyncio.sleep(0.001 if host == "test-0" else 0.02)
        active[host] -= 1
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    report = await regenerate(
        config,
        adapter,
        canonical,
        output,
        ServerConfig(1, num_replicas=2),
        concurrency=4,
        transport=httpx.MockTransport(handler),
    )
    assert report["success"] == 12
    assert set(calls) == {"test-0", "test-1"}
    assert max(maximum.values()) <= 2 and calls.count("test-0") > calls.count("test-1")
    assert validate_preformatted(str((output / (canonical.stem + "_regen.jsonl"))), tokenizer)["samples"] == 12
    assert [
        row["metadata"]["specforge_regen"]["source_id"] for row in read_rows(output / "regen_state/dataset.jsonl")
    ] == [str(i) for i in range(12)]
    before = (output / (canonical.stem + "_regen.jsonl")).read_bytes()
    await regenerate(
        config,
        adapter,
        canonical,
        output,
        ServerConfig(1, num_replicas=3),
        concurrency=6,
        resume=True,
        transport=httpx.MockTransport(handler),
    )
    assert len(managed_server) == 1 and len(calls) == 12
    assert (output / (canonical.stem + "_regen.jsonl")).read_bytes() == before


async def test_all_replicas_are_validated_before_any_generation(config, tokenizer, tmp_path):
    canonical, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(canonical, [source()])
    calls = []

    async def handler(request):
        calls.append((request.url.host, request.url.path))
        model = config.target_model_path if request.url.host == "test-0" else "wrong-target"
        return httpx.Response(200, json={"model_path": model})

    with pytest.raises(GenerationServerError, match="different model_path"):
        await regenerate(
            config,
            ModelAdapter(config, tokenizer),
            canonical,
            output,
            ServerConfig(1, num_replicas=2),
            concurrency=2,
            transport=httpx.MockTransport(handler),
        )
    assert calls == [("test-0", "/get_model_info"), ("test-1", "/get_model_info")]
    assert not (output / "regen_state/report.json").exists()


async def test_pool_failure_preserves_completed_events_for_resume(config, tokenizer, tmp_path, managed_server):
    canonical, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(canonical, [source(str(i), f"question-{i}") for i in range(6)])
    adapter = ModelAdapter(config, tokenizer)
    completed = []
    failed = False

    async def handler(request):
        nonlocal failed
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        ids = json.loads(request.content)["input_ids"]
        prompt = tokenizer.decode(ids)
        if request.url.host == "test-1" and not failed:
            await asyncio.sleep(0.01)
            failed = True
            return httpx.Response(503)
        await asyncio.sleep(0.001)
        completed.append(prompt)
        return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))

    with pytest.raises(GenerationServerError, match="exhausted retries"):
        await regenerate(
            config,
            adapter,
            canonical,
            output,
            ServerConfig(1, num_replicas=2),
            concurrency=2,
            max_attempts=1,
            transport=httpx.MockTransport(handler),
        )
    assert managed_server[0].closed and completed
    assert not (output / "regen_state/report.json").exists()
    report = await regenerate(
        config,
        adapter,
        canonical,
        output,
        ServerConfig(1, num_replicas=3),
        concurrency=3,
        resume=True,
        transport=httpx.MockTransport(handler),
    )
    assert report["success"] == 6 and len(completed) == len(set(completed)) == 6
    assert managed_server[1].closed


@pytest.mark.parametrize("filename", ["part.001_prepared.jsonl", "dataset.jsonl"])
@pytest.mark.parametrize("output_mode", ["omitted", "input_directory", "separate_directory"])
async def test_regeneration_output_directory_controls_data_and_state(
    config, tokenizer, tmp_path, output_mode, managed_server, filename
):
    import hashlib

    path = tmp_path / filename
    output_arg = {"omitted": None, "input_directory": tmp_path, "separate_directory": tmp_path / "run with spaces"}[
        output_mode
    ]
    output = output_arg if output_arg is not None else path.parent
    write_rows(path, [source()])
    original = path.read_bytes()

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    report = await regenerate(
        config,
        ModelAdapter(config, tokenizer),
        path,
        output_arg,
        ServerConfig(1),
        transport=httpx.MockTransport(handler),
    )
    rendered = output / (path.stem + "_regen.jsonl")
    assert path.read_bytes() == original
    assert validate_preformatted(str(rendered), tokenizer)["samples"] == 1
    assert report["output_path"] == str(rendered)
    assert report["output_sha256"] == hashlib.sha256(rendered.read_bytes()).hexdigest()
    assert json.loads((output / "regen_state/report.json").read_text()) == report
    assert (output / "regen_state/state.sqlite3").is_file()
    assert (output / "regen_state/dataset.jsonl").is_file()
    if output / "dataset.jsonl" != path:
        assert not (output / "dataset.jsonl").exists()
    assert not (output / "rendered.jsonl").exists()
    assert not (output / "regen_state/rendered.jsonl").exists()

    assert not (output / "state").exists()
    if output_mode == "separate_directory":
        assert not (path.parent / rendered.name).exists()
        assert not (path.parent / "regen_state").exists()
    before = rendered.read_bytes()
    rendered.unlink()
    await regenerate(config, ModelAdapter(config, tokenizer), path, output_arg, ServerConfig(1), resume=True)
    assert rendered.read_bytes() == before and len(managed_server) == 1


@pytest.mark.parametrize("interrupt_migration", [False, True])
@pytest.mark.parametrize("legacy_layout", ["root", "state"])
async def test_regeneration_resumes_legacy_layout_without_regenerating(
    config, tokenizer, tmp_path, monkeypatch, managed_server, interrupt_migration, legacy_layout
):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source()])
    adapter = ModelAdapter(config, tokenizer)

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    transport = httpx.MockTransport(handler)
    await regenerate(config, adapter, path, output, ServerConfig(1), transport=transport)
    rendered = output / "input_regen.jsonl"
    legacy_dir = output if legacy_layout == "root" else output / "state"
    legacy_dir.mkdir(exist_ok=True)
    before = rendered.read_bytes()
    old_rendered = legacy_dir / "rendered.jsonl" if legacy_layout == "root" else path.with_name("input_regen.jsonl")
    rendered.replace(old_rendered)
    for artifact in (output / "regen_state").iterdir():
        artifact.replace(legacy_dir / artifact.name)
    (output / "regen_state").rmdir()
    # Version 1 had no output identity; version 2 points at the old sibling.
    report = json.loads((legacy_dir / "report.json").read_text())
    if legacy_layout == "root":
        report.pop("output_path")
        report.pop("output_sha256")
    else:
        report["output_path"] = str(old_rendered)
    (legacy_dir / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Run already exists"):
        await regenerate(config, adapter, path, output, ServerConfig(1), transport=transport)
    changed = replace(config, seed=config.seed + 1)
    with pytest.raises(ValueError, match="configuration"):
        await regenerate(changed, ModelAdapter(changed, tokenizer), path, output, ServerConfig(1), resume=True)
    assert (legacy_dir / "state.sqlite3").exists() and not rendered.exists()
    if interrupt_migration:
        original_replace = Path.replace

        def interrupted_replace(source_path, target):
            if source_path == legacy_dir / "state.sqlite3":
                raise OSError("migration interrupted")
            return original_replace(source_path, target)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "replace", interrupted_replace)
            with pytest.raises(OSError, match="migration interrupted"):
                await regenerate(config, adapter, path, output, ServerConfig(1), resume=True)
        assert (legacy_dir / "state.sqlite3").exists()
        assert not (output / "regen_state/state.sqlite3").exists()
    report = await regenerate(config, adapter, path, output, ServerConfig(1), resume=True)
    assert len(managed_server) == 1 and report["success"] == 1
    assert rendered.read_bytes() == before
    assert (output / "regen_state/state.sqlite3").exists()
    assert not (legacy_dir / "state.sqlite3").exists()
    assert not (legacy_dir / "report.json").exists()
    with sqlite3.connect(output / "regen_state/state.sqlite3") as connection:
        assert connection.execute("SELECT attempts FROM events").fetchone()[0] == 1


async def test_regeneration_serializes_same_output_across_run_directories(config, tokenizer, tmp_path, managed_server):
    path, output = tmp_path / "input.jsonl", tmp_path / "second"
    output.mkdir()
    rendered = output / "input_regen.jsonl"
    write_rows(path, [source()])
    owner = RunState(tmp_path / "first", {}, resume=False, rendered_path=rendered)
    try:
        with pytest.raises(BlockingIOError):
            await regenerate(config, ModelAdapter(config, tokenizer), path, tmp_path / "second", ServerConfig(1))
        assert not managed_server
    finally:
        owner.close()
    next_owner = RunState(tmp_path / "second", {}, resume=False, rendered_path=rendered)
    next_owner.close()
    assert rendered.with_name(f".{rendered.name}.lock").is_file()


@pytest.mark.parametrize("locations", [(".", "state"), (".", "regen_state"), ("state", "regen_state")])
def test_regeneration_refuses_ambiguous_legacy_and_current_ledgers(tmp_path, locations):
    import shutil

    original = tmp_path / "original"
    state = RunState(original, {}, resume=False)
    state.close()
    output = tmp_path / "run"
    for location in locations:
        target = output / location
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / "regen_state/state.sqlite3", target / "state.sqlite3")
    with pytest.raises(ValueError, match="Multiple regeneration ledgers"):
        RunState(output, {}, resume=True)


async def test_regeneration_atomic_publication_preserves_previous_file_and_recovers(
    config, tokenizer, tmp_path, monkeypatch, managed_server
):
    from examples.specforge.regen import state as state_module

    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    output.mkdir()
    rendered = output / "input_regen.jsonl"
    write_rows(path, [source()])
    rendered.write_text("previous complete output\n")
    adapter = ModelAdapter(config, tokenizer)

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        return httpx.Response(200, json=response_body(prompt_tokens=len(json.loads(request.content)["input_ids"])))

    original_replace = state_module.os.replace
    temporary = []

    def interrupted_replace(source_path, target):
        if target == rendered:
            temporary.append(Path(source_path))
            assert not (output / "regen_state/report.json").exists()
            raise OSError("publication interrupted")
        return original_replace(source_path, target)

    with monkeypatch.context() as patch:
        patch.setattr(state_module.os, "replace", interrupted_replace)
        with pytest.raises(OSError, match="publication interrupted"):
            await regenerate(config, adapter, path, output, ServerConfig(1), transport=httpx.MockTransport(handler))
    assert rendered.read_text() == "previous complete output\n"
    assert temporary and not any(item.exists() for item in temporary)
    assert not (output / "regen_state/report.json").exists()
    report = await regenerate(config, adapter, path, output, ServerConfig(1), resume=True)
    assert len(managed_server) == 1 and report["success"] == 1
    assert validate_preformatted(str(rendered), tokenizer)["samples"] == 1
    rendered.unlink()
    await regenerate(config, adapter, path, output, ServerConfig(1), resume=True)
    assert len(managed_server) == 1 and rendered.is_file()


@pytest.mark.parametrize("all_skipped", [False, True])
async def test_regeneration_unsuccessful_run_preserves_previously_published_output(
    config, tokenizer, tmp_path, all_skipped
):
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    output.mkdir()
    rendered = output / "input_regen.jsonl"
    write_rows(path, [source("a", "first"), source("b", "second")])
    rendered.write_text("previous complete output\n")

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        ids = json.loads(request.content)["input_ids"]
        if all_skipped:
            return httpx.Response(200, json=response_body(finish="abort", prompt_tokens=len(ids)))
        if "first" in tokenizer.decode(ids):
            return httpx.Response(400, json={"error": "bad request"})
        return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))

    report = await regenerate(
        config, ModelAdapter(config, tokenizer), path, output, ServerConfig(1), transport=httpx.MockTransport(handler)
    )
    assert (report["success"], report["error"], report["skipped"]) == ((0, 0, 2) if all_skipped else (1, 1, 0))
    assert "output_path" not in report and "output_sha256" not in report
    assert rendered.read_text() == "previous complete output\n"
    assert json.loads((output / "regen_state/report.json").read_text()) == report


async def test_regeneration_same_input_has_independent_explicit_output_directories(
    config, tokenizer, tmp_path, managed_server
):
    path = tmp_path / "input.jsonl"
    write_rows(path, [source()])
    both_started = asyncio.Event()
    requests = []

    async def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        ids = json.loads(request.content)["input_ids"]
        requests.append(ids)
        if len(requests) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), 5)
        return httpx.Response(200, json=response_body(prompt_tokens=len(ids)))

    outputs = [tmp_path / "model-a", tmp_path / "model-b"]
    adapter = ModelAdapter(config, tokenizer)
    reports = await asyncio.gather(
        *(
            regenerate(config, adapter, path, output, ServerConfig(1), transport=httpx.MockTransport(handler))
            for output in outputs
        )
    )
    assert len(managed_server) == 2 and all(server.closed for server in managed_server)
    for output, report in zip(outputs, reports, strict=True):
        assert report["output_path"] == str(output / "input_regen.jsonl")
        assert (output / "regen_state/state.sqlite3").is_file()
        assert validate_preformatted(report["output_path"], tokenizer)["samples"] == 1
    assert not path.with_name("input_regen.jsonl").exists()
    assert not (path.parent / "regen_state").exists()


@pytest.mark.parametrize("directory", ["state", "regen_state"])
async def test_regeneration_rejects_inputs_inside_state_directories_before_startup(
    config, tokenizer, tmp_path, managed_server, directory
):
    path = tmp_path / directory / "dataset.jsonl"
    path.parent.mkdir()
    write_rows(path, [source()])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="outside the regeneration state directory"):
        await regenerate(config, ModelAdapter(config, tokenizer), path, tmp_path, ServerConfig(1))
    assert not managed_server and path.read_bytes() == before


@pytest.mark.parametrize("explicit_output", [False, True])
async def test_regeneration_never_moves_a_legacy_export_used_as_input(
    config, tokenizer, tmp_path, managed_server, explicit_output
):
    output = tmp_path / "old-run"
    adapter = ModelAdapter(config, tokenizer)
    manifest = {
        "version": 2,
        "generation": config.identity(),
        "adapter": adapter.identity,
        "served_model_path": config.target_model_path,
    }
    state = RunState(output, manifest, resume=False)
    state.close()
    legacy = output / "state.sqlite3"
    (output / "regen_state/state.sqlite3").replace(legacy)
    (output / "regen_state").rmdir()
    source_path = output / "dataset.jsonl"
    write_rows(source_path, [source()])
    before = source_path.read_bytes()
    with pytest.raises(ValueError, match="Input is a legacy export"):
        await regenerate(
            config, adapter, source_path, output if explicit_output else None, ServerConfig(1), resume=True
        )
    assert not managed_server
    assert source_path.read_bytes() == before and legacy.is_file()
    assert not list((output / "regen_state").iterdir())


@pytest.mark.parametrize("profile", ["qwen-dflash", "deepseek-v4-dspark"])
@pytest.mark.parametrize("reasoning", ["save", "disable"])
@pytest.mark.parametrize("completion", ["unfinished reasoning", "reason</think>partial answer"])
def test_regeneration_keeps_truncated_tokens_without_fabricated_endings(
    config, tokenizer, encoding_path, tmp_path, profile, reasoning, completion
):
    config = replace(config, profile=profile, reasoning=reasoning, max_length=None)
    adapter = ModelAdapter(config, tokenizer, encoding_path if profile == "deepseek-v4-dspark" else None)
    event = make_event(source(), config, adapter)
    prompt, ids = adapter.prompt(event)
    canonical, rendered = adapter.complete(
        event, prompt, ids, response_body(completion, finish="length", prompt_tokens=len(ids))
    )
    assert rendered["text"] == prompt + completion
    assert rendered["loss_spans"] == [[len(prompt), len(prompt) + len(completion)]]
    assert canonical["messages"][-1]["content"] == completion
    assert canonical["metadata"]["specforge_regen"]["truncated"] is True
    validate_canonical_row(canonical)
    output = tmp_path / "partial.jsonl"
    write_rows(output, [rendered])
    assert validate_preformatted(str(output), tokenizer)["supervised_tokens"] == rendered["supervised_tokens"]
    from examples.specforge.common.rendering import RenderedSample, tokenize_rendered

    captured_ids, mask = tokenize_rendered(RenderedSample(rendered["text"], rendered["loss_spans"]), tokenizer)
    assert captured_ids[: len(ids)] == ids
    assert not any(mask[: len(ids)]) and all(mask[len(ids) :])


@pytest.mark.parametrize("completion,match", [("", "empty_answer"), (" ", "empty_answer"), ("x", "empty_mask")])
def test_regeneration_rejects_truncated_output_without_usable_targets(config, tokenizer, completion, match):
    adapter = ModelAdapter(config, tokenizer)
    event = make_event(source(), config, adapter)
    prompt, ids = adapter.prompt(event)
    with pytest.raises(RejectedCompletion, match=match):
        adapter.complete(event, prompt, ids, response_body(completion, finish="length", prompt_tokens=len(ids)))


@pytest.mark.parametrize("server_rejects", [False, True])
async def test_regeneration_fixed_budget_and_truncated_capture_across_context_lengths(
    config, tokenizer, tmp_path, managed_server, server_rejects
):
    config = replace(config, max_new_tokens=8, max_length=None)
    adapter = ModelAdapter(config, tokenizer)
    path, output = tmp_path / "input.jsonl", tmp_path / "run"
    write_rows(path, [source("short", "hi"), source("long", "x" * 33000)])
    prompt_lengths = []

    def handler(request):
        if request.url.path == "/get_model_info":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        payload = json.loads(request.content)
        prompt_length = len(payload["input_ids"])
        prompt_lengths.append(prompt_length)
        assert payload["sampling_params"]["max_new_tokens"] == 8
        if server_rejects and prompt_length > 32768:
            return httpx.Response(400, json={"error": "Requested token count exceeds model context length"})
        return httpx.Response(200, json=response_body("partial!", finish="length", prompt_tokens=prompt_length))

    kwargs = dict(transport=httpx.MockTransport(handler))
    report = await regenerate(config, adapter, path, output, ServerConfig(tp_size=1), **kwargs)
    assert len(prompt_lengths) == 2 and max(prompt_lengths) > 32768
    assert report["success"] == (1 if server_rejects else 2)
    assert report["error"] == int(server_rejects) and report["skipped"] == 0
    if server_rejects:
        assert "exceeds model context length" in (output / "regen_state/errors.jsonl").read_text()
        assert not (output / "input_regen.jsonl").exists()
    else:
        assert validate_preformatted(str(output / "input_regen.jsonl"), tokenizer)["samples"] == 2
        await regenerate(config, adapter, path, output, ServerConfig(tp_size=1), resume=True, **kwargs)
        assert len(prompt_lengths) == 2 and len(managed_server) == 1
        # A legacy ledger must not silently retain skips from the old completion policy.
        with sqlite3.connect(output / "regen_state/state.sqlite3") as db:
            manifest = json.loads(db.execute("SELECT value FROM settings WHERE key='manifest'").fetchone()[0])
            manifest["version"] = 1
            from examples.specforge.regen.config import serialize

            db.execute("UPDATE settings SET value=? WHERE key='manifest'", (serialize(manifest),))
        with pytest.raises(ValueError, match="configuration"):
            await regenerate(config, adapter, path, output, ServerConfig(tp_size=1), resume=True, **kwargs)
        assert len(managed_server) == 1


def test_regeneration_auto_generation_requires_explicit_context(config):
    with pytest.raises(ValueError, match="explicit max_length"):
        replace(config, max_new_tokens=None, max_length=None)
