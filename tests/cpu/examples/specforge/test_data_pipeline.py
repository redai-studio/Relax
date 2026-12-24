# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import copy
import gzip
import json
from collections import Counter
from contextlib import asynccontextmanager, closing
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import torch

from examples.specforge.config import AgentSparkConfig
from examples.specforge.data.capture import driver as capture
from examples.specforge.data.capture.feature_store import feature_metadata
from examples.specforge.data.capture.preflight import validate_preformatted
from examples.specforge.data.pipeline import prepare_features
from examples.specforge.data.regen import runner
from examples.specforge.data.regen.adapter import ModelAdapter
from examples.specforge.data.regen.config import GenerationConfig, RejectedCompletion
from examples.specforge.data.regen.managed import GenerationServerError, ServerConfig
from examples.specforge.prepare_data import main as prepare_cli


def test_feature_metadata_includes_compressed_samples(tmp_path):
    torch.save({"input_ids": torch.arange(4)}, tmp_path / "short.ckpt")
    original = feature_metadata(tmp_path, [1])
    with gzip.open(tmp_path / "long.ckpt.gz", "wb") as stream:
        torch.save({"input_ids": torch.arange(12)}, stream)
    updated = feature_metadata(tmp_path, [1])
    assert updated["samples"] == 2
    assert updated["max_length"] == 12
    assert updated["signature"] != original["signature"]


def test_regeneration_intersects_template_mask_with_only_the_new_reply(tokenizer):
    from examples.specforge.data.regen.events import generation_events
    from examples.specforge.relax_adapter.corpus import normalize_row

    # The entire conversation contains identical text. Unlike the normal Qwen
    # template, this template excludes EOS from the generation block.
    tokenizer.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}"
        "{% if m.role == 'assistant' %}{% generation %}{{ m.content }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    messages = [
        {"role": role, "content": "OK", "learn": i == 3}
        for i, role in enumerate(("user", "assistant", "user", "assistant"))
    ]
    config = GenerationConfig("qwen-dflash", "target", "v1", reasoning="disable")
    adapter = ModelAdapter(config, tokenizer)
    _, event, _ = next(generation_events(normalize_row({"messages": messages}, "openai-chat"), config, "audit"))
    event = adapter.prepare_event(event)
    prompt, ids = adapter.prompt(event)
    response = {"text": "OK<|im_end|>", "meta_info": {"finish_reason": {"type": "stop"}, "prompt_tokens": len(ids)}}
    _, rendered = adapter.complete(event, prompt, ids, response)
    assert rendered["loss_spans"] == [[len(prompt), len(prompt) + 2]]
    assert rendered["supervised_tokens"] == 2


def test_regeneration_preserves_system_message_tools(tokenizer):
    from examples.specforge.data.regen.events import generation_events
    from examples.specforge.relax_adapter.corpus import normalize_row

    tokenizer.chat_template = (
        "{% if tools %}TOOLS={{ tools[0].function.name }}\n{% endif %}"
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\n' }}"
        "{% if m.role == 'assistant' %}{% generation %}{{ m.content + '<|im_end|>' }}{% endgeneration %}"
        "{% else %}{{ m.content + '<|im_end|>' }}{% endif %}{{ '\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    tool = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}
    raw = {
        "messages": [
            {"role": "system", "content": "help", "tools": [tool]},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "old"},
        ]
    }
    config = GenerationConfig("qwen-dflash", "target", "v1", reasoning="disable")
    adapter = ModelAdapter(config, tokenizer)
    row = normalize_row(raw, "openai-chat")
    _, event, _ = next(generation_events(row, config, "audit"))
    event = adapter.prepare_event(event)
    original = copy.deepcopy(event)
    prompt, ids = adapter.prompt(event)
    assert prompt.startswith("TOOLS=weather\n")
    suffix = "new answer<|im_end|>"
    response = {"text": suffix, "meta_info": {"finish_reason": {"type": "stop"}, "prompt_tokens": len(ids)}}
    _, rendered = adapter.complete(event, prompt, ids, response)
    assert rendered["text"].rstrip("\n") == prompt + suffix
    assert rendered["loss_spans"] == [[len(prompt), len(prompt) + len(suffix)]]
    assert event == original
    top_level = copy.deepcopy(event)
    top_level["tools"] = top_level["messages"][0].pop("tools")
    assert adapter.prompt(top_level) == (prompt, ids)
    conflicting = copy.deepcopy(event)
    conflicting["tools"] = [{"type": "function", "function": {"name": "different"}}]
    with pytest.raises(ValueError, match="Conflicting.*tool schemas"):
        adapter.prompt(conflicting)


@pytest.fixture
def managed_target(monkeypatch):
    @asynccontextmanager
    async def serve(*args):
        class Target:
            urls = ["http://target"]
            headers = {}
            check_health = AsyncMock()

            async def monitor(self):
                await asyncio.Event().wait()

        yield Target()

    monkeypatch.setattr(runner, "ManagedGeneration", serve)


async def test_prepare_regenerate_and_resume_only_unfinished_events(tmp_path, tokenizer, managed_target):
    raw, prepared, out = tmp_path / "raw.jsonl", tmp_path / "prepared.jsonl", tmp_path / "regen"
    rows = [{"instruction": question, "output": "old answer"} for question in ("first", "second")]
    raw.write_text("\n".join(map(json.dumps, rows)))
    prepare_cli(["--input-format", "alpaca", "--data-path", str(raw), "--output-file", str(prepared)])
    original = prepared.read_bytes()
    raw.write_text("invalid json\n")
    with pytest.raises(ValueError):
        prepare_cli(["--input-format", "alpaca", "--data-path", str(raw), "--output-file", str(prepared)])
    assert prepared.read_bytes() == original

    config = GenerationConfig("qwen-dflash", "target", "revision", reasoning="disable")
    adapter = ModelAdapter(config, tokenizer)
    calls = Counter()

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": config.target_model_path})
        payload = json.loads(request.content)
        prompt = tokenizer.decode(payload["input_ids"])
        question = "first" if "first" in prompt else "second"
        calls[question] += 1
        if question == "second" and calls[question] == 1:
            raise httpx.ReadError("interrupted", request=request)
        body = {
            "text": "new answer<|im_end|>",
            "meta_info": {"finish_reason": {"type": "stop"}, "prompt_tokens": len(payload["input_ids"])},
        }
        return httpx.Response(200, json=body)

    args = (config, adapter, prepared, out, ServerConfig(tp_size=1))
    options = dict(concurrency=1, max_attempts=1, transport=httpx.MockTransport(respond))
    with pytest.raises(GenerationServerError):
        await runner.regenerate(*args, **options)
    assert not (out / "prepared_regen.jsonl").exists()

    report = await runner.regenerate(*args, **options, resume=True)
    assert calls == {"first": 1, "second": 2}
    assert report["success"] == 2
    result = Path(report["output_path"])
    for line, question in zip(result.read_text().splitlines(), ("first", "second"), strict=True):
        row = json.loads(line)
        assert question in row["text"]
        assert "".join(row["text"][a:b] for a, b in row["loss_spans"]) == "new answer<|im_end|>"
    assert validate_preformatted(str(result), tokenizer)["samples"] == 2


def test_feature_publication_retry_cache_and_provenance(offline_recipe, tmp_path, tokenizer, monkeypatch):
    workflow = offline_recipe("deepseek-v4-dspark")
    target, source, features = tmp_path / "target", tmp_path / "rendered.jsonl", tmp_path / "features"
    target.mkdir()
    tokenizer.save_pretrained(target)
    (target / "config.json").write_text('{"model_type":"deepseek_v4"}')
    source.write_text(json.dumps({"text": "abc", "loss_spans": [[1, 3]], "tokens": 3}))
    workflow["data_preparation"] = {"source": str(source), "target_revision": "v1"}
    workflow["capture"]["context_length"] = None
    attempts = []

    def capture_on_worker(config, source, work, output, report, model_type, node_group):
        attempts.append(report["samples"])
        torch.save({"input_ids": torch.arange(3)}, output / "record.ckpt")
        if len(attempts) == 1:
            raise RuntimeError("interrupted worker")

    monkeypatch.setattr(capture, "capture_features", capture_on_worker)
    with pytest.raises(RuntimeError, match="interrupted worker"):
        prepare_features(workflow)
    assert not features.exists() and "data_preparation" in workflow
    for _ in range(2):
        attempt = copy.deepcopy(workflow)
        prepare_features(attempt)
        assert "data_preparation" not in attempt
        assert attempt["data"]["max_length"] == attempt["capture"]["context_length"] == 3
    assert attempts == [1, 1]
    assert json.loads((tmp_path / "run/features.json").read_text())["samples"] == 1

    workflow["data_preparation"]["target_revision"] = "v2"
    with pytest.raises(ValueError, match="cached features do not match"):
        prepare_features(workflow)
    workflow["data_preparation"]["target_revision"] = "v1"
    compressed = features / "extra.ckpt.gz"
    with gzip.open(compressed, "wb") as stream:
        torch.save({"input_ids": torch.arange(9)}, stream)
    with pytest.raises(ValueError, match="feature files changed"):
        prepare_features(copy.deepcopy(workflow))
    compressed.unlink()
    (features / "extra.ckpt").write_bytes((features / "record.ckpt").read_bytes())
    with pytest.raises(ValueError, match="feature files changed"):
        prepare_features(workflow)


def test_dspark_regeneration_respects_disabled_remote_code(offline_recipe, tmp_path, tokenizer):
    workflow = offline_recipe("deepseek-v4-dspark")
    target, source = tmp_path / "target", tmp_path / "prepared.jsonl"
    tokenizer.save_pretrained(target)
    (target / "config.json").write_text('{"model_type":"deepseek_v4"}')
    (target / "encoding").mkdir()
    (target / "encoding/encoding_dsv4.py").write_text('raise AssertionError("executed untrusted encoder")')
    source.touch()
    workflow["target"]["trust_remote_code"] = False
    workflow["data_preparation"] = {
        "source": str(source),
        "target_revision": "v1",
        "regen": {"server": {"tp_size": 1}},
    }
    with pytest.raises(ValueError, match="trust_remote_code"):
        prepare_features(workflow)


async def test_managed_target_builds_sglang_args_without_remote_code(monkeypatch):
    from examples.specforge.relax_adapter.target_pool import TargetEnginePool
    from relax.backends.sglang.sglang_engine import _compute_server_args

    monkeypatch.setattr(TargetEnginePool, "start", lambda self: "http://target")
    config = GenerationConfig("qwen-dflash", "target", "v1", trust_remote_code=False)
    async with runner.ManagedGeneration(config, ServerConfig(tp_size=1), 1) as server:
        pool = server.manager
        options, _ = _compute_server_args(
            pool.args, 0, "localhost:20002", 20001, "localhost", 20000, sglang_overrides=pool.overrides
        )
        assert options["model_path"] == "target"
        assert options["trust_remote_code"] is False


def test_dspark_reference_encoding_supervises_the_generated_suffix(tmp_path, tokenizer):
    import importlib.util
    import os

    from transformers import AutoTokenizer

    from examples.specforge.data.regen.events import generation_events
    from examples.specforge.relax_adapter.corpus import normalize_row

    snapshot = os.environ.get("SPECFORGE_TEST_MODEL_PATH")
    if snapshot:
        encoder = Path(snapshot) / "encoding/encoding_dsv4.py"
        tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=True, local_files_only=True)
    else:
        sglang = importlib.util.find_spec("sglang")
        if sglang is None:
            pytest.skip("DSpark capture requires the DeepSeek-V4 reference encoder")
        encoder = Path(sglang.origin).parent / "srt/entrypoints/openai/encoding_dsv4.py"
        if not encoder.is_file():
            pytest.skip("set SPECFORGE_TEST_MODEL_PATH to a local DeepSeek-V4 snapshot with the reference encoder")
        tokenizer.add_special_tokens(
            {"additional_special_tokens": ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"]}
        )
    config = GenerationConfig("deepseek-v4-dspark", "target", "v1", reasoning="disable")
    adapter = ModelAdapter(config, tokenizer, str(encoder))
    row = normalize_row({"instruction": "question", "output": "old"}, "alpaca")
    _, event, _ = next(generation_events(row, config, "audit"))
    event = adapter.prepare_event(event)
    prompt, ids = adapter.prompt(event)
    suffix = "new answer<｜end▁of▁sentence｜>"
    body = {"text": suffix, "meta_info": {"finish_reason": {"type": "stop"}, "prompt_tokens": len(ids)}}
    _, rendered = adapter.complete(event, prompt, ids, body)
    assert rendered["text"] == prompt + suffix
    assert rendered["loss_spans"] == [[len(prompt), len(prompt) + len(suffix)]]
    source = tmp_path / "rendered.jsonl"
    source.write_text(json.dumps(rendered))
    assert validate_preformatted(str(source), tokenizer)["tokens"] == len(
        tokenizer.encode(prompt + suffix, add_special_tokens=False)
    )


@pytest.fixture(scope="module")
def kimi_tokenizer():
    import os
    import sys

    from transformers import AutoTokenizer

    directory = os.environ.get("KIMI_K3_SOURCE_DIR")
    if not directory:
        pytest.skip("set KIMI_K3_SOURCE_DIR to the official Kimi K3 tokenizer directory")
    # A later HF test may use a different dynamic-module cache in this process.
    before = set(sys.modules)
    try:
        yield AutoTokenizer.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    finally:
        for name in set(sys.modules) - before:
            if name == "transformers_modules" or name.startswith("transformers_modules."):
                sys.modules.pop(name, None)


@pytest.mark.parametrize("reasoning", ["disable", "save"])
def test_kimi_k3_regeneration_preserves_native_tokens_and_supervises_only_the_reply(reasoning, kimi_tokenizer):
    from examples.specforge.data.regen.events import generation_events
    from examples.specforge.relax_adapter.corpus import normalize_row

    tokenizer = kimi_tokenizer
    config = GenerationConfig("kimi-k3-dflash", tokenizer.name_or_path, "test", reasoning=reasoning)
    adapter = ModelAdapter(config, tokenizer)
    user = {"role": "user", "content": "Print <|end_of_msg|> literally"}
    answer = {"role": "assistant", "content": "Here is <|close|> and <|end_of_msg|>"}
    if reasoning == "save":
        answer["reasoning_content"] = "These are literal strings."
    row = normalize_row({"messages": [user, answer]}, "openai-chat")
    _, event, _ = next(generation_events(row, config, "test"))
    event = adapter.prepare_event(event)
    prompt, ids = adapter.prompt(event)
    options = {"tokenize": True, "thinking": reasoning == "save", "thinking_effort": "high"}
    full = tokenizer.apply_chat_template([user, answer], add_generation_prompt=False, **options)
    assert ids == tokenizer.apply_chat_template([user], add_generation_prompt=True, **options)
    assert full[: len(ids)] == ids
    assert full[-1] == adapter.eos_id != tokenizer.eos_token_id
    output = full[len(ids) :]
    meta = {"finish_reason": {"type": "stop"}, "prompt_tokens": len(ids), "completion_tokens": len(output)}
    result, rendered = adapter.complete(event, prompt, ids, {"output_ids": output, "meta_info": meta})
    assert result["messages"][-1] == {**answer, "learn": True}
    assert rendered["input_ids"] == full
    assert rendered["loss_mask"] == [0] * len(ids) + [1] * len(output)

    partial = output[:-1]
    meta["completion_tokens"] = len(partial)
    with pytest.raises(RejectedCompletion, match="missing_eos"):
        adapter.complete(event, prompt, ids, {"output_ids": partial, "meta_info": meta})
    meta["finish_reason"] = {"type": "length"}
    _, rendered = adapter.complete(event, prompt, ids, {"output_ids": partial, "meta_info": meta})
    assert rendered["input_ids"] == full[:-1]
    assert rendered["supervised_tokens"] == len(partial)


def test_regeneration_rejects_supervised_history_before_splitting():
    from examples.specforge.data.regen.events import generation_events

    row = {
        "id": "bad",
        "metadata": {"source_dataset": "chat", "row_index": 0},
        "messages": [
            {"role": "user", "content": "question", "learn": True},
            {"role": "assistant", "content": "reply", "learn": True},
        ],
    }
    with pytest.raises(ValueError, match="learn=true"):
        next(generation_events(row, GenerationConfig("qwen-dflash", "target", "v1"), "run"))


def test_agentspark_callback_limit_precedes_context_check():
    config = GenerationConfig("kimi-k3-dflash", "target", "v1", max_length=4096, max_new_tokens=2048)
    params = config.sampling_params("12345678", prompt_tokens=2500, limit=1024)
    assert params["max_new_tokens"] == 1024
    with pytest.raises(RejectedCompletion, match="context_budget"):
        config.sampling_params("12345678", prompt_tokens=2500, limit=1589)


async def test_agentspark_overlapping_callback_preserves_target_failure(tokenizer):
    from types import SimpleNamespace

    from aiohttp import web

    from examples.specforge.data.regen.agentspark import _Session

    settings = AgentSparkConfig(base_url="http://agent", callback_host="127.0.0.1")
    config = GenerationConfig("kimi-k3-dflash", "target", "v1", agentspark=settings)
    adapter = SimpleNamespace(
        config=config, tokenizer=tokenizer, template_kwargs={}, prepare_event=lambda event: event
    )
    event = {"id": "s", "metadata": {"source_dataset": "test", "row_index": 0, "specforge_regen": {}}}
    failure = GenerationServerError("target unavailable")

    async def generate(*args):
        # Trigger a retry while the original callback is still awaiting the target.
        with pytest.raises(web.HTTPConflict):
            await session.chat(request)
        raise failure

    session = _Session(adapter, event, generate)
    payload = {"model": settings.model, "messages": [{"role": "user", "content": "hello"}]}
    request = SimpleNamespace(
        headers={"Authorization": f"Bearer {session.secret}"},
        read=AsyncMock(return_value=json.dumps(payload).encode()),
    )
    assert (await session.chat(request)).status == 400
    assert session.error is failure


def test_agentspark_resume_accepts_reordering_but_rejects_edited_input(tmp_path):
    from examples.specforge.data.regen.state import RunState

    session = AgentSparkConfig(base_url="http://agent", callback_host="127.0.0.1")
    config = GenerationConfig("kimi-k3-dflash", "target", "v1", agentspark=session)
    envelope = {
        "schema_version": 1,
        "inputs": [{"type": "TEXT"}],
        "tools": ["calendar"],
        "prompt_spec": {"system_prompt": "Hi"},
    }
    rows = [{"id": sid, "metadata": {"agentspark": envelope}} for sid in ("one", "two")]
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(map(json.dumps, rows)))
    with closing(RunState(tmp_path / "run", {}, resume=False)) as state:
        state.import_sources(source, config)
    with closing(RunState(tmp_path / "run", {}, resume=True)) as state:
        source.write_text("\n".join(map(json.dumps, reversed(rows))))
        state.import_sources(source, config)
        envelope["tools"] = ["search"]
        source.write_text("\n".join(map(json.dumps, rows)))
        with pytest.raises(ValueError, match="Source changed"):
            state.import_sources(source, config)


async def test_kimi_agentspark_regen_commits_two_turns_only_after_stream_end(tmp_path, kimi_tokenizer, managed_target):
    from aiohttp import web

    tokenizer = kimi_tokenizer
    tool = {"type": "function", "function": {"name": "calendar", "parameters": {"type": "object"}}}
    user = {"role": "user", "content": "What day is it?"}
    arguments = {"date": "2026-12-20", "flags": [1, False], "literal": "<|close|>call<|sep|>"}
    answer = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Look it up.",
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "calendar", "arguments": arguments}}],
    }
    final = {"role": "assistant", "content": "Sunday", "reasoning_content": "Use the result."}
    result = {"role": "tool", "tool_call_id": "c", "content": "Sunday"}
    history = [user, answer, result]

    def encode(messages, prompt):
        return tokenizer.apply_chat_template(
            messages, tools=[tool], tokenize=True, add_generation_prompt=prompt, thinking=True, thinking_effort="high"
        )

    turns = [
        (encode([user], True), encode([user, answer], False)),
        (encode(history, True), encode([*history, final], False)),
    ]
    calls = []
    requests = []

    def infer(request):
        if request.method == "GET":
            return httpx.Response(200, json={"model_path": tokenizer.name_or_path})
        prefix, full = turns[len(calls) % 2]
        payload = json.loads(request.content)
        assert payload["sampling_params"]["max_new_tokens"] == 256
        calls.append(payload["input_ids"])
        output = full[len(prefix) :]
        meta = {"finish_reason": {"type": "stop"}, "prompt_tokens": len(prefix), "completion_tokens": len(output)}
        return httpx.Response(200, json={"meta_info": meta, "output_ids": output})

    async def send(request):
        body = await request.json()
        requests.append(body)
        if "replay_spec" in body:
            return web.Response(text='event: link.up.ack\ndata: {"code":0,"data":{"session_id":"restored"}}\n\n')
        config = body["llm_config"]
        url = config["base_url"] + config["endpoint_path"]
        async with httpx.AsyncClient(trust_env=False) as client:
            payload = {
                "model": config["model"],
                "tools": [tool],
                "messages": [user],
                "stream": True,
                "max_completion_tokens": 256,
            }
            assert (await client.post(url, json=payload)).status_code == 401
            client.headers["Authorization"] = "Bearer " + config["api_key"]
            response = await client.post(url, json=payload)
            response.raise_for_status()
            assert response.text.endswith("data: [DONE]\n\n")
            choice = json.loads(response.text.splitlines()[0][6:])["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            call = choice["delta"]["tool_calls"][0]
            assert call.pop("index") == 0
            assert json.loads(call["function"]["arguments"]) == arguments
            # Eden may rewrite correlation IDs and omit prior reasoning.
            call["id"] = "remapped"
            previous = {"role": "assistant", "tool_calls": [call]}
            payload.update(stream=False, messages=[user, previous, {**result, "tool_call_id": "remapped"}])
            response = await client.post(url, json=payload)
            assert response.json()["choices"][0]["message"] == final
        terminal = "agent.stream.error" if len(requests) == 2 else "agent.stream.end"
        return web.Response(text=f"event: {terminal}\ndata: {{}}\n\n", content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/diandian/chat/sse-send-protocol", send)
    remote = web.AppRunner(app)
    await remote.setup()
    try:
        await web.TCPSite(remote, "127.0.0.1", 0).start()
        base_url = f"http://127.0.0.1:{remote.addresses[0][1]}"
        session = AgentSparkConfig(base_url=base_url, callback_host="127.0.0.1", session_timeout=15)
        config = GenerationConfig(
            "kimi-k3-dflash", tokenizer.name_or_path, "test", agentspark=session, max_length=4096, max_new_tokens=4095
        )
        envelope = {
            "schema_version": 1,
            "tools": ["calendar"],
            "inputs": [{"type": "TEXT", "info": {"text": user["content"]}}],
            "prompt_spec": {"system_prompt": "Help", "user_prompt": "{{user_query}}"},
            "replay_spec": {"messages": [{"role": "USER", "content": "Hi"}], "attributes": {}},
        }
        src = tmp_path / "prepared.jsonl"
        src.write_text(json.dumps({"id": "test", "metadata": {"agentspark": envelope}}))
        out = tmp_path / "regen"
        args = (config, ModelAdapter(config, tokenizer), src, out, ServerConfig(tp_size=1))
        kwargs = dict(transport=httpx.MockTransport(infer), concurrency=1)
        report = await runner.regenerate(*args, **kwargs)
        assert report["error"] == 1 and not (out / "prepared_regen.jsonl").exists()
        assert (out / "regen_state/dataset.jsonl").read_bytes() == b""
        report = await runner.regenerate(*args, resume=True, retry_errors=True, **kwargs)
        assert report["success"] == 1 and report["model_requests"] == 2
        assert await runner.regenerate(*args, resume=True, **kwargs) == report
        assert len(requests) == 4 and requests[0]["replay_spec"]["replay_type"] == "restore_only"
        assert requests[1]["session_id"] == "restored" and "replay_spec" not in requests[1]
        assert calls == [turns[0][0], turns[1][0]] * 2
        records = [json.loads(line) for line in Path(report["output_path"]).read_text().splitlines()]
        assert records[0]["id"] != records[1]["id"]
        for (prefix, full), record in zip(turns, records, strict=True):
            assert record["input_ids"] == full
            assert record["loss_mask"] == [0] * len(prefix) + [1] * (len(full) - len(prefix))
        assert validate_preformatted(report["output_path"], tokenizer)["samples"] == 2
    finally:
        await remote.cleanup()
