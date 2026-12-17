# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import copy
import gzip
import json
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import torch

from examples.specforge.data.capture import driver as capture
from examples.specforge.data.capture.preflight import validate_preformatted
from examples.specforge.data.feature_store import feature_metadata, prepare_features
from examples.specforge.data.regen import runner
from examples.specforge.data.regen.adapter import ModelAdapter
from examples.specforge.data.regen.config import GenerationConfig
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


async def test_prepare_regenerate_and_resume_only_unfinished_events(tmp_path, tokenizer, monkeypatch):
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

    @asynccontextmanager
    async def serve(*args):
        class Target:
            urls = ["http://target"]
            headers = {}
            check_health = AsyncMock()

            async def monitor(self):
                await asyncio.Event().wait()

        yield Target()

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

    monkeypatch.setattr(runner, "ManagedGeneration", serve)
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
