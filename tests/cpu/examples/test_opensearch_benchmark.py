# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Benchmark boundaries retain complete history and count every selected
case."""

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


TOOLS = Path(__file__).resolve().parents[3] / "examples/opensearch_vl/tools"


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("opensearch_benchmark", TOOLS / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def vstar(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("opensearch_vstar", TOOLS / "vstar_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "input_tokens,finish_reason,error,chat_kwargs",
    [
        (32760, "stop", None, {"enable_thinking": True, "preserve_thinking": True}),
        (32760, "stop", None, {}),
        (32768, "stop", "context_limit", {}),
        (32760, "length", "context_limit", {}),
        (32760, "abort", "server_finish_error", {}),
        (32760, None, "server_finish_error", {}),
    ],
)
def test_http_runner_keeps_history_within_32k(monkeypatch, benchmark, input_tokens, finish_reason, error, chat_kwargs):
    captured = []

    def create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="<response>answer</response>"), finish_reason=finish_reason
                )
            ],
            model="baseline",
            usage=None,
        )

    runner = benchmark.HTTPRunner.__new__(benchmark.HTTPRunner)
    runner.processor = SimpleNamespace(
        apply_chat_template=lambda *_args, **_kwargs: {"input_ids": SimpleNamespace(shape=(1, input_tokens))}
    )
    runner.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    runner.model, runner.requests, runner.error = "baseline", [], None
    runner.chat_template_kwargs = chat_kwargs
    history = [
        {"role": "user", "parts": [{"text": "original question"}]},
        {"role": "model", "parts": [{"text": "<tool_call>earlier call</tool_call>"}]},
        {"role": "user", "parts": [{"text": "entire earlier observation"}]},
    ]
    if error:
        with pytest.raises(ValueError):
            runner.infer(history, "system")
        assert runner.error == error
        if input_tokens < 32768:
            assert runner.last_response == "<response>answer</response>"
            assert runner.requests[-1]["finish_reason"] == finish_reason
    else:
        runner.infer(history, "system")
    if input_tokens < 32768:
        assert captured[0]["max_tokens"] == 7
        assert captured[0]["extra_body"]["chat_template_kwargs"] == chat_kwargs
        assert len(captured[0]["messages"]) == 4
        assert captured[0]["messages"][1]["content"][0]["text"] == "original question"
        assert captured[0]["messages"][2] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "<tool_call>earlier call</tool_call>"}],
        }
        assert captured[0]["messages"][-1]["content"][0]["text"] == "entire earlier observation"
    else:
        assert not captured


@pytest.mark.parametrize("invalid", [None, "protocol", "partial", "smoke", "infrastructure", "server_abort"])
def test_comparison_needs_only_full_vstar_results(monkeypatch, tmp_path, invalid):
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("opensearch_comparison", TOOLS / "compare_benchmark.py")
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    for label, score in [("base", 0.4), ("relax", 0.5)]:
        summary = {
            "protocol": {"smoke": False, "evaluator_sha256": "same-source"},
            "expected_cases": 191,
            "model_source": {"kind": "base" if label == "base" else "trained-final"},
            "deduplicated_cases": 191,
            "pass_at_1": score,
            "deduplicated_pass_at_1": score,
        }
        if label == "relax":
            if invalid == "protocol":
                summary["protocol"]["evaluator_sha256"] = "different-source"
            elif invalid == "partial":
                summary["expected_cases"] = 100
            elif invalid == "smoke":
                summary["protocol"]["smoke"] = True
            elif invalid == "infrastructure":
                summary["errors"] = {"APIConnectionError": 1}
            elif invalid == "server_abort":
                summary["errors"] = {"server_finish_error": 1}
        directory = tmp_path / label / "vstar"
        directory.mkdir(parents=True)
        (directory / "summary.json").write_text(json.dumps(summary))
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(sys, "argv", ["compare", "--root", str(tmp_path), "--output", str(output)])
    if invalid:
        with pytest.raises(ValueError):
            comparison.main()
        assert not output.exists()
    else:
        comparison.main()
        result = json.loads(output.read_text())
        assert set(result) == {"vstar"}
        assert result["vstar"]["pass_at_1_difference"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "text,answer",
    [
        ("<response>A</response>", "A"),
        ("(B) blue", "B"),
        ("C. red", "C"),
        ("<response>Explanation.\nThe correct answer is: **(A) rubber**</response>", "A"),
        ("Explanation.\n**Answer: (B)**", "B"),
        (r"<response>Explanation." + "\n" + r"\boxed{D}</response>", "D"),
        ("Considered (C).</think><response>A</response>", "A"),
        ("<response>(A) red\n(B) blue</response>", None),
        ("Answer: (A) or B", None),
        ("<response>A</response><response>B</response>", None),
        ("<response>A</response><response>B", None),
        ("<response>A</response></response>", None),
        ("<response>\nA", None),
        ("No option selected.", None),
    ],
)
def test_final_option_extracts_explicit_answers_without_guessing(vstar, text, answer):
    assert vstar.final_option(text) == answer


def test_crop_workflow_maps_display_coordinates_to_original_regions(vstar, monkeypatch, tmp_path):
    from PIL import Image, ImageDraw

    data = tmp_path / "data"
    data.mkdir()
    image = Image.new("RGB", (2560, 1280), "blue")
    ImageDraw.Draw(image).rectangle((640, 319, 1279, 639), fill="red")
    image.save(data / "scene.png")
    case = {"question_id": 0, "category": "direct_attributes", "image": "scene.png", "text": "Color?", "label": "A"}
    questions = data / "test_questions.jsonl"
    questions.write_text(json.dumps(case) + "\n")
    manifest = {"files_sha256": {questions.name: vstar.file_hash(questions)}}
    (data / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(vstar, "prepare", lambda _: manifest)
    provenance = tmp_path / "model.json"
    provenance.write_text(json.dumps({"hashes_verified": True, "kind": "base", "served_model_name": "test-model"}))
    overlap = tmp_path / "overlap.json"
    overlap.write_text('{"questions":[],"images":[]}')
    calls = [
        {"image": "img_1", "x": 128, "y": 64, "width": 768, "height": 384},
        {"image": "img_2", "x": 171, "y": 85, "width": 341, "height": 171},
    ]
    observed_pixels = []

    class Runner:
        def __init__(self, *_args):
            self.processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, merge_size=2))
            self.template_sha256 = "test-template"
            self.requests, self.error, self.last_response = [], None, None

        def infer(self, history, **_kwargs):
            turn = len(self.requests)
            self.requests.append({})
            if turn < 2:
                text = "<tool_call>" + json.dumps({"name": "crop", "arguments": calls[turn]}) + "</tool_call>"
            else:
                import base64

                payload = next(part["inline_data"]["data"] for part in history[-1]["parts"] if "inline_data" in part)
                with Image.open(io.BytesIO(base64.b64decode(payload))) as shown:
                    observed_pixels.append(shown.getextrema())
                text = "<response>A</response>"
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    monkeypatch.setattr(vstar, "HTTPRunner", Runner)
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: SimpleNamespace(close=kwargs["http_client"].close))
    monkeypatch.setenv("AGENT_MODEL", "test-model")
    monkeypatch.setenv("AGENT_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("RELAX_GIT_COMMIT", "0" * 40)
    monkeypatch.chdir(tmp_path)  # Archive checkouts may have no Git metadata.
    output = tmp_path / "result"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vstar",
            "--data",
            str(data),
            "--processor",
            str(tmp_path),
            "--provenance",
            str(provenance),
            "--overlap-index",
            str(overlap),
            "--output",
            str(output),
            "--label",
            "base",
            "--workers",
            "1",
            "--max-cases",
            "1",
            "--max-turns",
            "3",
            "--image-tokens",
            "512",
        ],
    )
    vstar.main()
    assert json.loads((output / "evaluator.json").read_text())["git_commit"] == "0" * 40
    record = json.loads((output / "trajectories.jsonl").read_text())
    assert record["correct"] and "error" not in record
    assert [call["source_box"] for call in record["tool_calls"]] == [[320, 160, 2240, 1120], [320, 159, 960, 480]]
    assert all(call["success"] for call in record["tool_calls"])
    images = [entry for entry in record["trajectory"] if "image" in entry]
    assert [entry["source_size"] for entry in images] == [[2560, 1280], [1920, 960], [640, 321]]
    assert [entry["display_size"] for entry in images] == [[1024, 512], [1024, 512], [640, 320]]
    assert observed_pixels == [((255, 255), (0, 0), (0, 0))]


def test_qwen3_vl_instruct_keeps_native_history_without_thinking_flags(benchmark):
    from jinja2 import Environment

    template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    processor = type("Qwen3VLProcessor", (), {})()
    processor.chat_template = template
    processor.tokenizer = SimpleNamespace(chat_template=template)
    assert benchmark.inference_chat_kwargs(processor) == {}
    actual = benchmark.preserve_history_template(processor)
    history = "<think>original reasoning</think><tool_call>original call</tool_call>"
    assert Environment().from_string(actual).render(messages=[{"content": history}]) == history
    assert processor.tokenizer.chat_template == template


@pytest.mark.parametrize(
    "processor_type,template", [("UnknownProcessor", "{{ content }}"), ("Qwen3VLProcessor", "<think>")]
)
def test_unsupported_reasoning_templates_still_fail(benchmark, processor_type, template):
    processor = type(processor_type, (), {})()
    processor.chat_template = template
    processor.tokenizer = SimpleNamespace(chat_template=template)
    assert benchmark.inference_chat_kwargs(processor)["enable_thinking"] is True
    with pytest.raises(ValueError, match="supported Qwen history template"):
        benchmark.preserve_history_template(processor)


def test_muse_http_runner_splits_raw_channels_and_handles_truncated_or_malformed_tool_calls():
    """Raw to=self must become <think> (not scored as answer); length truncation must beat tool JSON parse errors."""
    from types import SimpleNamespace

    from benchmark import HTTPRunner, _split_muse_raw_channels

    # 1. Pure to=self channel becomes reasoning only -> visible answer is empty (NOT scored as A)
    reasoning, visible = _split_muse_raw_channels(" to=self<|message|><response>A</response><|eom|>")
    assert reasoning == "<response>A</response>"
    assert visible == ""

    # 2. Draft B in to=self + final A in to=user -> only A is exposed as visible answer
    r2, v2 = _split_muse_raw_channels(
        " to=self<|message|>draft <response>B</response><|eom|><|start|>assistant to=user<|message|><response>A</response><|eot|>"
    )
    assert r2 == "draft <response>B</response>"
    assert v2 == "<response>A</response>"

    def _make_runner(fake_response):
        runner = HTTPRunner.__new__(HTTPRunner)
        runner.model = "muse-glimmer-1.5"
        runner.chat_template_kwargs = {}
        runner.error = None
        runner.last_response = None
        runner.requests = []

        class MuseGlimmerProcessor:
            chat_template = "<|start|>assistant to="

            def apply_chat_template(self, *_a, **_kw):
                return {"input_ids": SimpleNamespace(shape=(1, 4))}

        runner.processor = MuseGlimmerProcessor()
        runner.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: fake_response),
            )
        )
        return runner

    # 3. Raw channel response via HTTPRunner.infer wraps to=self in <think> and exposes only to=user
    resp_channels = SimpleNamespace(
        model="muse",
        usage=SimpleNamespace(prompt_tokens=4, model_dump=lambda: {"prompt_tokens": 4}),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=" to=self<|message|><response>B</response><|eom|><|start|>assistant to=user<|message|><response>A</response><|eot|>",
                    tool_calls=None,
                    reasoning_content=None,
                ),
            )
        ],
    )
    out = _make_runner(resp_channels).infer(
        [{"role": "user", "parts": [{"text": "Q"}]}],
        system_instruction="sys",
    )
    text = out["candidates"][0]["content"]["parts"][0]["text"]
    assert text == "<think><response>B</response></think><response>A</response>"
    assert text.rsplit("</think>", 1)[-1] == "<response>A</response>"

    # 3b. Named tool channel (to=crop) and raw JSON tool channel (to=tool_call) round-trip through common.extract_calls
    from common import extract_calls

    resp_named_tool = SimpleNamespace(
        model="muse",
        usage=SimpleNamespace(prompt_tokens=4, model_dump=lambda: {"prompt_tokens": 4}),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=(
                        " to=self<|message|>zoom in<|eom|>"
                        "<|start|>assistant to=crop<|message|>"
                        '<atem:invoke name="crop"><atem:parameter name="image">0</atem:parameter></atem:invoke><|eom|>'
                    ),
                    tool_calls=None,
                    reasoning_content=None,
                ),
            )
        ],
    )
    out_named = _make_runner(resp_named_tool).infer(
        [{"role": "user", "parts": [{"text": "Q"}]}],
        system_instruction="sys",
    )
    named_action = out_named["candidates"][0]["content"]["parts"][0]["text"].rsplit("</think>", 1)[-1]
    assert extract_calls(named_action) == [{"name": "crop", "arguments": {"image": 0}}]

    resp_json_tool = SimpleNamespace(
        model="muse",
        usage=SimpleNamespace(prompt_tokens=4, model_dump=lambda: {"prompt_tokens": 4}),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content='<|start|>assistant to=tool_call<|message|>{"name":"crop","arguments":{"image":0}}<|eot|>',
                    tool_calls=None,
                    reasoning_content=None,
                ),
            )
        ],
    )
    out_json = _make_runner(resp_json_tool).infer(
        [{"role": "user", "parts": [{"text": "Q"}]}],
        system_instruction="sys",
    )
    json_action = out_json["candidates"][0]["content"]["parts"][0]["text"].rsplit("</think>", 1)[-1]
    assert extract_calls(json_action) == [{"name": "crop", "arguments": {"image": 0}}]

    # 4. finish_reason="length" with truncated tool_calls JSON must record request and set context_limit
    resp_trunc = SimpleNamespace(
        model="muse",
        usage=SimpleNamespace(prompt_tokens=4, model_dump=lambda: {"prompt_tokens": 4}),
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[SimpleNamespace(function=SimpleNamespace(name="crop", arguments='{"x":'))],
                    reasoning_content="thinking...",
                ),
            )
        ],
    )
    runner_trunc = _make_runner(resp_trunc)
    with pytest.raises(ValueError, match="32K context budget"):
        runner_trunc.infer([{"role": "user", "parts": [{"text": "Q"}]}], system_instruction="sys")
    assert runner_trunc.error == "context_limit"
    assert len(runner_trunc.requests) == 1
    assert runner_trunc.requests[0]["finish_reason"] == "length"
    assert runner_trunc.last_response == "<think>thinking...</think>"

    # 5. Normal finish with malformed tool_calls JSON must set invalid_tool_call
    resp_bad_json = SimpleNamespace(
        model="muse",
        usage=SimpleNamespace(prompt_tokens=4, model_dump=lambda: {"prompt_tokens": 4}),
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    tool_calls=[SimpleNamespace(function=SimpleNamespace(name="crop", arguments='{"x":'))],
                    reasoning_content=None,
                ),
            )
        ],
    )
    runner_bad = _make_runner(resp_bad_json)
    with pytest.raises(ValueError, match="Malformed structured tool_calls"):
        runner_bad.infer([{"role": "user", "parts": [{"text": "Q"}]}], system_instruction="sys")
    assert runner_bad.error == "invalid_tool_call"
    assert len(runner_bad.requests) == 1


def test_hy4_shared_template_and_image_budget(benchmark, monkeypatch):
    from PIL import Image

    processor = type("HYV4FlashProcessor", (), {})()
    processor.tokenizer = SimpleNamespace()
    body = "{% for msg in messages %}{{ msg.content }}{% endfor %}"
    expected = "{% set no_user_assistant_token = true %}" + body
    for value in ("false", "true"):
        processor.chat_template = "{% set no_user_assistant_token = " + value + " %}" + body
        processor.tokenizer.chat_template = None
        assert not benchmark.inference_chat_kwargs(processor)
        assert benchmark.preserve_history_template(processor) == expected
        assert processor.chat_template == processor.tokenizer.chat_template == expected
        assert benchmark.preserve_history_template(processor) == expected
    monkeypatch.syspath_prepend(str(TOOLS))
    from vstar_benchmark import display_image

    raw = Image.new("RGB", (1024, 1024))
    with Image.open(io.BytesIO(display_image(raw, 32, 1024, newline=True))) as shown:
        assert shown.height // 32 * (shown.width // 32 + 1) <= 1024
    with Image.open(io.BytesIO(display_image(raw, 32, 1024))) as shown:
        assert shown.size == (1024, 1024)
