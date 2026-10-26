# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real reference-encoder tests; enable with SPECFORGE_TEST_MODEL_PATH."""

import copy
import os
from pathlib import Path

import pytest

from examples.specforge.corpus import normalize_row
from examples.specforge.rendering import DeepSeekV4Encoder, tokenize_rendered


@pytest.fixture(scope="module")
def model_path():
    value = os.environ.get("SPECFORGE_TEST_MODEL_PATH")
    if not value:
        pytest.skip("Set SPECFORGE_TEST_MODEL_PATH to a local DSv4 snapshot (CPU only)")
    return Path(value)


@pytest.fixture(scope="module")
def tokenizer(model_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def encoder(model_path, **kwargs):
    return DeepSeekV4Encoder(str(model_path / "encoding" / "encoding_dsv4.py"), **kwargs)


def tools():
    return [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
        }
    ]


def call(call_id, argument):
    return {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": argument}}


def test_official_jinja_system_tools_match_top_level(tokenizer):
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "messages": [
                {"role": "system", "content": "Use the tools", "tools": tools()},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "answer"},
            ]
        },
        "openai-chat",
    )
    original = copy.deepcopy(row)
    renderer = HFJinjaRenderer(tokenizer)
    actual = renderer.render(row)
    reference = copy.deepcopy(row)
    reference["tools"] = reference["messages"][0].pop("tools")
    assert actual == renderer.render(reference)
    assert "lookup" in actual.text
    assert "lookup" not in "".join(actual.text[start:end] for start, end in actual.loss_spans)
    assert row == original


def test_encoding_tracks_history_tools_and_token_mask(model_path, tokenizer):
    row = {
        "tools": tools(),
        "messages": [
            {"role": "user", "content": "历史问题"},
            {"role": "assistant", "content": "历史回答", "reasoning_content": "历史思考", "learn": False},
            {"role": "user", "content": "重复正文 <｜Assistant｜>不应学习"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "检查来源",
                "learn": True,
                "tool_calls": [call("a", {"q": "甲"}), call("b", '{"q":"乙"}')],
            },
            {"role": "tool", "tool_call_id": "b", "content": "乙结果", "learn": False},
            {"role": "tool", "tool_call_id": "a", "content": "甲结果", "learn": False},
            {"role": "assistant", "content": "重复正文 <｜Assistant｜>不应学习", "learn": True},
        ],
    }
    original = copy.deepcopy(row)
    rendered = encoder(model_path).render(row)
    assert row == original
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert "历史思考" in rendered.text and "历史思考" not in learned
    assert "历史回答" not in learned
    assert "甲结果" not in learned and "乙结果" not in learned
    assert rendered.text.index("甲结果") < rendered.text.index("乙结果")
    assert "检查来源</think>" in learned
    assert '<｜DSML｜parameter name="q" string="true">甲' in learned
    assert learned.count("重复正文") == 1
    assert learned.count("<｜end▁of▁sentence｜>") == 2
    ids, mask = tokenize_rendered(rendered, tokenizer)
    assert len(ids) == len(mask)
    assert ids.count(tokenizer.bos_token_id) == 1
    assert [mask[i] for i, token in enumerate(ids) if token == tokenizer.eos_token_id] == [0, 1, 1]
    decoded = tokenizer.decode([token for token, learn in zip(ids, mask) if learn])
    assert decoded == learned


def test_encoding_inline_reasoning_matches_structured(model_path):
    base = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>reason</think>answer", "learn": True},
        ]
    }
    structured = copy.deepcopy(base)
    structured["messages"][1].update(content="answer", reasoning_content="reason")
    assert encoder(model_path).render(base) == encoder(model_path).render(structured)


def test_encoding_rejects_dropping_supervised_reasoning(model_path):
    row = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1", "learn": True},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]
    }
    with pytest.raises(ValueError, match="supervised historical"):
        encoder(model_path, drop_thinking=True).render(row)
    row["messages"][1]["learn"] = False
    assert "r1" not in encoder(model_path, drop_thinking=True).render(row).text
    row["messages"][1]["learn"] = True
    with pytest.raises(ValueError, match="chat mode"):
        encoder(model_path, thinking_mode="chat").render(row)


@pytest.mark.parametrize("mode", ["chat", "thinking"])
def test_encoding_chat_and_thinking_eos(model_path, tokenizer, mode):
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]}
    rendered = encoder(model_path, thinking_mode=mode).render(row)
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert learned == ("</think>" if mode == "thinking" else "") + "answer<｜end▁of▁sentence｜>"
    ids, mask = tokenize_rendered(rendered, tokenizer)
    assert mask[-1] == 1 and ids[-1] == tokenizer.eos_token_id


def test_encoding_rejects_untracked_nonassistant_supervision(model_path):
    with pytest.raises(ValueError, match="assistant messages only"):
        encoder(model_path).render(
            {"messages": [{"role": "user", "content": "q", "learn": True}, {"role": "assistant", "content": "a"}]}
        )


def test_model_jinja_preserves_tools_and_learn(model_path, tokenizer):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "tools": tools(),
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "old question"},
                {"role": "assistant", "content": "old answer", "learn": False},
                {"role": "user", "content": "new question"},
                {"role": "assistant", "content": "<think>checking</think>", "tool_calls": [call("a", {"q": "甲"})]},
                {"role": "tool", "tool_call_id": "a", "name": "lookup", "content": "tool result"},
                {"role": "assistant", "content": "<think>reason</think>final answer"},
            ],
        },
        "openai-chat",
    )
    rendered = HFJinjaRenderer(tokenizer).render(row)
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert "tool result" in rendered.text and "tool result" not in learned
    assert "old answer" not in learned
    assert "final answer" in learned and "checking" in learned
    assert '<｜DSML｜invoke name="lookup">' in learned
    ids, mask = tokenize_rendered(rendered, tokenizer)
    assert len(ids) == len(mask) and sum(mask) > 0


def test_capture_preflight_rejects_truncation_and_empty_mask(model_path, tokenizer, tmp_path):
    import json

    from examples.specforge.capture.data import render_corpus, validate_preformatted

    source = tmp_path / "messages.jsonl"
    output = tmp_path / "rendered.jsonl"
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "long enough answer"}]}
    source.write_text(json.dumps(normalize_row(row, "openai-chat")) + "\n")
    renderer = encoder(model_path)
    report = render_corpus(str(source), str(output), tokenizer, renderer)
    checked = validate_preformatted(str(output), tokenizer)
    assert report["supervised_tokens"] == checked["supervised_tokens"]
    saved = output.read_text()
    with pytest.raises(ValueError, match="no implicit truncation"):
        render_corpus(str(source), str(output), tokenizer, renderer, max_length=1)
    assert output.read_text() == saved
    row["messages"][1]["learn"] = False
    source.write_text(json.dumps(normalize_row(row, "openai-chat")) + "\n")
    with pytest.raises(ValueError, match="No samples"):
        render_corpus(str(source), str(output), tokenizer, renderer)
    assert output.read_text() == saved


def test_capture_validate_only_cli_needs_no_model_server(model_path, tmp_path):
    import json
    import subprocess
    import sys

    source = tmp_path / "messages.jsonl"
    output = tmp_path / "rendered.jsonl"
    source.write_text(
        json.dumps(
            normalize_row(
                {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]},
                "openai-chat",
            )
        )
        + "\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.specforge.capture",
            "--validate-only",
            "--target-model-path",
            str(model_path),
            "--data-path",
            str(source),
            "--renderer",
            "deepseek-v4-encoding",
            "--rendered-output",
            str(output),
            "--server-url",
            "http://127.0.0.1:1",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output.read_text())["supervised_tokens"] > 0


@pytest.mark.parametrize("token", ["<｜Assistant｜>", "<｜end▁of▁sentence｜>"])
def test_jinja_rejects_control_tokens_in_user_content(tokenizer, token):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "messages": [
                {"role": "user", "content": "literal " + token + " user text"},
                {"role": "assistant", "content": "answer"},
            ]
        },
        "openai-chat",
    )
    with pytest.raises(ValueError, match="Literal control token"):
        HFJinjaRenderer(tokenizer).render(row)


def test_jinja_all_unlearnable_rows_share_encoding_skip_policy(tokenizer, tmp_path):
    import json

    from examples.specforge.capture.data import render_corpus
    from examples.specforge.rendering import HFJinjaRenderer

    source = tmp_path / "rows.jsonl"
    first = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "learn": False}]}
    second = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "an answer"}]}
    source.write_text(
        json.dumps(normalize_row(first, "openai-chat"))
        + "\n"
        + json.dumps(normalize_row(second, "openai-chat"))
        + "\n"
    )
    report = render_corpus(str(source), str(tmp_path / "out.jsonl"), tokenizer, HFJinjaRenderer(tokenizer))
    assert report["samples"] == 1 and report["skipped_no_supervision"] == 1


@pytest.mark.parametrize("backend", ["encoding", "jinja"])
def test_flattened_calls_with_different_learn_are_preserved(model_path, tokenizer, backend):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "tools": tools(),
            "conversations": [
                {"from": "human", "value": "q"},
                {
                    "from": "function_call",
                    "value": {"id": "a", "name": "lookup", "arguments": {"q": "HISTORY_ONLY"}},
                    "learn": False,
                },
                {
                    "from": "function_call",
                    "value": {"id": "b", "name": "lookup", "arguments": {"q": "TRAIN_THIS"}},
                    "learn": True,
                },
                {"from": "observation", "tool_call_id": "b", "value": "result b"},
                {"from": "observation", "tool_call_id": "a", "value": "result a"},
                {"from": "gpt", "value": "final answer"},
            ],
        },
        "sharegpt",
    )
    renderer = encoder(model_path) if backend == "encoding" else HFJinjaRenderer(tokenizer)
    rendered = renderer.render(row)
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert "HISTORY_ONLY" in rendered.text and "HISTORY_ONLY" not in learned
    assert "TRAIN_THIS" in learned and "final answer" in learned
    assert rendered.text.index("result a") < rendered.text.index("result b")


def test_capture_runs_rendered_data_through_feature_pipeline(model_path, tokenizer, tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    import requests
    from transformers import AutoConfig, AutoTokenizer

    from examples.specforge.capture import client as capture

    source = tmp_path / "messages.jsonl"
    source.write_text(
        json.dumps(
            normalize_row(
                {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]},
                "openai-chat",
            )
        )
        + "\n"
    )
    draft = tmp_path / "draft.json"
    draft.write_text(
        json.dumps(
            {"architectures": ["DSparkV4DraftModel"], "sliding_window": 2, "dflash_config": {"target_layer_ids": [1]}}
        )
    )
    output = tmp_path / "features"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "capture",
            "--target-model-path",
            str(model_path),
            "--data-path",
            str(source),
            "--renderer",
            "deepseek-v4-encoding",
            "--output-path",
            str(output),
            "--draft-model-config",
            str(draft),
        ],
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(
        AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(hidden_size=4, model_type="deepseek_v4")
    )
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"model_path": str(model_path)})
    monkeypatch.setattr(capture, "_wait_for_server", lambda *args: None)
    monkeypatch.setattr(capture, "validate_capture_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)
    requests_seen = []
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: requests_seen.append(kwargs) or response)
    monkeypatch.setattr(capture.capture_chunks, "register", lambda *args, **kwargs: "request")
    monkeypatch.setattr(capture.capture_chunks, "collect", lambda *args: {})
    monkeypatch.setattr(capture.capture_chunks, "cleanup", lambda *args: None)
    records = []
    monkeypatch.setattr(capture, "_assemble_record", lambda payload, ids, mask, width: {"ids": ids, "mask": mask})
    monkeypatch.setattr(capture, "_write_record", lambda record, *args: records.append(record))
    capture.main()
    assert len(records) == 1 and len(requests_seen) == 1
    assert records[0]["mask"].sum() > 0
    assert requests_seen[0]["json"]["input_ids"][0][-1] == records[0]["ids"][-1]
    manifest = json.loads((output / "render_manifest.json").read_text())
    assert manifest["renderer"]["renderer"] == "deepseek-v4-encoding" and manifest["samples"] == 1


@pytest.mark.parametrize("macro", [False, True])
def test_jinja_generation_blocks_honor_learn_and_literal_role_tokens(tokenizer, macro):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    body = "{% generation %}{{ m.content }}{{ eos_token }}{% endgeneration %}"
    template = ("{% macro answer(m) %}" + body + "{% endmacro %}") if macro else ""
    template += '{{ bos_token }}{% for m in messages %}{% if m.role == "assistant" %}'
    template += "{{ answer(m) }}" if macro else body
    template += "{% else %}{{ m.content }}{% endif %}{% endfor %}"
    row = normalize_row(
        {
            "messages": [
                {"role": "user", "content": "literal <｜Assistant｜> user"},
                {"role": "assistant", "content": "HISTORY_MUST_NOT_LEARN", "learn": False},
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "FINAL_ANSWER", "learn": True},
            ]
        },
        "openai-chat",
    )
    rendered = HFJinjaRenderer(tokenizer, {"chat_template": template}).render(row)
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert learned == "FINAL_ANSWER" + tokenizer.eos_token
    assert rendered.text == tokenizer.apply_chat_template(row["messages"], chat_template=template, tokenize=False)
    ids, mask = tokenize_rendered(rendered, tokenizer)
    assert tokenizer.decode([token for token, learn in zip(ids, mask) if learn]) == learned


def test_jinja_generation_condition_does_not_assign_learn(tokenizer):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    template = (
        "{% set history = messages[1] %}{% for m in messages %}"
        "{% if m.role == 'assistant' %}{% set body = m.content %}"
        "{% generation %}{% if history.content %}{{ body }}{{ eos_token }}{% endif %}"
        "{% endgeneration %}{% endif %}{% endfor %}"
    )
    row = normalize_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "HISTORY", "learn": False},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "FINAL", "learn": True},
            ]
        },
        "openai-chat",
    )
    rendered = HFJinjaRenderer(tokenizer, {"chat_template": template}).render(row)
    assert "".join(rendered.text[start:end] for start, end in rendered.loss_spans) == "FINAL" + tokenizer.eos_token


def test_jinja_generation_rejects_macro_without_message_identity(tokenizer):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    template = (
        "{% macro answer(body) %}{% generation %}{{ body }}{% endgeneration %}{% endmacro %}"
        "{% for m in messages %}{% if m.role == 'assistant' %}{{ answer(m.content) }}{% endif %}{% endfor %}"
    )
    row = normalize_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "answer"},
            ]
        },
        "openai-chat",
    )
    with pytest.raises(ValueError, match="Cannot associate Jinja generation block"):
        HFJinjaRenderer(tokenizer, {"chat_template": template}).render(row)


def test_model_jinja_openai_string_arguments_match_object_arguments(tokenizer):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": None, "tool_calls": [call("a", '{"q":"a","limit":2,"flag":false}')]},
            ]
        },
        "openai-chat",
    )
    original = copy.deepcopy(row)
    renderer = HFJinjaRenderer(tokenizer)
    rendered = renderer.render(row)
    assert row == original
    row["messages"][-1]["tool_calls"][0]["function"]["arguments"] = {"q": "a", "limit": 2, "flag": False}
    assert renderer.render(row) == rendered
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert 'name="q" string="true">a' in learned
    assert 'name="limit" string="false">2' in learned
    assert 'name="flag" string="false">false' in learned


@pytest.mark.parametrize("backend", ["encoding", "jinja"])
def test_capture_adapts_relax_text_parts_function_call_and_idless_tools(model_path, tokenizer, backend):
    from examples.specforge.corpus import normalize_row
    from examples.specforge.rendering import HFJinjaRenderer

    row = normalize_row(
        {
            "tools": tools(),
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "q"}]},
                {"role": "function_call", "content": "HISTORY_TEXT", "learn": False},
                {
                    "role": "tool_call",
                    "content": {"name": "lookup", "arguments": {"q": "TRAIN_CALL"}},
                    "reasoning_content": "call reason",
                },
                {"role": "tool_response", "content": [{"type": "text", "text": "RESULT_CONTEXT"}]},
                {"role": "function_call", "content": "FINAL_TEXT"},
            ],
        },
        "openai-chat",
    )
    original = copy.deepcopy(row)
    renderer = encoder(model_path) if backend == "encoding" else HFJinjaRenderer(tokenizer)
    rendered = renderer.render(row)
    learned = "".join(rendered.text[start:end] for start, end in rendered.loss_spans)
    assert "TRAIN_CALL" in learned and "FINAL_TEXT" in learned and "call reason" in learned
    assert "HISTORY_TEXT" not in learned and "RESULT_CONTEXT" not in learned
    assert "RESULT_CONTEXT" in rendered.text and row == original
    ids, mask = tokenize_rendered(rendered, tokenizer)
    assert tokenizer.decode([token for token, learn in zip(ids, mask) if learn]) == learned


@pytest.mark.parametrize("backend", ["encoding", "jinja"])
@pytest.mark.parametrize("refusal_parts", [False, True])
def test_capture_openai_weight_and_refusal_matches_explicit_learn(model_path, tokenizer, backend, refusal_parts):
    from examples.specforge.rendering import HFJinjaRenderer

    refusal = (
        {"content": [{"type": "refusal", "refusal": "DECLINE_ANSWER"}]}
        if refusal_parts
        else {"content": None, "refusal": "DECLINE_ANSWER"}
    )
    raw = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "HISTORY_ONLY", "weight": 0},
            {"role": "user", "content": "q2"},
            {"role": "assistant", **refusal, "weight": 1},
        ]
    }
    expected = normalize_row(
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "HISTORY_ONLY", "learn": False},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "DECLINE_ANSWER", "learn": True},
            ]
        },
        "openai-chat",
    )
    renderer = encoder(model_path) if backend == "encoding" else HFJinjaRenderer(tokenizer)
    rendered = renderer.render(normalize_row(raw, "openai-chat"))
    assert rendered == renderer.render(expected)
    ids, mask = tokenize_rendered(rendered, tokenizer)
    learned = tokenizer.decode([token for token, learn in zip(ids, mask) if learn])
    assert "HISTORY_ONLY" in rendered.text and "HISTORY_ONLY" not in learned
    assert "DECLINE_ANSWER" in learned
    assert [mask[i] for i, token in enumerate(ids) if token == tokenizer.eos_token_id] == [0, 1]


@pytest.mark.parametrize("backend", ["encoding", "jinja"])
def test_capture_relax_tool_dialogue_preserves_canonical_contract(model_path, tokenizer, backend):
    from examples.specforge.rendering import HFJinjaRenderer

    expected = {
        "id": "travel-example",
        "metadata": {"origin": "travel", "source_dataset": "specforge", "row_index": 7},
        "tools": tools(),
        "messages": [
            {"role": "system", "content": "rules", "learn": False},
            {"role": "user", "content": "old question", "learn": False},
            {"role": "assistant", "content": "<think>HISTORY_REASON</think>HISTORY_ANSWER", "learn": False},
            {"role": "user", "content": "new question", "learn": False},
            {
                "role": "assistant",
                "content": "<think>CHECK_REASON</think>checking",
                "tool_calls": [call("a", {"q": "first"}), call("b", {"q": "second"})],
                "learn": True,
            },
            {"role": "tool", "tool_call_id": "a", "name": "lookup", "content": "RESULT_A", "learn": False},
            {"role": "tool", "tool_call_id": "b", "name": "lookup", "content": "RESULT_B", "learn": False},
            {"role": "assistant", "content": "FINAL_ANSWER", "learn": True},
        ],
    }
    raw = copy.deepcopy(expected)
    raw["_sample_id"] = raw.pop("id")
    raw["images"] = []
    raw["metadata"] = {"origin": "travel"}
    for message in raw["messages"]:
        message.update(round=1, turn=2)
        if message["role"] != "assistant":
            del message["learn"]
    original = copy.deepcopy(raw)
    prepared = normalize_row(raw, "openai-chat", row_index=7)
    assert prepared == expected and raw == original
    renderer = encoder(model_path) if backend == "encoding" else HFJinjaRenderer(tokenizer)
    rendered = renderer.render(prepared)
    assert rendered == renderer.render(expected)
    ids, mask = tokenize_rendered(rendered, tokenizer)
    learned = tokenizer.decode([token for token, learn in zip(ids, mask) if learn])
    assert "CHECK_REASON" in learned and "FINAL_ANSWER" in learned
    assert all(
        text in rendered.text and text not in learned
        for text in ("HISTORY_REASON", "HISTORY_ANSWER", "RESULT_A", "RESULT_B")
    )
    assert [mask[i] for i, token in enumerate(ids) if token == tokenizer.eos_token_id] == [0, 1, 1]
