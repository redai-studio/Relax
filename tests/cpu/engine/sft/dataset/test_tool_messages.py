# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Flattened tool-call canonicalization contracts."""

import json

import pytest

from relax.engine.sft.dataset import streaming as streaming_module
from relax.engine.sft.dataset.streaming import (
    _canonicalize_messages,
)


def test_canonicalize_messages_flattened_tool_calls_preserve_order_and_masks():
    existing = {"type": "function", "function": {"name": "first", "arguments": {}}}
    raw = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "checking", "tool_calls": [existing]},
        {"role": "tool_call", "content": '{"name":"second","arguments":{"q":"中文"}}'},
        {"role": "tool_call", "content": '{"name":"third"}', "learn": False},
        {"role": "tool_response", "content": "result"},
    ]
    original = json.dumps(raw)
    msgs = _canonicalize_messages(raw, require_response=True)
    assert [m.role for m in msgs] == ["user", "assistant", "assistant", "tool"]
    assert [m.learn for m in msgs] == [False, True, False, False]
    assert msgs[1].content == "checking"
    assert [c["function"]["name"] for c in msgs[1].tool_calls] == ["first", "second"]
    assert msgs[1].tool_calls[1]["function"]["arguments"] == {"q": "中文"}
    assert msgs[2].tool_calls[0]["function"]["name"] == "third"
    assert json.dumps(raw) == original


def test_streaming_flattened_tool_calls_with_multimodal_messages():
    row = {
        "messages": [
            {"role": "user", "content": "<image>look"},
            {"role": "tool_call", "content": '{"name":"search","arguments":{"q":"image"}}'},
            {"role": "tool", "content": "found"},
        ],
        "images": ["image.jpg"],
    }
    original = json.dumps(row)
    sample = streaming_module._build_canonical_sample_from_row(
        row,
        row_index=0,
        prompt_key="messages",
        label_key=None,
        multimodal_keys={"image": "images"},
        metadata_key="metadata",
        tool_key="tools",
        system_prompt=None,
        require_response=True,
        source_name="test",
    )
    assert sample.images == ["image.jpg"]
    assert [m.learn for m in sample.messages] == [False, True, False]
    assert sample.messages[1].content == ""
    assert sample.messages[1].tool_calls == [
        {"type": "function", "function": {"name": "search", "arguments": {"q": "image"}}}
    ]
    assert json.dumps(row) == original


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"name":null}'])
def test_canonicalize_messages_rejects_invalid_flattened_tool_call(content):
    with pytest.raises(ValueError):
        _canonicalize_messages([{"role": "tool_call", "content": content}], require_response=True)


@pytest.mark.parametrize("id_field", ["id", "tool_call_id"])
def test_flattened_call_preserves_id_reasoning_and_result_metadata(id_field):
    raw = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "before"},
        {
            "role": "tool_call",
            id_field: "call-1",
            "content": '{"name":"search","arguments":"{}"}',
            "reasoning_content": "why",
            "learn": True,
        },
        {"role": "tool_response", "content": "result", "tool_call_id": "call-1", "name": "search", "learn": False},
    ]
    original = json.dumps(raw)
    messages = _canonicalize_messages(raw, require_response=True)
    assert len(messages) == 4  # Reasoning cannot disappear into the previous assistant.
    assert messages[2].reasoning_content == "why"
    assert messages[2].tool_calls[0]["id"] == "call-1"
    assert messages[2].tool_calls[0]["function"]["arguments"] == {}
    assert messages[3].tool_call_id == "call-1" and messages[3].name == "search"
    assert json.dumps(raw) == original


@pytest.mark.parametrize("content", [None, "missing"])
def test_openai_call_only_assistant_may_omit_content(content):
    raw = {
        "role": "assistant",
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": {}}}],
        "learn": False,
    }
    if content is None:
        raw["content"] = None
    message = _canonicalize_messages([raw], require_response=False)[0]
    assert message.content == "" and message.learn is False and message.tool_calls == raw["tool_calls"]


@pytest.mark.parametrize(
    "role, expected", [("user", False), ("tool", False), ("assistant", True), ("function_call", True)]
)
def test_canonicalize_messages_null_learn_uses_role_default(role, expected):
    message = _canonicalize_messages([{"role": role, "content": "text", "learn": None}], require_response=False)[0]
    assert message.learn is expected


@pytest.mark.parametrize("weight", [0, 1])
@pytest.mark.parametrize("learn", ["missing", None, "matching"])
def test_canonicalize_messages_openai_weight_controls_supervision(weight, learn):
    raw = {"role": "assistant", "content": "answer", "weight": weight}
    if learn != "missing":
        raw["learn"] = bool(weight) if learn == "matching" else learn
    original = dict(raw)
    message = _canonicalize_messages([raw], require_response=False)[0]
    assert message.learn is bool(weight)
    assert raw == original


@pytest.mark.parametrize("weight", [0, 1])
def test_canonicalize_messages_rejects_conflicting_weight_and_learn(weight):
    raw = {"role": "assistant", "content": "answer", "weight": weight, "learn": not weight}
    with pytest.raises(ValueError, match="weight.*learn"):
        _canonicalize_messages([raw], require_response=False)


@pytest.mark.parametrize("weight", [-1, 2, 0.5, "0", False])
def test_canonicalize_messages_rejects_invalid_openai_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        _canonicalize_messages([{"role": "assistant", "content": "answer", "weight": weight}], require_response=False)


@pytest.mark.parametrize("content", ["missing", None, "", "Cannot comply."])
def test_canonicalize_messages_preserves_refusal_text(content):
    raw = {"role": "assistant", "refusal": "Cannot comply.", "weight": 0}
    if content != "missing":
        raw["content"] = content
    original = dict(raw)
    message = _canonicalize_messages([raw], require_response=False)[0]
    assert message.content == "Cannot comply." and message.learn is False
    assert raw == original


def test_canonicalize_messages_preserves_mixed_refusal_parts_without_mutation():
    raw = {
        "role": "assistant",
        "content": [{"type": "text", "text": "Sorry. "}, {"type": "refusal", "refusal": "Cannot comply."}],
    }
    original = json.dumps(raw)
    message = _canonicalize_messages([raw], require_response=True)[0]
    assert message.content == [{"type": "text", "text": "Sorry. "}, {"type": "text", "text": "Cannot comply."}]
    assert message.learn is True and json.dumps(raw) == original


@pytest.mark.parametrize(
    "fields",
    [
        {"content": "different", "refusal": "Cannot comply."},
        {"content": None, "refusal": 123},
        {"content": [{"type": "refusal", "refusal": None}]},
    ],
)
def test_canonicalize_messages_rejects_ambiguous_or_invalid_refusal(fields):
    with pytest.raises(ValueError, match="refusal"):
        _canonicalize_messages([{"role": "assistant", **fields}], require_response=False)
