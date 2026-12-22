# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import pytest

from examples.specforge.relax_adapter.corpus import normalize_row


def _prepare_message(raw):
    return normalize_row({"messages": [raw]}, "openai-chat")["messages"][0]


@pytest.mark.parametrize(
    "role, expected", [("user", False), ("tool", False), ("assistant", True), ("function_call", True)]
)
def test_prepare_data_null_learn_uses_role_default(role, expected):
    message = _prepare_message({"role": role, "content": "text", "learn": None})
    assert message["learn"] is expected


@pytest.mark.parametrize("weight", [0, 1])
@pytest.mark.parametrize("learn", ["missing", None, "matching"])
def test_prepare_data_openai_weight_controls_supervision(weight, learn):
    raw = {"role": "assistant", "content": "answer", "weight": weight}
    if learn != "missing":
        raw["learn"] = bool(weight) if learn == "matching" else learn
    original = dict(raw)
    message = _prepare_message(raw)
    assert message["learn"] is bool(weight)
    assert raw == original


@pytest.mark.parametrize("weight", [0, 1])
def test_prepare_data_rejects_conflicting_weight_and_learn(weight):
    raw = {"role": "assistant", "content": "answer", "weight": weight, "learn": not weight}
    with pytest.raises(ValueError, match="weight.*learn"):
        _prepare_message(raw)


@pytest.mark.parametrize("weight", [-1, 2, 0.5, "0", False])
def test_prepare_data_rejects_invalid_openai_weight(weight):
    with pytest.raises(ValueError, match="weight"):
        _prepare_message({"role": "assistant", "content": "answer", "weight": weight})


@pytest.mark.parametrize("content", ["missing", None, "", "Cannot comply."])
def test_prepare_data_preserves_refusal_text(content):
    raw = {"role": "assistant", "refusal": "Cannot comply.", "weight": 0}
    if content != "missing":
        raw["content"] = content
    original = dict(raw)
    message = _prepare_message(raw)
    assert message["content"] == "Cannot comply." and message["learn"] is False
    assert raw == original


def test_prepare_data_preserves_mixed_refusal_parts_without_mutation():
    raw = {
        "role": "assistant",
        "content": [{"type": "text", "text": "Sorry. "}, {"type": "refusal", "refusal": "Cannot comply."}],
    }
    original = json.dumps(raw)
    message = _prepare_message(raw)
    assert message["content"] == [{"type": "text", "text": "Sorry. "}, {"type": "text", "text": "Cannot comply."}]
    assert message["learn"] is True and json.dumps(raw) == original


@pytest.mark.parametrize(
    "fields",
    [
        {"content": "different", "refusal": "Cannot comply."},
        {"content": None, "refusal": 123},
        {"content": [{"type": "refusal", "refusal": None}]},
    ],
)
def test_prepare_data_rejects_ambiguous_or_invalid_refusal(fields):
    with pytest.raises(ValueError, match="refusal"):
        _prepare_message({"role": "assistant", **fields})


def test_prepare_data_maps_legacy_function_after_field_rename():
    row = normalize_row(
        {
            "messages": [
                {"speaker": "assistant", "function_call": {"name": "weather", "arguments": "{}"}},
                {"speaker": "function", "name": "weather", "content": "sunny"},
            ]
        },
        "openai-chat",
        conversation_key_map={"speaker": "role"},
    )
    call, result = row["messages"]
    assert call["content"] == "" and call["tool_calls"][0]["function"] == {"name": "weather", "arguments": {}}
    assert result == {"role": "tool", "content": "sunny", "name": "weather", "learn": False}
