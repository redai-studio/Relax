# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Golden tests for Chat Completions / Responses / Anthropic Messages
consistency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from relax.agentic.pipeline.runtime import SGLangMessageCompiler
from relax.agentic.session.service import (
    _normalized_anthropic_request,
    _normalized_chat_request,
    _normalized_responses_request,
)
from relax.agentic.session.state import check_messages, normalize_template_kwargs, normalize_tools
from relax.utils.data.minimax import IMAGE_TOKEN


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CANONICAL_FIELDS = ("messages", "tools", "chat_template_kwargs")

PROTOCOL_NORMALIZERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "chat_completions": _normalized_chat_request,
    "responses": _normalized_responses_request,
    "anthropic_messages": _normalized_anthropic_request,
}

GOLDEN_CASES = ("text_tools", "text_list", "system_text_list", "image_url", "image_base64")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_fields(normalized: dict[str, Any]) -> dict[str, Any]:
    return {field: normalized[field] for field in CANONICAL_FIELDS}


@pytest.mark.parametrize("case_name", GOLDEN_CASES)
@pytest.mark.parametrize("protocol", sorted(PROTOCOL_NORMALIZERS))
def test_protocol_golden_fixture_matches_canonical(case_name: str, protocol: str) -> None:
    request = _load_json(FIXTURES / protocol / f"{case_name}.request.json")
    expected = _load_json(FIXTURES / f"{case_name}.canonical.json")
    normalized = PROTOCOL_NORMALIZERS[protocol](request)
    assert _canonical_fields(normalized) == expected


def test_chat_string_image_url_matches_canonical_image_fixture() -> None:
    request = _load_json(FIXTURES / "chat_completions" / "image_url_string.request.json")
    expected = _load_json(FIXTURES / "image_url.canonical.json")
    assert _canonical_fields(_normalized_chat_request(request)) == expected


@pytest.fixture
def image_tokenizer() -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="[e~[")
    tokenizer.add_special_tokens(
        {"additional_special_tokens": [IMAGE_TOKEN, "]<]start of image[>[", "]<]end of image[>["]}
    )
    return tokenizer


@pytest.mark.asyncio
@pytest.mark.parametrize("sampled_eos", [True, False])
async def test_minimax_tool_observation_compiles_with_committed_assistant_context(
    image_tokenizer: Any, sampled_eos: bool
) -> None:
    tokenizer = image_tokenizer
    tokenizer.chat_template = (
        "{% set ns_token = ']<]minimax[>[' -%}"
        "{% macro content_of(content) -%}"
        "{% if content is string %}{{ content }}{% else -%}"
        "{% for part in content -%}"
        "{% if part.type == 'image' %}{{ ']<]image[>[' }}{% else %}{{ part.text }}{% endif -%}"
        "{% endfor -%}{% endif -%}{% endmacro -%}"
        "{% set state = namespace(tool=none) -%}"
        "{% for message in messages -%}"
        "{% if message.role == 'assistant' and message.tool_calls -%}"
        "{% set state.tool = message.tool_calls[0].function.name -%}"
        "{{ 'calling ' ~ state.tool ~ eos_token ~ '\\n' -}}"
        "{% elif message.role == 'tool' -%}"
        "{% if not state.tool %}{{ raise_exception('tool call missing') }}{% endif -%}"
        "{{ state.tool ~ ': ' ~ content_of(message.content) ~ '\\n' -}}"
        "{% else %}{{ content_of(message.content) ~ '\\n' }}{% endif -%}"
        "{% endfor -%}"
        "{% if add_generation_prompt %}assistant>{% endif %}"
    )
    compiler = SGLangMessageCompiler(tokenizer=tokenizer, processor=None, cpu_executor=None)
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_0", "function": {"name": "search", "arguments": '{"term":"cup"}'}}],
    }
    image = {"type": "image_url", "image_url": {"url": "https://example.com/result.png"}}
    result = {
        "role": "tool",
        "tool_call_id": "call_0",
        "content": [{"type": "text", "text": "Found one result. "}, image],
    }

    initial = await compiler.encode_messages([{"role": "user", "content": [image]}], tools=[])
    assert initial.backend_prompt_ids == tokenizer.encode(f"{IMAGE_TOKEN}\nassistant>", add_special_tokens=False)

    committed = tokenizer.encode("calling search", add_special_tokens=False)
    if sampled_eos:
        committed.append(tokenizer.eos_token_id)
    encoded = await compiler.encode_observation_delta(
        [result], tools=[], previous_message=call, previous_token=committed[-1]
    )

    expected = tokenizer.encode(
        f"calling search[e~[\nsearch: Found one result. {IMAGE_TOKEN}\nassistant>", add_special_tokens=False
    )
    assert committed + encoded.backend_prompt_ids == expected
    assert image["type"] == "image_url"


@pytest.mark.asyncio
async def test_tool_observation_uses_active_template_even_with_minimax_image_vocab(image_tokenizer: Any) -> None:
    tokenizer = image_tokenizer
    tokenizer.chat_template = (
        "{% for msg in messages %}{% if msg.role == 'tool' %}{{ msg.content[0].image_url.url }}"
        "{% else %}{{ msg.content }}{% endif %}{% endfor %}"
    )
    compiler = SGLangMessageCompiler(tokenizer=tokenizer, processor=None, cpu_executor=None)
    image = {"type": "image_url", "image_url": {"url": "result.png"}}
    encoded = await compiler.encode_observation_delta([{"role": "tool", "content": [image]}], tools=[])
    assert encoded.backend_prompt_ids == tokenizer.encode("result.png", add_special_tokens=False)


def test_legal_images_unify_to_canonical_image_url_shape() -> None:
    image_url = "https://example.com/cat.png"
    data_url = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    chat = _normalized_chat_request(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {"type": "image_url", "image_url": image_url},
                    ],
                }
            ]
        }
    )
    responses = _normalized_responses_request(
        {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "see"},
                        {"type": "input_image", "image_url": image_url},
                    ],
                }
            ]
        }
    )
    anthropic = _normalized_anthropic_request(
        {
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {"type": "image", "source": {"type": "url", "url": image_url}},
                    ],
                }
            ],
        }
    )
    expected_part = {"type": "image_url", "image_url": {"url": image_url}}
    assert chat["messages"][0]["content"][1] == expected_part
    assert responses["messages"][0]["content"][1] == expected_part
    assert anthropic["messages"][0]["content"][1] == expected_part

    anthropic_b64 = _normalized_anthropic_request(
        {
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": data_url.split(",", 1)[1],
                            },
                        },
                    ],
                }
            ],
        }
    )
    assert anthropic_b64["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": data_url},
    }


def test_normalize_tools_drops_non_function_fields_and_stable_shape() -> None:
    tools = normalize_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {"type": "object"},
                    "strict": True,
                },
            },
            {"type": "unsupported", "function": {"name": "nope"}},
        ]
    )
    assert tools == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {"type": "object"},
                "description": "Search",
            },
        }
    ]


def test_normalize_template_kwargs_sorts_nested_keys() -> None:
    normalized = normalize_template_kwargs({"z": 1, "nested": {"b": 2, "a": 1}, "enable_thinking": True})
    assert list(normalized) == ["enable_thinking", "nested", "z"]
    assert list(normalized["nested"]) == ["a", "b"]
    assert check_messages([{"role": "user", "content": "hi"}]) == [{"role": "user", "content": "hi"}]
