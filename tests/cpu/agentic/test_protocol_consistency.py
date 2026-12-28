# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Golden tests for Chat Completions / Responses / Anthropic Messages
consistency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from relax.agentic.pipeline.runtime import SGLangMessageCompiler
from relax.agentic.session.service import (
    AgenticSessionShard,
    _normalized_anthropic_request,
    _normalized_chat_request,
    _normalized_responses_request,
)
from relax.agentic.session.state import SessionForest, check_messages, normalize_template_kwargs, normalize_tools
from relax.utils.data.minimax import IMAGE_TOKEN


if TYPE_CHECKING:
    from collections.abc import Callable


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
@pytest.mark.parametrize("split_results", [True, False])
async def test_minimax_tool_observation_compiles_with_committed_assistant_context(
    image_tokenizer: Any, tmp_path: Path, sampled_eos: bool, split_results: bool
) -> None:
    tokenizer = image_tokenizer
    tokenizer.chat_template = (
        "{% macro content_of(content) -%}"
        "{% if content is string %}{{ content }}{% else -%}"
        "{% for part in content -%}"
        "{% if part.type == 'image' %}{{ ']<]image[>[' }}{% else %}{{ part.text }}{% endif -%}"
        "{% endfor -%}{% endif -%}{% endmacro -%}"
        "{% set state = namespace(tool=none) -%}"
        "{% for message in messages -%}"
        "{% if message.role == 'assistant' and message.tool_calls -%}"
        "{% set state.tool = message.tool_calls[0].function.name -%}"
        "{{ 'assistant>calling ' ~ state.tool ~ eos_token ~ '\\n' -}}"
        "{% elif message.role == 'tool' -%}"
        "{% if not state.tool %}{{ raise_exception('tool call missing') }}{% endif -%}"
        "{{ state.tool ~ ': ' ~ content_of(message.content) ~ '\\n' -}}"
        "{% else %}{{ content_of(message.content) ~ '\\n' }}{% endif -%}"
        "{% endfor -%}"
        "{% if add_generation_prompt %}assistant>{% endif %}"
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "minimax_m3_vl"}))
    tokenizer.name_or_path = str(tmp_path)
    compiler = SGLangMessageCompiler(tokenizer=tokenizer, processor=None, cpu_executor=None)
    image = {"type": "image_url", "image_url": {"url": "https://example.com/result.png"}}
    user = {"role": "user", "content": [image]}
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": f"call_{i}", "function": {"name": "search", "arguments": json.dumps({"page": i})}} for i in (1, 2)
        ],
    }
    results = [
        {"role": "tool", "tool_call_id": "call_1", "content": "First result."},
        {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "Second. "}, image]},
    ]
    initial = await compiler.encode_messages([user], tools=[])
    assert initial.backend_prompt_ids == tokenizer.encode(f"{IMAGE_TOKEN}\nassistant>", add_special_tokens=False)

    forest = SessionForest.create_empty(session_id="tool-results")
    obs = forest.append_obs(
        parent_state_hash=forest.root_state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[user],
        train_token_delta=initial.train_prompt_ids,
        rollout_token_delta=initial.backend_prompt_ids,
        tools=[],
        chat_template_kwargs={},
    )
    committed = tokenizer.encode("calling search", add_special_tokens=False)
    if sampled_eos:
        committed.append(tokenizer.eos_token_id)
    logprobs = [-0.01 * i for i in range(1, len(committed) + 1)]
    response = forest.append_resp(
        parent_state_hash=obs.state_hash,
        rollout_id=0,
        abort_count=0,
        messages_delta=[call],
        token_delta=committed.copy(),
        logprob_delta=logprobs.copy(),
    )
    for batch in [results[:1], results] if split_results else [results]:
        history = [user, call, *batch]
        parent, delta = AgenticSessionShard._match_parent_state(
            forest=forest, messages=history, tools=[], chat_template_kwargs={}
        )
        assert parent is response
        encoded = await compiler.encode_observation_delta(
            delta, tools=[], previous_message=parent.messages_delta[-1], previous_token=parent.rollout_token_delta[-1]
        )
        leaf = forest.append_obs(
            parent_state_hash=parent.state_hash,
            rollout_id=0,
            abort_count=0,
            messages_delta=delta,
            train_token_delta=encoded.train_prompt_ids,
            rollout_token_delta=encoded.backend_prompt_ids,
        )
        full = await compiler.encode_messages(history, tools=[])
        sample = forest.build_sample(leaf_state_hash=leaf.state_hash, tokenizer=tokenizer)
        expected = f"{IMAGE_TOKEN}\nassistant>calling search[e~[\nsearch: First result.\n"
        if len(batch) == 2:
            expected += f"search: Second. {IMAGE_TOKEN}\n"
        assert sample.rollout_tokens == sample.tokens == full.backend_prompt_ids
        assert sample.tokens == tokenizer.encode(expected + "assistant>", add_special_tokens=False)
        assert sample.tokens[len(initial.train_prompt_ids) :][: len(committed)] == committed
        assert sample.loss_mask == [1] * len(committed) + [0] * len(encoded.train_prompt_ids)
        assert sample.rollout_log_probs[: len(committed)] == logprobs
    assert image["type"] == "image_url"
    assert call["tool_calls"][0]["function"]["arguments"] == '{"page": 1}'


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_tool_observation_uses_active_template_even_with_minimax_image_vocab(
    image_tokenizer: Any, tmp_path: Path, override: bool
) -> None:
    tokenizer = image_tokenizer
    template = (
        "{% for msg in messages %}{% if msg.role == 'tool' %}{{ msg.content[0].image_url.url }}"
        "{% else %}{{ msg.content }}{% endif %}{% endfor %}"
    )
    if override:
        # The MiniMax tokenizer can merge the calibration period with the URL scheme.
        tokenizer.add_tokens([".https"])
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "minimax_m3_vl"}))
        tokenizer.name_or_path = str(tmp_path)
        tokenizer.chat_template = "{{ messages[-1].role }}"
    else:
        tokenizer.chat_template = template
    compiler = SGLangMessageCompiler(tokenizer=tokenizer, processor=None, cpu_executor=None)
    image = {"type": "image_url", "image_url": {"url": "https://example.org/result.png"}}
    encoded = await compiler.encode_observation_delta(
        [{"role": "tool", "content": [image]}],
        tools=[],
        chat_template_kwargs={"chat_template": template} if override else {},
        previous_message={
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "function": {"name": "search", "arguments": "{}"}}],
        },
        previous_token=tokenizer.eos_token_id,
    )
    assert encoded.backend_prompt_ids == tokenizer.encode("https://example.org/result.png", add_special_tokens=False)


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
