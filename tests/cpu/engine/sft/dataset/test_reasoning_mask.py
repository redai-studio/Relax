# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Reasoning-loss contracts through real tokenization and the native
dataset."""

import json
from copy import deepcopy

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from relax.engine.sft.dataset.chat_template import render_to_text, render_with_loss_mask
from relax.engine.sft.dataset.qwen_chat_template_patch import _QWEN38_PRESERVE_HISTORY_GATE
from relax.engine.sft.dataset.streaming import SFTStreamingDataset, _build_canonical_sample_from_row
from relax.utils.sft_utils import align_loss_mask_for_sft
from tests.cpu.engine.sft.dataset.test_chat_template import (
    _ds_sample,
    _FakeDeepSeekTokenizer,
    _FakeFastTokenizerNoGenerationMarker,
    _FakeGemma4ToolTokenizer,
)


def _tokenizer(native=False):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: i for i, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    body = (
        "{% if message.reasoning_content is defined %}"
        "{{ '<think>\\n' + message.reasoning_content + '\\n</think>' }}{% endif %}"
        "{{ message.content or '' }}"
        "{% for call in message.get('tool_calls', []) %}"
        "{{ '<tool_call>' + call.function.name + '</tool_call>' }}{% endfor %}"
        "{{ '<|im_end|>\\n' }}"
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' }}"
        + (
            "{% if message.role == 'assistant' %}{% generation %}"
            + body
            + "{% endgeneration %}{% else %}"
            + body
            + "{% endif %}"
            if native
            else body
        )
        + "{% endfor %}"
    )
    return tokenizer


def _sample(messages, *, multimodal_keys=None):
    return _build_canonical_sample_from_row(
        {"messages": messages},
        row_index=0,
        prompt_key="messages",
        label_key=None,
        multimodal_keys=multimodal_keys,
        metadata_key="metadata",
        tool_key="tools",
        system_prompt=None,
        require_response=True,
        source_name="test",
    )


@pytest.fixture
def mimo_tokenizer():
    tokenizer = _tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": ["<think>", "</think>", "<|im_end|>"]})
    # MiMo generates the opening tag in thinking mode and prefills the empty block in chat mode.
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{% set content = message.content if message.content is string "
        "else message.content | map(attribute='text', default='<image>') | join %}"
        "{% if message.role == 'assistant' %}"
        "{% set reasoning = message.get('reasoning_content', '') %}"
        "{{ '<|im_start|>assistant\\n<think>' ~ reasoning ~ '</think>' ~ content }}"
        "{% else %}{{ '<|im_start|>' ~ message.role ~ '\\n' ~ content }}{% endif %}"
        "{{ '<|im_end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
        "{% if enable_thinking is false %}{{ '<think></think>' }}{% endif %}{% endif %}"
    )
    return tokenizer


def test_mimo_empty_think_mask_preserves_nonempty_reasoning_and_rendered_text(mimo_tokenizer):
    sample = _sample(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": [{"type": "text", "text": "<think>\nWHY</think>ANSWER"}]},
            {"role": "user", "content": "Follow-up"},
            {"role": "assistant", "content": "FINAL"},
        ]
    )
    ids, mask = render_with_loss_mask(sample, tokenizer=mimo_tokenizer, ignore_empty_think=True)
    rendered = render_to_text(sample, tokenizer=mimo_tokenizer)
    assert mimo_tokenizer.decode(ids) == rendered
    assert rendered.count("<think>") == 2
    assert mimo_tokenizer.decode(ids[mask.bool()]) == "<think>\nWHY</think>ANSWER<|im_end|>FINAL<|im_end|>"


@pytest.mark.parametrize(
    "dataset_flag,override,thinking",
    [
        (False, None, False),
        (False, {"enable_thinking": True}, True),
        (True, {"enable_thinking": False}, False),
        (False, {"thinking": True}, True),
        (False, {"thinking_mode": "thinking"}, True),
        (True, {"thinking_mode": "chat"}, False),
    ],
)
def test_mimo_last_round_loss_starts_at_native_generation_boundary(mimo_tokenizer, dataset_flag, override, thinking):
    history = [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "Question"},
    ]
    sample = _sample([*history, {"role": "assistant", "content": "ANSWER"}])
    sample.metadata["chat_template_kwargs"] = {"enable_thinking": dataset_flag}
    if override is not None:
        sample.metadata["apply_chat_template_kwargs"] = override
    ids, mask = render_with_loss_mask(
        sample,
        tokenizer=mimo_tokenizer,
        last_turn_only=True,
        apply_chat_template_kwargs={"enable_thinking": not thinking},
    )
    prefix = mimo_tokenizer.apply_chat_template(
        history, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=thinking
    )
    assert ids[: len(prefix)].tolist() == prefix
    assert not mask[: len(prefix)].any()
    assert align_loss_mask_for_sft(mask)[len(prefix) - 1] == 1
    expected = "<think></think>ANSWER<|im_end|>" if thinking else "ANSWER<|im_end|>"
    assert mimo_tokenizer.decode(ids[mask.bool()]) == expected


def test_mimo_masks_thinking_across_text_blocks_and_preserves_media(mimo_tokenizer):
    content = [
        {"type": "text", "text": "  <thi"},
        {"type": "text", "text": "nk>WHY</thi"},
        {"type": "text", "text": "nk>ANSWER"},
        {"type": "image", "image": "example.png"},
        {"type": "text", "text": "TAIL"},
    ]
    sample = _sample([{"role": "assistant", "content": content}], multimodal_keys={"image": "images"})
    original = deepcopy(sample.messages)
    ids, mask = render_with_loss_mask(sample, tokenizer=mimo_tokenizer, mask_reasoning=True)
    rendered = render_to_text(sample, tokenizer=mimo_tokenizer)
    assert (
        mimo_tokenizer.decode(ids)
        == rendered
        == "<|im_start|>assistant\n<think>WHY</think>ANSWER<image>TAIL<|im_end|>"
    )
    assert mimo_tokenizer.decode(ids[mask.bool()]) == "ANSWER<image>TAIL<|im_end|>"
    assert sample.messages == original


def test_mimo_rejects_duplicate_reasoning_sources(mimo_tokenizer):
    sample = _sample([{"role": "assistant", "content": "<think>WHY</think>ANSWER", "reasoning_content": "OTHER"}])
    with pytest.raises(ValueError, match="both reasoning_content and a leading"):
        render_with_loss_mask(sample, tokenizer=mimo_tokenizer)


def test_mimo_template_override_keeps_custom_chatml_behavior(mimo_tokenizer):
    sample = _sample([{"role": "assistant", "content": "<think>\nWHY</think>ANSWER"}])
    sample.metadata["chat_template_kwargs"] = {"enable_thinking": False}
    custom = (
        "<|im_start|>assistant\n{% if enable_thinking %}{{ messages[0].content }}{% else %}CHAT{% endif %}<|im_end|>"
    )
    ids, mask = render_with_loss_mask(
        sample, tokenizer=mimo_tokenizer, apply_chat_template_kwargs={"chat_template": custom, "enable_thinking": True}
    )
    assert mimo_tokenizer.decode(ids) == "<|im_start|>assistant\n<think>\nWHY</think>ANSWER<|im_end|>"
    assert mimo_tokenizer.decode(ids[mask.bool()]) == "WHY</think>ANSWER<|im_end|>"


@pytest.fixture
def qwen38_tokenizer():
    tokenizer = _tokenizer()
    tokenizer.chat_template = (
        "{%- set ns = namespace(last_query_index=0) -%}"
        "{%- for message in messages -%}"
        "{{- '<|im_start|>' + message.role + '\\n' -}}"
        "{%- if message.role == 'assistant' -%}"
        "{%- set reasoning_content = message.get('reasoning_content', '') -%}"
        + _QWEN38_PRESERVE_HISTORY_GATE
        + "{{- '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' -}}"
        "{%- endif -%}"
        "{%- endif -%}"
        "{%- if message.content is string -%}{{- message.content -}}"
        "{%- else -%}{{- message.content | map(attribute='text') | join -}}{%- endif -%}"
        "{{- '<|im_end|>\\n' -}}"
        "{%- endfor -%}"
    )
    return tokenizer


def test_qwen38_mask_rejects_ambiguous_embedded_reasoning(qwen38_tokenizer):
    sample = _sample(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "<think>A literal </think> SECOND_SECRET</think>\n\nANSWER"},
        ]
    )
    kwargs = {"tokenizer": qwen38_tokenizer, "apply_chat_template_kwargs": {"reasoning_effort": "low"}}
    with pytest.raises(ValueError, match="provide separate reasoning_content and content fields"):
        render_with_loss_mask(sample, mask_reasoning=True, **kwargs)

    ids, mask = render_with_loss_mask(sample, mask_reasoning=False, **kwargs)
    assert "ANSWER" in qwen38_tokenizer.decode(ids[mask.bool()])


@pytest.mark.parametrize(
    "reasoning,ignore_empty_think",
    [("A literal </think> SECOND_SECRET", False), ("</think> SECOND_SECRET", True)],
)
def test_qwen38_mask_keeps_literal_close_tag_in_structured_reasoning(qwen38_tokenizer, reasoning, ignore_empty_think):
    sample = _sample(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "reasoning_content": reasoning, "content": "ANSWER"},
        ]
    )
    ids, mask = render_with_loss_mask(
        sample,
        tokenizer=qwen38_tokenizer,
        apply_chat_template_kwargs={"reasoning_effort": "low"},
        mask_reasoning=True,
        ignore_empty_think=ignore_empty_think,
    )
    assert f"<think>\n{reasoning}\n</think>" in qwen38_tokenizer.decode(ids)
    assert qwen38_tokenizer.decode(ids[mask.bool()]).strip() == "ANSWER<|im_end|>"


def test_qwen38_mask_rejects_embedded_thinking_across_text_blocks(qwen38_tokenizer, tmp_path):
    path = tmp_path / "data.jsonl"
    content = [{"type": "text", "text": " \n<thi"}, {"type": "text", "text": "nk>SECRET</think>\n\nANSWER"}]
    messages = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": content}]
    path.write_text(json.dumps({"messages": messages}) + "\n")
    kwargs = {
        "tokenizer": qwen38_tokenizer,
        "prompt_key": "messages",
        "prefetch_max_cached": 0,
        "apply_chat_template_kwargs": {"reasoning_effort": "low"},
    }

    masked = SFTStreamingDataset(str(path), loss_mask_reasoning=True, **kwargs)
    try:
        with pytest.raises(ValueError, match="provide separate reasoning_content and content fields"):
            masked.get_batch(1)
    finally:
        masked.stop()

    unmasked = SFTStreamingDataset(str(path), loss_mask_reasoning=False, **kwargs)
    try:
        (sample,), _ = unmasked.get_batch(1)
        assert qwen38_tokenizer.decode(sample.tokens) == qwen38_tokenizer.apply_chat_template(
            messages, tokenize=False, reasoning_effort="low"
        )
    finally:
        unmasked.stop()


@pytest.mark.parametrize(
    "native,reasoning,tool_result",
    [
        (False, "SECRET", "RESULT"),
        (True, "SECRET", "RESULT"),
        (False, "literal </think> inside reasoning", "RESULT <tool_response>\nnot a boundary\n</tool_response>"),
    ],
)
def test_mask_keeps_input_and_learns_answer_tools_and_eos(native, reasoning, tool_result):
    tokenizer = _tokenizer(native)
    messages = [
        {"role": "user", "content": "Question"},
        {
            "role": "assistant",
            "content": "ANSWER with literal </think>",
            "reasoning_content": reasoning,
            "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {}}}],
        },
        {"role": "tool", "content": tool_result},
        {"role": "assistant", "content": "FINAL", "reasoning_content": "FINAL_REASON"},
    ]
    original = deepcopy(messages)
    sample = _sample(messages)
    before_ids, before_mask = render_with_loss_mask(sample, tokenizer=tokenizer)
    ids, mask = render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=True)
    assert torch.equal(ids, before_ids)
    assert torch.all(mask <= before_mask)
    learned = tokenizer.decode(ids[mask.bool()])
    assert learned == "ANSWER with literal </think><tool_call>lookup</tool_call><|im_end|>\nFINAL<|im_end|>\n"
    assert messages == original


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("last_only", [False, True])
def test_mask_composes_with_step_exclusion_and_last_round(native, last_only):
    tokenizer = _tokenizer(native)
    sample = _sample(
        [
            {"role": "user", "content": "FIRST"},
            {"role": "assistant", "content": "HISTORY", "reasoning_content": "OLD_REASON"},
            {"role": "user", "content": "SECOND"},
            {"role": "assistant", "content": "EXCLUDED", "reasoning_content": "SKIP", "step_loss_mask": 0},
            {"role": "assistant", "content": "ANSWER", "reasoning_content": "CURRENT"},
        ]
    )
    ids, mask = render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=True, last_turn_only=last_only)
    learned = tokenizer.decode(ids[mask.bool()])
    assert learned == ("" if last_only else "HISTORY<|im_end|>\n") + "ANSWER<|im_end|>\n"
    assert "OLD_REASON" in tokenizer.decode(ids) and "EXCLUDED" in tokenizer.decode(ids)


@pytest.mark.parametrize(
    ("reasoning", "prefill", "expected"),
    [
        ("", "", "<think></think>\nANSWER"),
        ("", "<think></think>", "\nANSWER"),
        ("</think> hidden", "<think></think>", "\nANSWER"),
    ],
)
def test_chatml_disabled_thinking_preserves_answer_whitespace(reasoning, prefill, expected):
    tokenizer = _tokenizer()
    tokenizer.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n"
        "{% if m.role == 'assistant' %}<think>{{ m.reasoning_content }}</think>{% endif %}"
        "{{ m.content }}<|im_end|>{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is false %}" + prefill + "{% endif %}{% endif %}"
    )
    sample = _sample(
        [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "\nANSWER", "reasoning_content": reasoning},
        ]
    )
    ids, mask = render_with_loss_mask(
        sample,
        tokenizer=tokenizer,
        apply_chat_template_kwargs={"enable_thinking": False},
        mask_reasoning=bool(reasoning),
    )
    assert tokenizer.decode(ids[mask.bool()]) == expected + "<|im_end|>"


@pytest.mark.parametrize("ignore_empty", [False, True])
def test_empty_thinking_option_still_controls_trailing_whitespace(ignore_empty):
    tokenizer = _tokenizer(native=True)
    sample = _sample([{"role": "assistant", "content": "\n\nANSWER", "reasoning_content": ""}])
    ids, mask = render_with_loss_mask(
        sample, tokenizer=tokenizer, mask_reasoning=True, ignore_empty_think=ignore_empty
    )
    assert tokenizer.decode(ids[mask.bool()]) == ("" if ignore_empty else "\n\n") + "ANSWER<|im_end|>\n"


@pytest.mark.parametrize("content", ["<think>unfinished", "<think>secret</think>answer </think>"])
def test_ambiguous_or_incomplete_embedded_thinking_fails(content):
    with pytest.raises(ValueError, match="thinking block"):
        render_with_loss_mask(
            _sample([{"role": "assistant", "content": content}]), tokenizer=_tokenizer(), mask_reasoning=True
        )


def test_embedded_thinking_and_answer_literal_tags():
    tokenizer = _tokenizer()
    for content, learned in [
        ("<think>SECRET</think>ANSWER", "ANSWER"),
        ("<think></think>ANSWER </think>", "ANSWER </think>"),
        ("ANSWER mentions <think>literal</think>", "ANSWER mentions <think>literal</think>"),
    ]:
        ids, mask = render_with_loss_mask(
            _sample([{"role": "assistant", "content": content}]),
            tokenizer=tokenizer,
            mask_reasoning=True,
        )
        assert tokenizer.decode(ids[mask.bool()]) == learned + "<|im_end|>\n"


def test_token_crossing_reasoning_boundary_is_excluded():
    class PairTokenizer(_FakeFastTokenizerNoGenerationMarker):
        @staticmethod
        def _tokenize(text):
            offsets = [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
            return list(range(len(offsets))), offsets

    tokenizer = PairTokenizer()
    sample = _sample([{"role": "assistant", "content": "<think>SECRET</think>ANSWER"}])
    text = tokenizer.apply_chat_template(
        [{"role": "assistant", "content": sample.messages[0].content}], tokenize=False
    )
    boundary = text.index("ANSWER")
    assert boundary % 2 == 1
    before_ids, before_mask = render_with_loss_mask(sample, tokenizer=tokenizer)
    ids, mask = render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=True)
    assert torch.equal(ids, before_ids)
    assert before_mask[boundary // 2] == 1 and mask[boundary // 2] == 0
    assert mask[boundary // 2 + 1] == 1


def test_native_dataset_reads_jsonl_and_applies_reasoning_policy(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "QUESTION"},
                    {"role": "assistant", "content": "ANSWER", "reasoning_content": "SECRET"},
                ]
            }
        )
        + "\n"
    )
    tokenizer = _tokenizer()
    dataset = SFTStreamingDataset(
        str(path), tokenizer=tokenizer, prompt_key="messages", prefetch_max_cached=0, loss_mask_reasoning=True
    )
    try:
        samples, _ = dataset.get_batch(1)
        assert "SECRET" in tokenizer.decode(samples[0].tokens)
        assert tokenizer.decode(samples[0].tokens[samples[0].loss_mask.bool()]) == "ANSWER<|im_end|>\n"
    finally:
        dataset.stop()


def test_deepseek_reasoning_is_masked_without_changing_input():
    sample = _ds_sample("<think>\nSECRET\n</think>\nANSWER")
    tokenizer = _FakeDeepSeekTokenizer()
    before, _ = render_with_loss_mask(sample, tokenizer=tokenizer)
    ids, mask = render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=True)
    assert torch.equal(ids, before)
    assert "".join(chr(i) for i in ids[mask.bool()].tolist()) == "\nANSWER<｜end▁of▁sentence｜>"


def test_gemma_thinking_override_still_masks_reasoning(monkeypatch):
    monkeypatch.setenv("GEMMA4_SFT_THINKING", "1")
    tokenizer = _FakeGemma4ToolTokenizer()
    sample = _sample(
        [
            {"role": "user", "content": "Q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": {}}}],
            },
            {"role": "tool", "content": "RESULT", "tool_call_id": "call_1", "name": "lookup"},
            {"role": "assistant", "content": "ANSWER"},
        ]
    )
    before, before_mask = render_with_loss_mask(sample, tokenizer=tokenizer)
    assert "private" in "".join(chr(i) for i in before[before_mask.bool()].tolist())
    ids, mask = render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=True)
    assert torch.equal(ids, before)
    learned = "".join(chr(i) for i in ids[mask.bool()].tolist())
    assert "<|channel>" not in learned and "<channel|>" not in learned
    assert "private" not in learned and "RESULT" not in learned
    assert "ANSWER<turn|>" in learned and "call:lookup" in learned


def test_unknown_template_does_not_silently_ignore_mask():
    tokenizer = _tokenizer(native=True)
    tokenizer.chat_template = tokenizer.chat_template.replace("<|im_start|>", "<header>")
    with pytest.raises(ValueError, match="Reasoning masking requires"):
        render_with_loss_mask(
            _sample([{"role": "assistant", "content": "ANSWER", "reasoning_content": "SECRET"}]),
            tokenizer=tokenizer,
            mask_reasoning=True,
        )
