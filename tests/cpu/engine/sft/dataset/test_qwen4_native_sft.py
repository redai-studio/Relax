# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os

import pytest
from transformers import AutoTokenizer

from relax.engine.sft.dataset.chat_template import qwen4_chat_messages, render_with_loss_mask
from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample


@pytest.fixture(scope="module")
def tokenizer():
    source = os.environ.get("QWEN4_SOURCE_DIR")
    if not source:
        pytest.skip("Set QWEN4_SOURCE_DIR to the Qwen4 checkpoint")
    return AutoTokenizer.from_pretrained(source, trust_remote_code=True, local_files_only=True)


def _sample(*messages):
    return CanonicalSample(
        list(messages),
        {"source_dataset": "test", "row_index": 0, "apply_chat_template_kwargs": {"reasoning_effort": "high"}},
    )


def test_explicit_reasoning_keeps_literal_content():
    answer = "<think>example</think>"
    sample = _sample(CanonicalMessage("assistant", answer, True, reasoning_content="actual thinking"))
    assert qwen4_chat_messages(sample) == [
        {"role": "assistant", "content": answer, "reasoning_content": "actual thinking"}
    ]


@pytest.mark.parametrize(
    "embedded",
    [
        "<think>private</think>answer",
        [{"type": "text", "text": "<think>pri"}, {"type": "text", "text": "vate</think>answer"}],
    ],
)
def test_embedded_reasoning_matches_native_structured_tokens_and_masks(tokenizer, embedded):
    user = CanonicalMessage("user", "question", False)
    sample = _sample(user, CanonicalMessage("assistant", embedded, True, reasoning_content=""))
    expected = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "reasoning_content": "private", "content": "answer"},
        ],
        tokenize=True,
        add_generation_prompt=False,
        reasoning_effort="high",
    )
    for mask_reasoning in (True, False):
        ids, mask = render_with_loss_mask(
            sample,
            tokenizer=tokenizer,
            mask_reasoning=mask_reasoning,
            apply_chat_template_kwargs={"reasoning_effort": "off"},
        )
        assert ids.tolist() == expected
        learned = tokenizer.decode(ids[mask.bool()].tolist())
        assert "answer" in learned
        assert ("private" in learned) == (not mask_reasoning)


@pytest.mark.parametrize("multipart", [False, True])
def test_mask_reasoning_rejects_ambiguous_embedded_boundary(tokenizer, multipart):
    reasoning, answer = "Quote </think> then keep thinking", "Apple."
    parts = ["<think>Quote </think>", " then keep thinking</think>Apple."]
    content = [{"type": "text", "text": part} for part in parts] if multipart else "".join(parts)
    user = CanonicalMessage("user", "question", False)
    sample = _sample(user, CanonicalMessage("assistant", content, True))
    with pytest.raises(ValueError, match="reasoning_content"):
        render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=True)
    _, unmasked = render_with_loss_mask(sample, tokenizer=tokenizer, mask_reasoning=False)
    assert unmasked.any()

    explicit = _sample(user, CanonicalMessage("assistant", answer, True, reasoning_content=reasoning))
    ids, mask = render_with_loss_mask(explicit, tokenizer=tokenizer, mask_reasoning=True)
    learned = tokenizer.decode(ids[mask.bool()].tolist())
    assert answer in learned and "keep thinking" not in learned


def test_function_call_learn_mask_keeps_turn_alignment(tokenizer):
    call = [{"type": "function", "function": {"name": "lookup", "arguments": {}}}]
    sample = _sample(
        CanonicalMessage("user", "question", False),
        CanonicalMessage("function_call", "", False, tool_calls=call),
        CanonicalMessage("tool", "context", False),
        CanonicalMessage("function_call", "result", True),
        CanonicalMessage("assistant", "skipped", False),
    )
    ids, mask = render_with_loss_mask(sample, tokenizer=tokenizer)
    rendered, learned = (tokenizer.decode(values.tolist()) for values in (ids, ids[mask.bool()]))
    assert "lookup" in rendered and "skipped" in rendered
    assert "result" in learned and "lookup" not in learned and "skipped" not in learned
