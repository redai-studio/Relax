# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4's checkpoint-native SFT token and supervision protocol."""

from typing import Any


def qwen4_chat_encoder(tokenizer: Any) -> Any:
    # HF loads remote tokenizers into revision-specific Python modules. Use
    # the same encoder as this tokenizer's apply_chat_template implementation.
    method = getattr(type(tokenizer), "apply_chat_template", None)
    return getattr(method, "__globals__", {}).get("Qwen4ChatEncoder")


def encode_qwen4_sft(
    tokenizer: Any,
    messages: list[dict],
    tools: list[dict] | None,
    learn_assistant: list[bool],
    template_kwargs: dict,
    *,
    mask_reasoning: bool,
    ignore_empty_think: bool,
) -> tuple[list[int], list[int]]:
    encoder = qwen4_chat_encoder(tokenizer)(tokenizer)
    segments = encoder.encode(messages, tools=tools, **template_kwargs)
    # The checkpoint gives each segment its provenance and default supervision.
    # Restrict its labels for per-turn learning and optional reasoning masks.
    assistant = -1
    for i, segment in enumerate(segments):
        if segment.tag == "asst/role" and segment.text == "<|im_start|>assistant\n":
            assistant += 1
        if segment.trainable:
            empty_close = (
                ignore_empty_think
                and segment.tag == "asst/think"
                and segment.text == "</think>"
                and segments[i - 1].text == "<think>"
            )
            if not learn_assistant[assistant] or (mask_reasoning and segment.tag == "asst/think") or empty_close:
                segment.trainable = False
    ids, labels = encoder.to_tokens_and_labels(segments)
    return ids, [int(label >= 0) for label in labels]
