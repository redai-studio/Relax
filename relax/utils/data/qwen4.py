# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4's checkpoint-native token and supervision protocol."""

from typing import Any


def qwen4_chat_encoder(tokenizer: Any) -> Any:
    # HF loads remote tokenizers into revision-specific Python modules. Use
    # the same encoder as this tokenizer's apply_chat_template implementation.
    method = getattr(type(tokenizer), "apply_chat_template", None)
    return getattr(method, "__globals__", {}).get("Qwen4ChatEncoder")


def encode_qwen4_cpt(
    tokenizer: Any,
    messages: list[dict],
    tools: list[dict] | None,
    template_kwargs: dict,
    loss_mask: dict[str, int],
) -> tuple[list[int], list[int]]:
    """Apply role and image gates to native segments before media expansion."""
    encoder = qwen4_chat_encoder(tokenizer)(tokenizer)
    segments = encoder.encode(messages, tools=tools, **template_kwargs)
    roles = {"sys": "system", "asst": "assistant", "tc": "tool_call", "tool": "tool_response"}
    for segment in segments:
        role = segment.tag.split("/", 1)[0]
        weight = loss_mask.get(roles.get(role, role), 1)
        if segment.tag.endswith("/image"):
            weight *= loss_mask.get("image", 0)
        elif segment.tag.endswith(("/video", "/audio")):
            weight = 0
        segment.trainable = bool(weight)
    ids, labels = encoder.to_tokens_and_labels(segments)
    pad = getattr(tokenizer, "pad_token_id", None)
    mask = [
        int(label >= 0 and (token != pad or pad == tokenizer.eos_token_id))
        for token, label in zip(ids, labels, strict=True)
    ]
    return ids, mask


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
