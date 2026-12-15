# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiniMax chat template and image inputs."""

from collections.abc import Callable
from typing import Any


IMAGE_TOKEN = "]<]image[>["
_VISION_START = "]<]start of image[>["
_VISION_END = "]<]end of image[>["


def is_minimax_chat_template(template: str | None) -> bool:
    return bool(template and "]<]minimax[>[" in template)


def is_minimax_processor(processor: Any) -> bool:
    return IMAGE_TOKEN in (getattr(processor, "IMAGE_TOKEN", None), getattr(processor, "image_token", None))


def minimax_image_token_wrappers(tokenizer: Any) -> dict[int, tuple[int, int]]:
    get_vocab = getattr(tokenizer, "get_added_vocab", None)
    if not callable(get_vocab):
        return {}
    vocab = get_vocab()
    if all(name in vocab for name in (IMAGE_TOKEN, _VISION_START, _VISION_END)):
        return {vocab[IMAGE_TOKEN]: (vocab[_VISION_START], vocab[_VISION_END])}
    return {}


def render_image_slots(message: dict[str, Any]) -> dict[str, Any]:
    """Replace image URLs with slots only in the rendering copy."""
    content = message.get("content")
    if not isinstance(content, list) or not any(part.get("type") == "image_url" for part in content):
        return message
    return {
        **message,
        "content": [{"type": "image"} if part.get("type") == "image_url" else part for part in content],
    }


def render_agentic_prompt(
    render: Callable[[list[dict[str, Any]], list[dict[str, Any]]], tuple[str, str, str | None]],
    tokenizer: Any,
    messages: list[dict[str, Any]],
    context: list[dict[str, Any]],
    previous_message: dict[str, Any] | None,
    previous_token: int | None,
    *,
    chat_template: str | None,
) -> tuple[str, str, str | None]:
    """Render tool results with the assistant call required by the native
    template."""
    if chat_template is not None and chat_template != tokenizer.chat_template:
        prompt, prefix, generation_prompt = render(messages, context)
        # The prefix's trailing period can merge with a URL scheme during tokenization.
        if prompt.startswith(prefix):
            return prompt[len(prefix) :], "", generation_prompt
        return prompt, prefix, generation_prompt
    turns = [render_image_slots(message) for message in messages]
    if not context or not turns or turns[0]["role"] != "tool":
        return render(turns, context)
    if not previous_message or previous_message["role"] != "assistant" or not previous_message.get("tool_calls"):
        raise ValueError("MiniMax tool results must follow an assistant tool call.")
    prompt, prefix, generation_prompt = render(turns, context + [previous_message])
    if not prompt.startswith(prefix):
        raise ValueError("MiniMax tool results changed the rendered assistant prefix.")
    # A truncated call needs its missing EOS in the masked observation, never in the sampled tokens.
    if previous_token != tokenizer.eos_token_id:
        prefix = prefix.removesuffix(tokenizer.eos_token)
    return prompt[len(prefix) :], "", generation_prompt


def response_token_ids(tokenizer: Any, token_ids: list[int]) -> list[int]:
    """Hide a trailing message delimiter from the parser, preserving EOS-only
    replies."""
    return token_ids[:-1] if len(token_ids) > 1 and token_ids[-1] == tokenizer.eos_token_id else token_ids
