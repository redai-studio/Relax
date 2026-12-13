# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiniMax image placeholders and tool-turn rendering."""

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


def tool_call_for_observation(
    messages: list[dict[str, Any]], previous: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Resolve tool results against the committed assistant call."""
    if not messages or messages[0]["role"] != "tool":
        return None
    if previous is None or previous["role"] != "assistant" or not previous.get("tool_calls"):
        raise ValueError("MiniMax tool results must follow an assistant tool call.")
    return previous


def tool_result_suffix(tokenizer: Any, prefix: str, prompt: str, previous_token: int | None) -> str:
    if not prompt.startswith(prefix):
        raise ValueError("MiniMax tool results changed the rendered assistant prefix.")
    # If generation hit its token limit, put the missing EOS in the masked
    # observation. The sampled tokens and their logprobs are already committed.
    eos = tokenizer.eos_token
    if eos and prefix.endswith(eos) and previous_token != tokenizer.eos_token_id:
        prefix = prefix.removesuffix(eos)
    return prompt[len(prefix) :]
