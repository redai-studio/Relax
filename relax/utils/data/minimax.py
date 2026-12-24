# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiniMax chat template and image inputs."""

from collections.abc import Callable
from typing import Any

from relax.utils.data.assistant_eos import response_token_ids as response_token_ids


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


_RESPONSE_MARKERS = ("<mm:think>", "</mm:think>", "]<]minimax[>[", "<tool_call>", "</tool_call>", "[e~[")


def visible_content_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    generation_prompt: str | None = None,
) -> list[tuple[int, int]] | None:
    """Return half-open visible prose intervals on sampled MiniMax IDs."""
    if not token_ids:
        return []
    get_vocab = getattr(tokenizer, "get_added_vocab", None)
    if not callable(get_vocab):
        return None
    vocab = get_vocab()
    markers = [vocab.get(text) for text in _RESPONSE_MARKERS]
    if None in markers or len(set(markers)) != len(markers):
        raise ValueError("The MiniMax tokenizer is missing a reasoning, tool-call, or end-of-turn boundary.")
    think_open, think_close, namespace, tool_open, tool_close, eos = markers
    end = token_ids.index(eos) if eos in token_ids else len(token_ids)
    start = 0

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    if generation_prompt is not None:
        last_open = generation_prompt.rfind("<mm:think>")
        last_close = generation_prompt.rfind("</mm:think>")
        prefilled_think_open = last_open > last_close
    else:
        prefilled_think_open = (chat_template_kwargs or {}).get("thinking_mode") == "enabled"

    if prefilled_think_open:
        if think_close not in token_ids[:end]:
            return []
        start = token_ids.index(think_close, 0, end) + 1
    else:
        if think_close in token_ids[:end]:
            close = token_ids.index(think_close, 0, end)
            if think_open not in token_ids[:close] and not decode(token_ids[:close]).strip():
                start = close + 1
        if think_open in token_ids[start:end]:
            if think_close not in token_ids[start:end]:
                return []
            start = token_ids.index(think_close, start, end) + 1

    spans: list[tuple[int, int]] = []
    in_tool = False
    pos = start
    while pos < end:
        if token_ids[pos] != namespace:
            pos += 1
            continue
        tag = pos + 1
        while tag < end and token_ids[tag] not in (tool_open, tool_close):
            text = decode([token_ids[tag]])
            if not text or text.strip(" \t\r\n"):
                break
            tag += 1
        if not in_tool and (tag == end or token_ids[tag] == tool_open):
            if start < pos:
                spans.append((start, pos))
            in_tool = True
        elif in_tool and tag < end and token_ids[tag] == tool_close:
            start = tag + 1
            in_tool = False
        pos = tag + 1 if tag < end and token_ids[tag] in (tool_open, tool_close) else pos + 1

    if not in_tool and start < end:
        spans.append((start, end))
    return spans
