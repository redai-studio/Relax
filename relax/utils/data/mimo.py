# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiMo Agentic chat template helpers."""

from typing import Any

from relax.utils.data.assistant_eos import response_token_ids as response_token_ids


def visible_content_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    generation_prompt: str | None = None,
) -> list[tuple[int, int]] | None:
    """Return the visible half-open interval on one sampled MiMo turn.

    In thinking mode the opening ``<think>`` may belong to the generation
    prompt, and an unclosed reasoning block has no visible reply. In chat mode
    (``enable_thinking=False`` or when the generation prompt already closes
    ``<think></think>``), the visible reply starts at index zero.
    """
    if not token_ids:
        return []
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    convert_back = getattr(tokenizer, "convert_ids_to_tokens", None)
    if not callable(convert) or not callable(convert_back):
        return None
    markers = ["</think>", "<tool_call>"]
    ids = convert(markers)
    if None in ids or convert_back(ids) != markers:
        raise ValueError("The MiMo tokenizer is missing a reasoning or tool-call boundary.")
    close, tool = ids
    open_candidate = convert(["<think>"])[0]
    open_id = open_candidate if open_candidate is not None and convert_back([open_candidate]) == ["<think>"] else None
    end = len(token_ids) - int(token_ids[-1] == tokenizer.eos_token_id)

    if generation_prompt is not None:
        last_open = generation_prompt.rfind("<think>")
        last_close = generation_prompt.rfind("</think>")
        prefilled_open = last_open > last_close
        prefilled_closed = last_close != -1 and last_close > last_open
    else:
        prefilled_open = False
        prefilled_closed = False
    if (chat_template_kwargs or {}).get("enable_thinking") is False and not prefilled_open:
        prefilled_closed = True

    first_tool = token_ids.index(tool, 0, end) if tool in token_ids[:end] else end
    if prefilled_closed:
        if open_id is not None and open_id in token_ids[:first_tool]:
            open_idx = token_ids.index(open_id, 0, first_tool)
            if close not in token_ids[open_idx + 1 : first_tool]:
                return []
            start = token_ids.index(close, open_idx + 1, first_tool) + 1
        else:
            start = 0
    elif close in token_ids[:end]:
        start = token_ids.index(close, 0, end) + 1
    elif generation_prompt is not None and not prefilled_open and (open_id is None or open_id not in token_ids[:end]):
        start = 0
    else:
        return []
    try:
        end = token_ids.index(tool, start, end)
    except ValueError:
        pass
    return [(start, end)] if start < end else []
