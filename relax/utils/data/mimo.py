# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""MiMo Agentic chat template helpers."""

from typing import Any

from relax.utils.data.assistant_eos import response_token_ids as response_token_ids


def visible_content_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> list[tuple[int, int]] | None:
    """Return the visible half-open interval on one sampled MiMo turn.

    The opening ``<think>`` may belong to the generation prompt. Without a
    closing ``</think>`` tag the sampled tokens are unfinished reasoning.
    """
    del chat_template_kwargs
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
    try:
        start = token_ids.index(close) + 1
    except ValueError:
        return []
    end = len(token_ids) - int(token_ids[-1] == tokenizer.eos_token_id)
    try:
        end = token_ids.index(tool, start, end)
    except ValueError:
        pass
    return [(start, end)] if start < end else []
