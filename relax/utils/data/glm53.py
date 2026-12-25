# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GLM-5.3-Flash Agentic chat template helpers."""

from typing import Any


ROLE_STOPS = ("<|endoftext|>", "<|user|>", "<|observation|>")
FORCE_REASONING = True


def _special_id(tokenizer: Any, spelling: str) -> int:
    value = tokenizer.convert_tokens_to_ids(spelling)
    if type(value) is not int or tokenizer.convert_ids_to_tokens(value) != spelling:
        raise ValueError(f"Checkpoint lacks GLM control token {spelling}.")
    return value


def response_token_ids(tokenizer: Any, token_ids: list[int]) -> list[int]:
    """Hide trailing role stop tokens from parsers while keeping stop-only
    replies."""
    stops = {_special_id(tokenizer, spelling) for spelling in ROLE_STOPS}
    end = len(token_ids)
    while end > 0 and token_ids[end - 1] in stops:
        end -= 1
    return token_ids[:end] if end > 0 else token_ids


def order_messages(
    messages: list[dict[str, Any]],
    previous_message: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Match GLM's tool-result reordering before extracting media."""
    from relax.utils.data.processing_utils import order_tool_result_messages

    return order_tool_result_messages(messages, previous_message)


def trim_observation_boundary(
    tokenizer: Any,
    previous_token: int,
    train_prompt_ids: list[int],
    backend_prompt_ids: list[int],
) -> tuple[list[int], list[int]]:
    """Drop a leading role delimiter already emitted by the prior response."""
    boundary_ids = {_special_id(tokenizer, "<|user|>"), _special_id(tokenizer, "<|observation|>")}
    if previous_token in boundary_ids and train_prompt_ids[:1] == backend_prompt_ids[:1] == [previous_token]:
        return train_prompt_ids[1:], backend_prompt_ids[1:]
    return train_prompt_ids, backend_prompt_ids


def should_force_reasoning(
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    generation_prompt: str | None = None,
) -> bool:
    """Return whether GLM-5.3's generation prompt enters an unclosed think
    block."""
    if generation_prompt is not None:
        last_open = generation_prompt.rfind("<think>")
        last_close = generation_prompt.rfind("</think>")
        if last_close != -1 and last_close > last_open:
            return False
        if last_open > last_close:
            return True
    if (chat_template_kwargs or {}).get("enable_thinking") is False:
        return False
    return FORCE_REASONING


def _optional_special_id(tokenizer: Any, spelling: str) -> int | None:
    value = tokenizer.convert_tokens_to_ids(spelling)
    if type(value) is int and tokenizer.convert_ids_to_tokens(value) == spelling:
        return value
    return None


def visible_content_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    generation_prompt: str | None = None,
) -> list[tuple[int, int]] | None:
    """Return the visible half-open interval on one sampled GLM-5.3 turn."""
    if not token_ids:
        return []
    if not callable(getattr(tokenizer, "convert_tokens_to_ids", None)) or not callable(
        getattr(tokenizer, "convert_ids_to_tokens", None)
    ):
        return None
    close = _special_id(tokenizer, "</think>")
    stop_ids = {_special_id(tokenizer, spelling) for spelling in (*ROLE_STOPS, "<tool_call>")}
    if should_force_reasoning(chat_template_kwargs=chat_template_kwargs, generation_prompt=generation_prompt):
        if close not in token_ids:
            return []
        start = token_ids.index(close) + 1
    else:
        first_stop = next((idx for idx, token_id in enumerate(token_ids) if token_id in stop_ids), len(token_ids))
        open_id = _optional_special_id(tokenizer, "<think>")
        if open_id is not None and open_id in token_ids[:first_stop]:
            open_idx = token_ids.index(open_id, 0, first_stop)
            if close not in token_ids[open_idx + 1 : first_stop]:
                return []
            start = token_ids.index(close, open_idx + 1, first_stop) + 1
        else:
            start = 0
    end = next((idx for idx in range(start, len(token_ids)) if token_ids[idx] in stop_ids), len(token_ids))
    return [(start, end)] if start < end else []
