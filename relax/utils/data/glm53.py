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


def visible_content_token_spans(
    tokenizer: Any,
    token_ids: list[int],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    generation_prompt: str | None = None,
) -> list[tuple[int, int]] | None:
    """Return the visible half-open interval on one sampled GLM-5.3 turn."""
    del chat_template_kwargs, generation_prompt
    if not callable(getattr(tokenizer, "convert_tokens_to_ids", None)) or not callable(
        getattr(tokenizer, "convert_ids_to_tokens", None)
    ):
        return None
    close = _special_id(tokenizer, "</think>")
    if close not in token_ids:
        return []
    start = token_ids.index(close) + 1
    stop_ids = {_special_id(tokenizer, spelling) for spelling in (*ROLE_STOPS, "<tool_call>")}
    end = next((idx for idx in range(start, len(token_ids)) if token_ids[idx] in stop_ids), len(token_ids))
    return [(start, end)] if start < end else []
