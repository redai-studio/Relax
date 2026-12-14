# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Render the first prompt or an observation appended to committed tokens."""

import json
from typing import Any

from relax.utils.data import minimax


# Compiler calibration messages used to measure the chat-template prefix. Their
# exact roles and text affect prefix subtraction, so changes require tokenizer
# and template coverage rather than cosmetic editing.
_DUMMY_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "I am a user."},
]


def _messages_for_chat_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode session-validated tool arguments in the rendering copy."""
    rendered = []
    for message in messages:
        calls = message.get("tool_calls")
        if not calls:
            rendered.append(message)
            continue
        rendered_calls = []
        for call in calls:
            function = call["function"]
            arguments = json.loads(function["arguments"])
            rendered_calls.append({**call, "function": {**function, "arguments": arguments}})
        rendered.append({**message, "tool_calls": rendered_calls})
    return rendered


def _tool_result_suffix(tokenizer: Any, prefix: str, prompt: str, previous_token: int | None) -> str:
    if not prompt.startswith(prefix):
        raise ValueError("MiniMax tool results changed the rendered assistant prefix.")
    # If generation hit its token limit, put the missing EOS in the masked
    # observation. The sampled tokens and their logprobs are already committed.
    eos = tokenizer.eos_token
    if eos and prefix.endswith(eos) and previous_token != tokenizer.eos_token_id:
        prefix = prefix.removesuffix(eos)
    return prompt[len(prefix) :]


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    template_kwargs: dict[str, Any],
    *,
    capture_generation_prompt: bool = False,
    observation: bool = False,
    previous_message: dict[str, Any] | None = None,
    previous_token: int | None = None,
) -> tuple[str, str, str | None]:
    """Return the text to encode, calibration prefix and assistant generation
    suffix."""
    default = getattr(tokenizer, "chat_template", None)
    template = template_kwargs.get("chat_template")
    if isinstance(default, dict):
        template = tokenizer.get_chat_template(template, tools)
    elif template is None:
        template = default

    rendered = _messages_for_chat_template(messages)
    is_minimax = minimax.is_minimax_chat_template(template)
    if is_minimax:
        rendered = [minimax.render_image_slots(message) for message in rendered]

    def render(turns: list[dict[str, Any]], generate: bool) -> str:
        return tokenizer.apply_chat_template(
            turns, tools=tools, tokenize=False, add_generation_prompt=generate, **template_kwargs
        )

    dummy = ""
    tool_result = observation and is_minimax and bool(messages) and messages[0]["role"] == "tool"
    if observation:
        prefix = _DUMMY_MESSAGES
        if tool_result:
            if (
                not previous_message
                or previous_message["role"] != "assistant"
                or not previous_message.get("tool_calls")
            ):
                raise ValueError("MiniMax tool results must follow an assistant tool call.")
            prefix = prefix + _messages_for_chat_template([minimax.render_image_slots(previous_message)])
        dummy = render(prefix, False).rstrip("\n")
        rendered = prefix + rendered

    prompt = render(rendered, True)
    generation_prompt = None
    if capture_generation_prompt:
        # Only the template-added suffix belongs to the assistant. User or tool text can end in thinking markers.
        try:
            base = render(rendered, False)
        except Exception:
            # Some templates only support rendering for generation.
            base = None
        if isinstance(base, str) and base and not base.isspace() and prompt.startswith(base):
            generation_prompt = prompt[len(base) :] or None
    if tool_result:
        return _tool_result_suffix(tokenizer, dummy, prompt, previous_token), "", generation_prompt
    return prompt, dummy, generation_prompt
