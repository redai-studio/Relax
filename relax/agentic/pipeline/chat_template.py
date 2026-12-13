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


# OpenAI stores historical function.arguments as JSON text, while current
# Hugging Face tool-use templates such as Qwen3.5 expect a mapping. Match
# SGLang serving_chat by decoding arguments only in this rendering copy.
def _messages_for_chat_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rendered = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            rendered_calls = []
            for call in calls:
                function = call["function"]
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError as exc:
                        raise ValueError("Assistant tool call function.arguments must be valid JSON.") from exc
                    if not isinstance(arguments, dict):
                        raise ValueError("Assistant tool call function.arguments must be a JSON object.")
                    call = {**call, "function": {**function, "arguments": arguments}}
                rendered_calls.append(call)
            message = {**message, "tool_calls": rendered_calls}
        rendered.append(message)
    return rendered


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    template_kwargs: dict[str, Any],
    *,
    observation: bool = False,
    previous_message: dict[str, Any] | None = None,
    previous_token: int | None = None,
) -> tuple[str, str]:
    """Return the text to encode and any calibration prefix to trim in token
    space."""
    default = getattr(tokenizer, "chat_template", None)
    template = template_kwargs.get("chat_template")
    if isinstance(default, dict):
        template = tokenizer.get_chat_template(template, tools)
    elif template is None:
        template = default

    rendered = _messages_for_chat_template(messages)
    call = None
    if minimax.is_minimax_chat_template(template):
        rendered = [minimax.render_image_slots(message) for message in rendered]
        if observation:
            call = minimax.tool_call_for_observation(messages, previous_message)

    def render(turns: list[dict[str, Any]], generate: bool) -> str:
        return tokenizer.apply_chat_template(
            turns, tools=tools, tokenize=False, add_generation_prompt=generate, **template_kwargs
        )

    if not observation:
        return render(rendered, True), ""

    prefix = _DUMMY_MESSAGES
    if call is not None:
        prefix = prefix + _messages_for_chat_template([minimax.render_image_slots(call)])
    dummy = render(prefix, False).rstrip("\n")
    prompt = render(prefix + rendered, True)
    if call is not None:
        # The assistant tokens already exist. Only the observation may go through
        # the multimodal processor, including a missing end-of-turn token.
        return minimax.tool_result_suffix(tokenizer, dummy, prompt, previous_token), ""
    return prompt, dummy
