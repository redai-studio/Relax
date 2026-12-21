# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Render the first prompt or an observation appended to committed tokens."""

import json
from types import ModuleType
from typing import Any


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


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    template_kwargs: dict[str, Any],
    *,
    template_adapter: ModuleType | None = None,
    capture_generation_prompt: bool = False,
    observation: bool = False,
    previous_message: dict[str, Any] | None = None,
    previous_token: int | None = None,
) -> tuple[str, str, str | None]:
    """Return the text to encode, calibration prefix and assistant generation
    suffix."""

    def apply(messages: list[dict[str, Any]], generate: bool) -> str:
        return tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=generate, **template_kwargs
        )

    def render(turns: list[dict[str, Any]], context: list[dict[str, Any]]) -> tuple[str, str, str | None]:
        prefix = _messages_for_chat_template(context)
        dummy = apply(prefix, False).rstrip("\n") if prefix else ""
        rendered = prefix + _messages_for_chat_template(turns)
        prompt = apply(rendered, True)
        if capture_generation_prompt:
            # Only the template-added suffix belongs to the assistant.
            try:
                base = apply(rendered, False)
            except Exception:
                # Some templates only support rendering for generation.
                return prompt, dummy, None
            if isinstance(base, str) and base and not base.isspace() and prompt.startswith(base):
                return prompt, dummy, prompt[len(base) :] or None
        return prompt, dummy, None

    context = _DUMMY_MESSAGES if observation else []
    if hasattr(template_adapter, "render_agentic_prompt"):
        return template_adapter.render_agentic_prompt(
            render,
            tokenizer,
            messages,
            context,
            previous_message,
            previous_token,
            chat_template=template_kwargs.get("chat_template"),
        )
    return render(messages, context)
