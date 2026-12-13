# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Enable assistant-response masks for MiniMax-M3 chat templates."""

import re
from collections.abc import Mapping
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import HAS_GENERATION_MARKER, TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample
from relax.utils.data.minimax import is_minimax_chat_template


_ASSISTANT_LEARN = "_relax_minimax_assistant_learn"


def try_patch_minimax_chat_template(
    sample: CanonicalSample, template: str | None, kwargs: Mapping[str, Any]
) -> TemplatePatchResult | None:
    if not template or not is_minimax_chat_template(template) or HAS_GENERATION_MARKER(template):
        return None
    assistant = "{%- if message.role == 'assistant' -%}"
    tool = "{%- elif message.role == 'tool' -%}"
    eos = "{{- eos_token ~ '\\n' }}"
    before, start_marker, conversation = template.partition(assistant)
    block, end_marker, rest = conversation.partition(tool)
    # Bound the complete reply by what is emitted, not by the spelling of the
    # template's reasoning condition. Keep the original assistant header outside.
    header = "{{- bos_token ~ 'ai' ~ '\\n' }}"
    if not start_marker or not end_marker or block.count(header) != 1 or block.count(eos) != 1:
        raise ValueError("Cannot identify MiniMax assistant header and end-of-turn boundaries.")
    resolved = dict(kwargs)
    enabled = resolved.get("enable_thinking")
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise ValueError("MiniMax enable_thinking must be true or false")
        # The native M3.1 template hard-codes adaptive mode.
        mode = "enabled" if enabled else "disabled"
        before = re.sub(
            r"Current thinking mode: adaptive\.[^'\\]*", f"Current thinking mode: {mode}.", before, count=1
        )

    prefix = ""
    if enabled is False:
        resolved.pop("reasoning_effort", None)
        resolved.pop("effort", None)
        # Keep the native parsing of embedded reasoning and content. Replace
        # only the rendered reasoning block by the same prefill used at decode.
        prefix = "{{- think_end_token }}"
        thought = "{{- think_begin_token ~ reasoning_content ~ think_end_token }}"
        if block.count(prefix) != 1 or block.count(thought) != 1:
            raise ValueError("Cannot identify the MiniMax thinking prefix.")
        block = block.replace(thought, "").replace(prefix, "")
        rest = rest.replace(header, header + prefix)
    block = block.replace(header, header + prefix + "{%- set reply -%}")
    # The template may strip leading system messages or rebuild each message.
    # Assistant order stays unchanged, so select by turn rather than message fields.
    block = block.replace(
        eos,
        eos + "{%- endset -%}"
        "{%- if _relax_minimax_assistant_learn[turn.index] -%}"
        "{%- generation -%}{{ reply }}{%- endgeneration -%}"
        "{%- else -%}{{ reply }}{%- endif -%}"
        "{%- set turn.index = turn.index + 1 -%}",
    )
    learn = [message.learn for message in sample.messages if message.role in ("assistant", "function_call")]
    return TemplatePatchResult(
        "{% set turn = namespace(index=0) %}" + before + start_marker + block + end_marker + rest,
        {**resolved, _ASSISTANT_LEARN: learn},
        "minimax_m3_assistant",
    )
