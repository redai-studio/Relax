# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Hy4 base omits role delimiters, which lets BPE merges straddle the loss
boundary."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import HAS_GENERATION_MARKER, TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample


HY4_LEARN = "_relax_hy4_learn"


@dataclass(frozen=True)
class _AssistantBoundaries:
    removed_tokens: int

    def finalize(self, tokens, loss_mask, mm_inputs, tokenizer):
        marker = tokenizer.convert_tokens_to_ids("<｜hy_Assistant:opensource｜>")
        separators = tokens == marker
        expected = self.removed_tokens
        if int(separators.sum()) != expected or loss_mask[separators].any():
            raise ValueError("Ambiguous HY4 assistant boundaries in OpenSearch-VL")
        if mm_inputs is not None and "image_spans" in mm_inputs:
            # Bounds are relative to the expanded sequence before stripping the
            # temporary assistant markers. Do not mutate cached processor output.
            bounds = mm_inputs["image_spans"].clone()
            starts = bounds[:, 0]
            starts.sub_(separators.long().cumsum(0).index_select(0, starts))
            mm_inputs = {**mm_inputs, "image_spans": bounds}
        tokens = tokens[~separators]
        loss_mask = loss_mask[~separators]
        return tokens, loss_mask, mm_inputs


def try_patch_hy4_chat_template(
    sample: CanonicalSample, template: str | None, kwargs: Mapping[str, Any]
) -> TemplatePatchResult | None:
    roles = "set no_user_assistant_token = true"
    if (
        not template
        or (roles not in template and "set no_user_assistant_token = false" not in template)
        or "set no_think_token = true" not in template
        or "<｜hy_Assistant{}｜>" not in template
        or HAS_GENERATION_MARKER(template)
    ):
        return None
    header = "{{- assistant_token }}"
    end = "{%- set prev_ns.is_tool = false %}"
    if any(m.reasoning_content for m in sample.messages if m.role == "assistant"):
        raise ValueError("HY4 expects literal reasoning tags in content")
    if kwargs.get("hy4_opensearch_vl"):
        if any(m.tool_calls for m in sample.messages):
            raise ValueError("OpenSearch-VL expects raw tool call text")
        # The native template appends an EOS per reply. Respect a terminal
        # delimiter already supplied in raw data and reject embedded stops.
        terminal = "<｜hy_eos:opensource｜>"
        for message in sample.messages:
            if message.role != "assistant":
                continue
            content = message.content
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content)
            if terminal in content.removesuffix(terminal):
                raise ValueError("Unexpected HY4 EOS inside an OpenSearch-VL reply")
        # Retain the native base prompt. Insert an assistant boundary only
        # during loss-mask tokenization to prevent a BPE merge into the first target.
        template = template.replace("set no_user_assistant_token = false", roles)
        header_token = header if kwargs.get("add_generation_prompt") else "{{- '<｜hy_Assistant{}｜>'.format(HYTK) }}"
        start = "{{- 'For function call returns,"
        stop = "{%- set prev_ns = namespace("
        pre, mark, body = template.partition(start)
        _, finish, post = body.partition(stop)
        if not mark or not finish:
            raise ValueError("Unexpected HY4 tool instructions")
        # OpenSearch uses JSON in raw XML tags, not structured HF tool calls.
        template = (
            pre
            + '{{- \'Call a tool as <tool_call>{"name": "function_name", "arguments": {}}</tool_call>.\' }}'
            + "{%- endif %}"
            + stop
            + post
        )
        begin = "{%- if message['role'] == 'tool' %}"
        end_tool = "{%- if loop.last and message['role'] == 'assistant' %}"
        pre, mark, body = template.partition(begin)
        _, finish, post = body.partition(end_tool)
        if not mark or not finish:
            raise ValueError("Unexpected HY4 tool observation template")
        template = (
            pre
            + begin
            + "{{- '<tool_response>' + render_message(message) + '</tool_response>' }}"
            + "{%- endif %}"
            + end_tool
            + post
        )
    else:
        template = template.replace(roles, "set no_user_assistant_token = false")
        header_token = header
    before, marker, tail = template.partition(header)
    reply, close, rest = tail.partition(end)
    if not marker or not close or "{{- content + eos_token }}" not in reply:
        raise ValueError("Unrecognized Hy4 base response boundary")
    if any(m.role not in ("user", "system", "assistant", "tool") for m in sample.messages):
        raise ValueError("Unsupported HY4 conversation role")
    if kwargs.get("hy4_opensearch_vl"):
        reply = reply.replace(
            "{{- content + eos_token }}",
            "{{- content if content.endswith(eos_token) else content + eos_token }}",
        )
    patched = (
        "{%- set hy4_turn = namespace(i=0) -%}"
        + before
        + header_token
        + "{%- set hy4_reply -%}"
        + reply
        + "{%- endset -%}"
        "{%- if _relax_hy4_learn[hy4_turn.i] -%}{%- generation -%}{{ hy4_reply }}{%- endgeneration -%}"
        "{%- else -%}{{ hy4_reply }}{%- endif -%}{%- set hy4_turn.i = hy4_turn.i + 1 -%}" + close + rest
    )
    learn = [m.learn for m in sample.messages if m.role == "assistant"]
    insert_boundaries = bool(kwargs.get("hy4_opensearch_vl")) and not kwargs.get("add_generation_prompt")
    return TemplatePatchResult(
        patched,
        {**kwargs, "is_training": True, "raw_last_assistant": False, HY4_LEARN: learn},
        "hy4_base",
        postprocessor=_AssistantBoundaries(len(learn)) if insert_boundaries else None,
    )
