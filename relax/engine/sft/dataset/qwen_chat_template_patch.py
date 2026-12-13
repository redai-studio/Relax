# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen chat-template compatibility patches for SFT."""

import hashlib
import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import HAS_GENERATION_MARKER, TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample


_QWEN_HISTORY_GATE = "{%- if loop.index0 > ns.last_query_index %}"
_QWEN_PRESERVE_HISTORY_GATE = (
    "{%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}"
)
# Qwen3.8 (model_type qwen3_5) ships a third gate form that defaults to
# preserving historical thinking (undefined/true keeps it, explicit false drops
# it). This is already the behavior our auto-preserve resolution wants, so it
# needs no template rewrite — only recognition so the RuntimeError guard below
# does not trip on it.
_QWEN38_PRESERVE_HISTORY_GATE = (
    "{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}"
)
_QWEN_VISIBLE_THINKING_SET = (
    "{%- set relax_has_visible_thinking = (preserve_thinking is defined and preserve_thinking is true) "
    "or (loop.index0 > ns.last_query_index) %}"
)
_QWEN_ASSISTANT_RENDER_BLOCK = "\n".join(
    (
        f"        {_QWEN_PRESERVE_HISTORY_GATE}",
        "            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}",
        "        {%- else %}",
        "            {{- '<|im_start|>' + message.role + '\\n' + content }}",
        "        {%- endif %}",
    )
)
_QWEN_GENERATION_START = (
    "        {%- set relax_prefill = relax_has_visible_thinking and not reasoning_content %}"
    "{%- if relax_prefill %}{{- '\\n</think>\\n\\n' }}{%- endif %}"
    "{%- generation %}"
)
_QWEN_ASSISTANT_GENERATION_RENDER_BLOCK = "\n".join(
    (
        f"        {_QWEN_VISIBLE_THINKING_SET}",
        "        {%- if relax_has_visible_thinking %}",
        "            {{- '<|im_start|>' + message.role + '\\n<think>\\n' }}",
        "        {%- else %}",
        "            {{- '<|im_start|>' + message.role + '\\n' }}",
        "        {%- endif %}",
        _QWEN_GENERATION_START,
        "        {%- if relax_has_visible_thinking %}",
        "            {{- ('' if relax_prefill else reasoning_content + '\\n</think>\\n\\n') + content }}",
        "        {%- else %}",
        "            {{- content }}",
        "        {%- endif %}",
    )
)
_QWEN_ASSISTANT_END = "        {{- '<|im_end|>\\n' }}"
_QWEN_ASSISTANT_GENERATION_END = "\n".join((_QWEN_ASSISTANT_END, "        {%- endgeneration %}"))
_QWEN_COMPACT_VISIBLE_THINKING_SET = (
    "{%- set relax_has_visible_thinking = "
    "((preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index)) "
    "and (loop.last or (not loop.last and reasoning_content)) %}"
)
_QWEN_COMPACT_ASSISTANT_RENDER_BLOCK = "\n".join(
    (
        f"        {_QWEN_PRESERVE_HISTORY_GATE}",
        "            {%- if loop.last or (not loop.last and reasoning_content) %}",
        "                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}",
        "            {%- else %}",
        "                {{- '<|im_start|>' + message.role + '\\n' + content }}",
        "            {%- endif %}",
        "        {%- else %}",
        "            {{- '<|im_start|>' + message.role + '\\n' + content }}",
        "        {%- endif %}",
    )
)
_QWEN_COMPACT_ASSISTANT_GENERATION_RENDER_BLOCK = "\n".join(
    (
        f"        {_QWEN_COMPACT_VISIBLE_THINKING_SET}",
        "        {%- if relax_has_visible_thinking %}",
        "            {{- '<|im_start|>' + message.role + '\\n<think>\\n' }}",
        "        {%- else %}",
        "            {{- '<|im_start|>' + message.role + '\\n' }}",
        "        {%- endif %}",
        _QWEN_GENERATION_START,
        "        {%- if relax_has_visible_thinking %}",
        "            {{- ('' if relax_prefill else reasoning_content.strip('\\n') + '\\n</think>\\n\\n') + content.lstrip('\\n') }}",
        "        {%- else %}",
        "            {{- content }}",
        "        {%- endif %}",
    )
)
_QWEN_UNCONDITIONAL_REASONING_GATE = "{%- if reasoning_content %}"
_QWEN_PRESERVE_REASONING_GATE = (
    "{%- if reasoning_content and ((preserve_thinking is defined and preserve_thinking is true) "
    "or (loop.index0 > ns.last_query_index)) %}"
)
_QWEN_UNCONDITIONAL_REASONING_TEMPLATE_SHA256 = "0ce947a61b6e34c108269eeaa5c74c975cd65269aac6c67331d663d57faa0f93"
_QWEN_PRESERVE_REASONING_TEMPLATE_SHA256 = "277c7461016dfeb7d9b7df695db59f1eca2841f8fb9518be5a8627578dcd1941"
_PATCH_NAME = "qwen_history_thinking"
_QWEN_ASSISTANT_WITH_THINK = (
    "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}"
)
# Newer Qwen3.8 templates add native generation tags whose assistant mask differs
# from the Qwen per-message boundaries; SFT renders the earlier unmarked block.
_QWEN38_GENERATION_START = "\n".join(
    (
        "        {{- '<|im_start|>' + message.role + '\\n' }}",
        "        {%- generation %}",
        f"        {_QWEN38_PRESERVE_HISTORY_GATE}",
        "            {{- '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}",
        "        {%- else %}",
        "            {{- content }}",
    )
)
_QWEN36_GENERATION_START = _QWEN38_GENERATION_START.replace(_QWEN38_PRESERVE_HISTORY_GATE, _QWEN_PRESERVE_HISTORY_GATE)
_QWEN36_PREFILLED_START = _QWEN36_GENERATION_START.replace(
    "{%- generation %}",
    _QWEN_VISIBLE_THINKING_SET
    + "{%- if relax_has_visible_thinking and not reasoning_content %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}"
    + "{%- generation %}",
).replace(_QWEN_PRESERVE_HISTORY_GATE, "{%- if relax_has_visible_thinking and reasoning_content %}")
_QWEN38_UNMARKED_START = "\n".join(
    (
        f"        {_QWEN38_PRESERVE_HISTORY_GATE}",
        f"            {_QWEN_ASSISTANT_WITH_THINK}",
        "        {%- else %}",
        "            {{- '<|im_start|>' + message.role + '\\n' + content }}",
    )
)
_QWEN38_GENERATION_END = "\n".join(
    ("        {{- '<|im_end|>' }}", "        {%- endgeneration %}", "        {{- '\\n' }}")
)
_QWEN_ASSISTANT_TOOL_CALL = """{%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping and content|trim and not reasoning_content|trim %}
                {{- '<|im_start|>' + message.role + '\\n' + content }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
            {%- endif %}"""
_QWEN_TOOL_CALL_WITH_SEPARATOR = "{{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
_QWEN_TOOL_CALL_SEPARATOR_PATCH = """{%- if reasoning_content|trim %}
                            {{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                        {%- else %}
                            {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                        {%- endif %}"""

_QWEN38_LEADING_THINK_RE = re.compile(r"\A<think>\n(.*?)\n</think>\n\n(.*)\Z", re.DOTALL)


def is_qwen38_chat_template(template: str | None) -> bool:
    """Recognize the native Qwen3.8 history gate, not older Qwen templates."""
    return isinstance(template, str) and template.count(_QWEN38_PRESERVE_HISTORY_GATE) == 1


def split_qwen38_leading_thinking(content: str, *, reject_ambiguous: bool = False) -> tuple[str, str] | None:
    """Move an already rendered Qwen3.8 think block into message fields.

    The model template supplies this scaffold itself. Keep the answer bytes
    intact. Also accept complete compact blocks and think-only tool-call turns,
    whose source data may omit the template's boundary newlines. When masking
    reasoning, reject multiple closing tags before splitting because the
    inferred reasoning field would hide the ambiguity from the mask.
    """
    if not content.startswith("<think>"):
        if content.lstrip().startswith("<think>"):
            raise ValueError("Qwen3.8 assistant content has an unrecognized leading <think> block")
        return None
    if reject_ambiguous and content.count("</think>") > 1:
        raise ValueError("Ambiguous Qwen3.8 thinking block; provide separate reasoning_content and content fields")
    match = _QWEN38_LEADING_THINK_RE.fullmatch(content)
    if match is not None:
        reasoning, answer = match.groups()
    else:
        reasoning, separator, answer = content[len("<think>") :].partition("</think>")
        if not separator:
            raise ValueError("Qwen3.8 assistant content has an unrecognized leading <think> block")
        reasoning = reasoning.removeprefix("\n").removesuffix("\n")
        answer = answer.removeprefix("\n\n")
    if "<think>" in reasoning or answer.lstrip().startswith("<think>"):
        raise ValueError("Qwen3.8 assistant content has an unrecognized leading <think> block")
    return reasoning, answer


def _content_as_text(content: str | list[dict] | None) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        item.get("text", "") for item in content if isinstance(item, dict) and isinstance(item.get("text"), str)
    )


def _is_tool_response_user_message(content: str | list[dict] | None) -> bool:
    if not isinstance(content, str):
        return False
    text = content.strip()
    return text.startswith("<tool_response>") and text.endswith("</tool_response>")


def _has_learnable_historical_thinking(sample: CanonicalSample) -> bool:
    """Whether the last user turn makes supervised assistant thinking
    historical."""
    last_user_index = max(
        (
            index
            for index, message in enumerate(sample.messages)
            if message.role == "user" and not _is_tool_response_user_message(message.content)
        ),
        default=-1,
    )
    if last_user_index < 0:
        return False
    return any(
        index < last_user_index
        and message.role == "assistant"
        and message.learn
        and (
            "</think>" in _content_as_text(message.content)
            or bool(_content_as_text(message.reasoning_content).strip())
        )
        for index, message in enumerate(sample.messages)
    )


def _assistant_generation_mask_matches_sample(sample: CanonicalSample) -> bool:
    """Whether marking every rendered assistant block preserves learn flags."""
    for message in sample.messages:
        if message.role == "assistant":
            if not message.learn:
                return False
        elif message.learn:
            return False
    return True


def _restore_qwen38_unmarked_assistant(template: str) -> tuple[str, bool]:
    """Drop Qwen3.8 native generation tags; rendered text is unchanged."""
    if template.count(_QWEN38_GENERATION_START) != 1 or template.count(_QWEN38_GENERATION_END) != 1:
        return template, False
    template = template.replace(_QWEN38_GENERATION_START, _QWEN38_UNMARKED_START)
    return template.replace(_QWEN38_GENERATION_END, _QWEN_ASSISTANT_END), True


@lru_cache(maxsize=32)
def _patch_qwen_history_gate(template: str) -> tuple[str, bool] | None:
    """Backport Qwen3.6's preserve gate to the exact Qwen3.5 gate."""
    old_count = template.count(_QWEN_HISTORY_GATE)
    native_count = template.count(_QWEN_PRESERVE_HISTORY_GATE)
    qwen38_count = template.count(_QWEN38_PRESERVE_HISTORY_GATE)
    unconditional_count = template.count(_QWEN_UNCONDITIONAL_REASONING_GATE)
    preserve_reasoning_count = template.count(_QWEN_PRESERVE_REASONING_GATE)
    template_hash = hashlib.sha256(template.encode()).hexdigest()
    looks_like_qwen_history = "ns.last_query_index" in template and "reasoning_content" in template
    counts = (old_count, native_count, qwen38_count, unconditional_count, preserve_reasoning_count)
    if not any(counts) and not looks_like_qwen_history:
        return None
    if counts == (1, 0, 0, 0, 0):
        return template.replace(_QWEN_HISTORY_GATE, _QWEN_PRESERVE_HISTORY_GATE, 1), True
    if counts == (0, 1, 0, 0, 0):
        return template, False
    if counts == (0, 0, 1, 0, 0):
        # Qwen3.8 gate already preserves by default; keep it.
        return _restore_qwen38_unmarked_assistant(template)
    if (
        old_count == 0
        and native_count == 0
        and qwen38_count == 0
        and unconditional_count == 1
        and preserve_reasoning_count == 0
        and template_hash == _QWEN_UNCONDITIONAL_REASONING_TEMPLATE_SHA256
    ):
        return template.replace(_QWEN_UNCONDITIONAL_REASONING_GATE, _QWEN_PRESERVE_REASONING_GATE, 1), True
    if (
        old_count == 0
        and native_count == 0
        and qwen38_count == 0
        and unconditional_count == 0
        and preserve_reasoning_count == 1
        and template_hash == _QWEN_PRESERVE_REASONING_TEMPLATE_SHA256
    ):
        return template, False

    raise RuntimeError(
        "Cannot safely patch the Qwen history-thinking gate: "
        "expected one legacy/native history gate or one unconditional/native reasoning gate, "
        f"found old={old_count}, native={native_count}, qwen38={qwen38_count}, unconditional={unconditional_count}, "
        f"preserve_reasoning={preserve_reasoning_count} "
        f"(template sha256={template_hash[:16]})."
    )


def _patch_legacy_qwen_tool_call_content(template: str) -> tuple[str, bool]:
    """Preserve archived SFT assistant/tool-call token and supervision
    boundaries."""
    patched_count = template.count(_QWEN_ASSISTANT_TOOL_CALL)
    separator_count = template.count(_QWEN_TOOL_CALL_SEPARATOR_PATCH)
    if patched_count == 1 and separator_count == 1:
        return template, False
    if patched_count == 0 and separator_count == 0:
        prefix_count = template.count(_QWEN_ASSISTANT_WITH_THINK)
        native_separator_count = template.count(_QWEN_TOOL_CALL_WITH_SEPARATOR)
        if prefix_count == 1 and native_separator_count == 1:
            template = template.replace(_QWEN_ASSISTANT_WITH_THINK, _QWEN_ASSISTANT_TOOL_CALL, 1)
            return template.replace(_QWEN_TOOL_CALL_WITH_SEPARATOR, _QWEN_TOOL_CALL_SEPARATOR_PATCH, 1), True
        if native_separator_count == 0:
            return template, False
    template_hash = hashlib.sha256(template.encode()).hexdigest()[:16]
    raise RuntimeError(
        f"Cannot safely patch legacy Qwen assistant tool-call rendering (template sha256={template_hash})."
    )


def _patch_qwen_tool_call_content(template: str) -> tuple[str, bool]:
    """Keep native thinking boundaries and tool separators, repairing legacy
    patches."""
    patched_count = template.count(_QWEN_ASSISTANT_TOOL_CALL)
    separator_count = template.count(_QWEN_TOOL_CALL_SEPARATOR_PATCH)
    if patched_count == 0 and separator_count == 0:
        return template, False
    if patched_count == 1 and separator_count == 1:
        template = template.replace(_QWEN_ASSISTANT_TOOL_CALL, _QWEN_ASSISTANT_WITH_THINK, 1)
        template = template.replace(_QWEN_TOOL_CALL_SEPARATOR_PATCH, _QWEN_TOOL_CALL_WITH_SEPARATOR, 1)
        return template, True
    template_hash = hashlib.sha256(template.encode()).hexdigest()[:16]
    raise RuntimeError(
        "Cannot safely restore Qwen assistant tool-call rendering: "
        f"expected one legacy prefix and separator, found prefix={patched_count}, separator={separator_count} "
        f"(template sha256={template_hash})."
    )


@lru_cache(maxsize=32)
def prefills_empty_think(template: str | None) -> bool:
    """Check Qwen's actual prompt once, keeping the existing policy for other
    ChatML templates."""
    if not template or "ns.last_query_index" not in template:
        return True
    if "add_generation_prompt" not in template or "enable_thinking" not in template:
        return False
    from transformers.utils.chat_template_utils import render_jinja_template

    prompts, _ = render_jinja_template(
        [[{"role": "user", "content": "Q"}]],
        chat_template=template,
        enable_thinking=False,
        add_generation_prompt=True,
    )
    return prompts[0].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@lru_cache(maxsize=32)
def _patch_qwen_generation_markers(template: str, prefill: bool) -> tuple[str, bool]:
    """Add HF generation markers around Qwen assistant output when safe."""
    if HAS_GENERATION_MARKER(template):
        # Qwen3.6 marks the entire empty block. Keep its native end marker and trailing newline.
        if prefill and _QWEN36_GENERATION_START in template:
            return template.replace(_QWEN36_GENERATION_START, _QWEN36_PREFILLED_START, 1), True
        return template, False

    render_blocks = (
        (_QWEN_ASSISTANT_RENDER_BLOCK, _QWEN_ASSISTANT_GENERATION_RENDER_BLOCK),
        (_QWEN_COMPACT_ASSISTANT_RENDER_BLOCK, _QWEN_COMPACT_ASSISTANT_GENERATION_RENDER_BLOCK),
    )
    for render_block, generation_render_block in render_blocks:
        render_count = template.count(render_block)
        if render_count != 1:
            continue

        if not prefill:
            generation_render_block = generation_render_block.replace(
                _QWEN_GENERATION_START, "        {%- set relax_prefill = false %}{%- generation %}"
            )
        render_pos = template.find(render_block)
        patched = template[:render_pos] + generation_render_block + template[render_pos + len(render_block) :]
        end_pos = patched.find(_QWEN_ASSISTANT_END, render_pos + len(generation_render_block))
        if end_pos < 0:
            return template, False
        patched = patched[:end_pos] + _QWEN_ASSISTANT_GENERATION_END + patched[end_pos + len(_QWEN_ASSISTANT_END) :]
        return patched, patched != template

    return template, False


def supports_batched_qwen_chat_template(template: str | None) -> bool:
    """Recognize Qwen text templates with the standard SFT mask path."""
    if not isinstance(template, str) or is_qwen38_chat_template(template):
        return False
    try:
        return _patch_qwen_history_gate(template) is not None
    except RuntimeError:
        # Only the actual effective template for a row should be validated.
        return False


def try_patch_qwen_chat_template(
    sample: CanonicalSample,
    template: str | None,
    kwargs: Mapping[str, Any],
) -> TemplatePatchResult | None:
    """Patch recognized Qwen history templates and resolve preserve policy."""
    if not isinstance(template, str):
        return None
    patched = _patch_qwen_history_gate(template)
    if patched is None:
        return None

    patched_template, history_changed = patched
    legacy_tool_calls = kwargs.get("legacy_tool_call_content", False)
    if not isinstance(legacy_tool_calls, bool):
        raise ValueError("apply_chat_template_kwargs.legacy_tool_call_content must be true or false")
    if is_qwen38_chat_template(template) or legacy_tool_calls:
        patched_template, tool_call_changed = _patch_legacy_qwen_tool_call_content(patched_template)
    else:
        patched_template, tool_call_changed = _patch_qwen_tool_call_content(patched_template)
    changed = history_changed or tool_call_changed
    resolved_kwargs = dict(kwargs)
    preserve_thinking = resolved_kwargs.get("preserve_thinking")
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise ValueError("apply_chat_template_kwargs.preserve_thinking must be true, false, or null")

    # Explicit booleans are hard overrides; missing/null enables sample-aware auto-preserve.
    if preserve_thinking is None and _has_learnable_historical_thinking(sample):
        resolved_kwargs["preserve_thinking"] = True

    if _assistant_generation_mask_matches_sample(sample) or HAS_GENERATION_MARKER(patched_template):
        prefill = resolved_kwargs.get("enable_thinking") is False and prefills_empty_think(patched_template)
        patched_template, generation_changed = _patch_qwen_generation_markers(patched_template, prefill)
        changed = changed or generation_changed

    return TemplatePatchResult(
        template=patched_template,
        kwargs=resolved_kwargs,
        patch_name=_PATCH_NAME,
        changed=changed,
    )
