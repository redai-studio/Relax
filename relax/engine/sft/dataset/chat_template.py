# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Render CanonicalSample → (input_ids, loss_mask) tensors via tokenizer chat
template.

Two paths (spec §7.5):
1. Preferred: `apply_chat_template(..., return_assistant_tokens_mask=True)` — relies
   on the model's official jinja template containing `{% generation %}` tags.
2. Fallback: per-message tokenize and concatenate, using `CanonicalMessage.learn`
   to build the mask. Used when the template lacks `{% generation %}`.
"""

import hashlib
import json
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Protocol

import torch

from relax.engine.sft.dataset.chat_template_patch import (
    HAS_GENERATION_MARKER,
    TemplatePatchResult,
    apply_chat_template_patchers,
)
from relax.engine.sft.dataset.deepseek_chat_template_patch import (
    _EMBEDDED_THINK_INDICES_KEY,
    split_embedded_thinking,
    try_patch_deepseek_chat_template,
)
from relax.engine.sft.dataset.gemma4_chat_template_patch import (
    GEMMA4_MS_SWIFT_COMPAT_KWARG,
    GEMMA4_SFT_TOOL_TURN_BOUNDARY_SENTINEL,
    try_patch_gemma4_thinking,
)
from relax.engine.sft.dataset.glm_chat_template_patch import (
    align_glm_tool_media,
    has_reorderable_tool_media,
    is_glm_chat_template,
    try_patch_glm53_chat_template,
)
from relax.engine.sft.dataset.minimax_chat_template_patch import _ASSISTANT_LEARN, try_patch_minimax_chat_template
from relax.engine.sft.dataset.qwen_chat_template_patch import (
    is_qwen38_chat_template,
    split_qwen38_leading_thinking,
    supports_batched_qwen_chat_template,
    try_patch_qwen_chat_template,
)
from relax.engine.sft.dataset.raw_text import _render_raw_text_concat, raw_text_concat_enabled
from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample
from relax.utils.chat_template import THINKING_KEYS, merge_chat_template_kwargs
from relax.utils.data.kimi_k3 import encode_kimi_k3_sft, is_kimi_k3_tokenizer, make_kimi_k3_sft_request
from relax.utils.data.qwen4 import encode_qwen4_sft, qwen4_chat_encoder
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_CHAT_TEMPLATE_PATCHERS = (
    try_patch_qwen_chat_template,
    try_patch_deepseek_chat_template,
    try_patch_gemma4_thinking,
    try_patch_glm53_chat_template,
    try_patch_minimax_chat_template,
)
_FALLBACK_WARNED: set[int] = set()  # tokenizer id → warned once
_EMPTY_THINK_UNSUPPORTED_WARNED: set[int] = set()  # tokenizer id → warned once
_TEMPLATE_LOGGED: set[tuple[int, int, str]] = set()  # tokenizer id + template hash + preserve mode


def _is_muse_glimmer_chat_template(template: str | None) -> bool:
    if not isinstance(template, str):
        return False
    return "<|start|>assistant to=" in template or "<atem:function_calls>" in template


def _parse_embedded_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    if "<tool_call>" not in text:
        return text, calls

    def _collect(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        raw = re.sub(r"^(?:\\n|\\r|\\t)+|(?:\\n|\\r|\\t)+$", "", raw)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return match.group(0)
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            return match.group(0)
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return match.group(0)
        if not isinstance(args, dict):
            return match.group(0)
        calls.append({"type": "function", "function": {"name": obj["name"], "arguments": args}})
        return ""

    remaining = re.sub(r"<tool_call>\s*(.*?)\s*</tool_call>", _collect, text, flags=re.DOTALL)
    return remaining.strip(), calls


def _normalize_muse_glimmer_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize chat messages for Muse Glimmer's ATEM chat template.

    - Splits embedded ``<think>...</think>`` into ``reasoning_content``.
    - Converts embedded ``<tool_call>{...}</tool_call>`` into structured ``tool_calls``
      with dict ``arguments`` (and parses JSON-string ``arguments`` to dicts).
    - Populates missing ``tool`` message ``name`` from the preceding assistant tool calls.
    """
    normalized: list[dict[str, Any]] = []
    pending_tool_names: list[str] = []
    last_tool_name: str | None = None

    for raw in messages:
        msg = dict(raw)
        role = msg.get("role")
        if role == "assistant":
            pending_tool_names = []
            content = msg.get("content")
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(content, str):
                if reasoning is None and content.lstrip().startswith(_THINK_OPEN_TAG):
                    extracted_reasoning, rest = split_embedded_thinking(content.lstrip())
                    if extracted_reasoning is not None:
                        reasoning = extracted_reasoning
                        content = rest
                if not msg.get("tool_calls") and "<tool_call>" in content:
                    content, parsed_calls = _parse_embedded_tool_calls(content)
                    if parsed_calls:
                        msg["tool_calls"] = parsed_calls
                msg["content"] = content
            elif isinstance(content, list):
                new_parts: list[Any] = []
                extracted_calls: list[dict[str, Any]] = []
                seen_first_text = False
                for part in content:
                    if (
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                    ):
                        new_parts.append(part)
                        continue
                    text = part["text"]
                    if not seen_first_text:
                        seen_first_text = True
                        if reasoning is None and text.lstrip().startswith(_THINK_OPEN_TAG):
                            extracted_reasoning, rest = split_embedded_thinking(text.lstrip())
                            if extracted_reasoning is not None:
                                reasoning = extracted_reasoning
                                text = rest
                    if not msg.get("tool_calls") and "<tool_call>" in text:
                        text, parsed_calls = _parse_embedded_tool_calls(text)
                        if parsed_calls:
                            extracted_calls.extend(parsed_calls)
                    if text or len(content) == 1:
                        new_parts.append({**part, "text": text})
                if extracted_calls and not msg.get("tool_calls"):
                    msg["tool_calls"] = extracted_calls
                msg["content"] = new_parts
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
            if msg.get("tool_calls"):
                fixed_calls = []
                for tc in msg["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = dict(tc_copy.get("function") or {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    if not isinstance(args, dict):
                        args = {"value": args}
                    fn["arguments"] = args
                    tc_copy["function"] = fn
                    fixed_calls.append(tc_copy)
                    if isinstance(fn.get("name"), str) and fn["name"]:
                        pending_tool_names.append(fn["name"])
                        last_tool_name = fn["name"]
                msg["tool_calls"] = fixed_calls
        elif role == "tool":
            if not msg.get("name") and not msg.get("tool_call_id"):
                if pending_tool_names:
                    msg["name"] = pending_tool_names.pop(0)
                else:
                    msg["name"] = last_tool_name or "tool"
        normalized.append(msg)
    return normalized


def _is_mimo_chat_template(template: str | None) -> bool:
    # MiMo renders its own think block, even when reasoning_content is absent.
    return (
        isinstance(template, str)
        and "'<|im_start|>assistant\\n<think>' ~ reasoning ~ '</think>' ~ content" in template
    )


def _split_mimo_assistant_thinking(
    content: str | list[dict], reasoning_content: str | None
) -> tuple[str | list[dict], str | None]:
    """Move a leading rendered block to MiMo's reasoning field, preserving
    subsequent media."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        # MiMo renders adjacent text parts without separators, even inside a tag.
        leading = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                break
            leading.append(part["text"])
        text = "".join(leading)
    else:
        return content, reasoning_content
    reasoning, answer = split_embedded_thinking(text.lstrip())
    if reasoning is None:
        return content, reasoning_content
    if reasoning_content is not None:
        raise ValueError("MiMo assistant has both reasoning_content and a leading <think> block")
    if isinstance(content, list):
        # Trim only the consumed prefix. Keep the answer's part metadata and all later media.
        remaining = len(text) - len(answer)
        for i, segment in enumerate(leading):
            if remaining <= len(segment):
                return [{**content[i], "text": segment[remaining:]}, *content[i + 1 :]], reasoning
            remaining -= len(segment)
    return answer, reasoning


def _to_chat_messages(
    sample: CanonicalSample,
    *,
    normalize_deepseek_reasoning: bool = False,
    normalize_qwen38_reasoning: bool = False,
    normalize_mimo_reasoning: bool = False,
    include_tool_correlation: bool = True,
    mask_reasoning: bool = False,
) -> list[dict[str, Any]]:
    """Convert CanonicalMessage list to dict format expected by
    apply_chat_template."""
    out = []
    for m in sample.messages:
        content = m.content
        reasoning_content = m.reasoning_content
        if normalize_deepseek_reasoning and m.role == "assistant" and reasoning_content is None:
            reasoning_content, content = split_embedded_thinking(content)
        if normalize_mimo_reasoning and m.role == "assistant":
            content, reasoning_content = _split_mimo_assistant_thinking(content, reasoning_content)
        if normalize_qwen38_reasoning and m.role == "assistant":
            # Qwen renders consecutive text blocks together, so the opener can span blocks.
            if (
                mask_reasoning
                and isinstance(content, list)
                and len(content) > 1
                and all(
                    isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
                    for part in content
                )
                and "".join(part["text"] for part in content).lstrip().startswith(_THINK_OPEN_TAG)
            ):
                raise ValueError(
                    "Qwen3.8 cannot mask a leading <think> block in multi-part text; "
                    "provide separate reasoning_content and content fields"
                )
            text_item = (
                content[0]
                if isinstance(content, list)
                and len(content) == 1
                and isinstance(content[0], dict)
                and content[0].get("type") == "text"
                and isinstance(content[0].get("text"), str)
                else None
            )
            split = split_qwen38_leading_thinking(
                content if isinstance(content, str) else text_item["text"] if text_item is not None else "",
                reject_ambiguous=mask_reasoning and reasoning_content is None,
            )
            if split is not None:
                if reasoning_content is not None:
                    raise ValueError("Qwen3.8 assistant has both reasoning_content and a leading <think> block")
                reasoning_content, answer = split
                content = answer if text_item is None else [{**text_item, "text": answer}]
        d: dict[str, Any] = {"role": m.role, "content": content}
        if reasoning_content is not None:
            d["reasoning_content"] = reasoning_content
        if m.tool_calls is not None:
            d["tool_calls"] = m.tool_calls
        if include_tool_correlation and m.tool_call_id is not None:
            d["tool_call_id"] = m.tool_call_id
        if include_tool_correlation and m.name is not None:
            d["name"] = m.name
        out.append(d)
    return out


def qwen4_chat_messages(sample: CanonicalSample, *, mask_reasoning: bool = False) -> list[dict]:
    """Adapt canonical response roles and legacy leading thinking blocks."""
    messages = _to_chat_messages(sample)
    for message in messages:
        if message["role"] == "function_call":
            message["role"] = "assistant"
        if message["role"] != "assistant" or message.get("reasoning_content"):
            continue
        content = message["content"]
        if isinstance(content, str):
            prefix = content
        elif isinstance(content, list):
            # The leading block may span adjacent text parts before the first image.
            leading = []
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text":
                    break
                leading.append(part.get("text", ""))
            prefix = "".join(leading)
        else:
            continue
        reasoning, answer = split_embedded_thinking(prefix.lstrip())
        if reasoning is None:
            continue
        if mask_reasoning and _THINK_CLOSE_TAG in answer:
            raise ValueError("Ambiguous Qwen4 thinking block; provide separate reasoning_content and content fields")
        if isinstance(content, str):
            message.update(reasoning_content=reasoning, content=answer)
            continue
        remaining = len(prefix) - len(answer)
        for i, text in enumerate(leading):
            if remaining <= len(text):
                tail = [{**content[i], "text": text[remaining:]}, *content[i + 1 :]]
                message.update(reasoning_content=reasoning, content=tail)
                break
            remaining -= len(text)
    return messages


def _last_round_learn_indices(sample: CanonicalSample) -> set[int]:
    """Learnable messages belonging to the final user round.

    "Last round" is every learnable response after the final user query, not
    just the last assistant message: an assistant tool-call, its tool response,
    and the final answer are all one round.
    """
    last_user_index = max((i for i, m in enumerate(sample.messages) if m.role == "user"), default=-1)
    return {i for i, m in enumerate(sample.messages) if i > last_user_index and m.learn}


def _render_with_assistant_mask(
    sample: CanonicalSample,
    *,
    tokenizer,
    apply_chat_template_kwargs: dict | None = None,
    normalize_deepseek_reasoning: bool = False,
    normalize_qwen38_reasoning: bool = False,
    last_turn_only: bool = False,
    mask_reasoning: bool = False,
    ignore_empty_think: bool = False,
    effective_template: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Path 1: ask tokenizer for the assistant-only mask directly."""
    apply_chat_template_kwargs = _thread_local_chat_template_kwargs(
        tokenizer,
        apply_chat_template_kwargs,
    )
    messages, template_kwargs = _prepare_chat_messages(
        sample,
        apply_chat_template_kwargs,
        last_turn_only=last_turn_only,
        normalize_deepseek_reasoning=normalize_deepseek_reasoning,
        normalize_qwen38_reasoning=normalize_qwen38_reasoning,
        normalize_mimo_reasoning=_is_mimo_chat_template(effective_template),
        normalize_muse_glimmer=_is_muse_glimmer_chat_template(effective_template),
        mask_reasoning=mask_reasoning,
    )
    result = tokenizer.apply_chat_template(
        messages,
        tools=sample.tools,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
        return_assistant_tokens_mask=True,
        **template_kwargs,
    )
    input_ids = result["input_ids"]
    masks = result["assistant_masks"]
    if isinstance(masks, list):
        masks = torch.tensor(masks)
    if input_ids.dim() == 2:
        input_ids = input_ids.squeeze(0)
    if masks.dim() == 2:
        masks = masks.squeeze(0)
    masks = masks.long()
    last_user_index = max((i for i, msg in enumerate(sample.messages) if msg.role == "user"), default=-1)
    # Last-turn masking already excludes all earlier rounds. Only exclusions
    # inside the retained round need additional per-message span projection.
    needs_message_exclusions = _ASSISTANT_LEARN not in template_kwargs and any(
        not msg.learn and msg.role in _ASSISTANT_MASKED_ROLES and (not last_turn_only or i > last_user_index)
        for i, msg in enumerate(sample.messages)
    )
    if needs_message_exclusions or mask_reasoning:
        # Keep HF's exact generation boundaries, intersecting with message
        # selection and optional reasoning exclusions in the full render.
        selected_ids, selected_mask = _render_per_message_fallback(
            sample,
            tokenizer=tokenizer,
            apply_chat_template_kwargs=apply_chat_template_kwargs,
            effective_template=effective_template,
            last_turn_only=last_turn_only,
            message_selection_only=not mask_reasoning,
            mask_reasoning=mask_reasoning,
            ignore_empty_think=ignore_empty_think,
        )
        if not torch.equal(input_ids, selected_ids):
            raise RuntimeError("Native generation mask and message selection token sequences differ.")
        masks = masks * selected_mask
    elif last_turn_only:
        # HF's assistant_masks mark every assistant span with a run of 1s
        # (0s over tool/user turns between them). The last round can span
        # several such runs (tool-call + answer), so keep one trailing run per
        # learnable assistant message in it — not just the final run, which
        # would drop an earlier tool-call span and diverge from Path 2.
        n_runs = _last_round_assistant_run_count(sample)
        masks = _keep_last_n_mask_runs(masks, n_runs)
    return input_ids.long(), masks


# Roles that apply_chat_template wraps in a {% generation %} block, so HF's
# return_assistant_tokens_mask marks them with a run of 1s. Tool/user/system
# turns are never marked, so they separate assistant runs with 0s.
_ASSISTANT_MASKED_ROLES = {"assistant", "function_call"}


def _last_round_assistant_run_count(sample: CanonicalSample) -> int:
    """Number of learnable assistant-masked messages in the final user round.

    Assumes one message renders as exactly one ``{% generation %}`` block (one
    run of 1s), which holds for every shipped template. A custom template that
    split a message across two blocks would keep one run too few — dropping,
    never over-including, a supervised span (fails safe).
    """
    last_round = _last_round_learn_indices(sample)
    return sum(1 for i in last_round if sample.messages[i].role in _ASSISTANT_MASKED_ROLES)


def _keep_last_n_mask_runs(masks: torch.Tensor, n: int) -> torch.Tensor:
    """Zero out all but the final ``n`` contiguous runs of 1s in a 1D 0/1 mask.

    ``n <= 0`` clears the mask; ``n`` >= the number of runs is a no-op.
    """
    if masks.numel() == 0 or int(masks.sum()) == 0:
        return masks
    if n <= 0:
        return torch.zeros_like(masks)
    m = masks.tolist()
    total = len(m)
    out = [0] * total
    runs_kept = 0
    i = total - 1
    while i >= 0 and runs_kept < n:
        if m[i] == 0:
            i -= 1
            continue
        # walk back over this contiguous run of 1s, copying it into out
        while i >= 0 and m[i] == 1:
            out[i] = 1
            i -= 1
        runs_kept += 1
    return torch.tensor(out, dtype=masks.dtype)


def _thread_local_chat_template_kwargs(tokenizer, apply_chat_template_kwargs: dict | None) -> dict:
    """Avoid sharing HF AssistantTracker state across prefetch threads.

    Transformers caches compiled Jinja templates by the template string. The
    compiled environment owns the ``AssistantTracker`` used by
    ``return_assistant_tokens_mask=True``, and that tracker is not thread-safe.
    Appending a Jinja comment makes each prefetch thread use a distinct
    compiled environment without changing rendered text.
    """
    kwargs = dict(apply_chat_template_kwargs or {})
    template = kwargs.get("chat_template") or getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        kwargs["chat_template"] = f"{template}{{# relax_thread={threading.get_ident()} #}}"
    return kwargs


_THINK_OPEN = "<think>\n"
_THINK_OPEN_TAG = "<think>"
_THINK_CLOSE_TAG = "</think>"
_NON_THINKING_PREFIX = "<think>\n\n</think>\n\n"
_IM_END = "<|im_end|>"
# Qwen3.5 wraps tool messages inside a user block as
# `<tool_response>\n{content}\n</tool_response>`; other ChatML templates use
# an independent `<|im_start|>tool\n` turn. Accept both boundaries.
_TOOL_RESPONSE_OPEN = "<tool_response>\n"
_TOOL_RESPONSE_CLOSE = "\n</tool_response>"

# DeepSeek-V4 markers — copied byte-for-byte from the model's chat_template.jinja
# (fullwidth vertical bar U+FF5C `｜` and the U+2581 `▁` in the EOS token). These
# are NOT ChatML, so the ChatML fallback cannot parse them.
_DS_USER = "<｜User｜>"
_DS_ASSISTANT = "<｜Assistant｜>"
_DS_EOS = "<｜end▁of▁sentence｜>"


@dataclass(frozen=True)
class _MsgSpan:
    """Character span of one rendered message, for loss-mask projection.

    ``learn_start``/``span_end`` bound the chars to mark when ``msg.learn`` is
    True; ``next_cursor`` is where the scan resumes for the following message
    (it can differ from ``span_end`` — e.g. ChatML tool wrappers end the learn
    region before the closing tag but resume past it).
    """

    learn_start: int
    span_end: int
    next_cursor: int


class _ChatTemplateDialect(Protocol):
    """Locates each rendered message's span for the offset-mapping fallback.

    A dialect only knows how to find message boundaries in the rendered text;
    the shared render + sanity-check + char→token projection stay in
    ``_render_per_message_fallback``.
    """

    name: str

    def matches(self, template: str | None) -> bool: ...

    def locate(self, text: str, cursor: int, msg: CanonicalMessage) -> _MsgSpan: ...


class _ChatMLDialect:
    """ChatML turns, with standalone tool turns or Qwen-style tool messages
    wrapped in ``<tool_response>…</tool_response>``.

    The implicit default.
    """

    name = "chatml"

    def matches(self, template: str | None) -> bool:
        return bool(template) and "<|im_start|>" in template

    def locate(self, text: str, cursor: int, msg: CanonicalMessage) -> _MsgSpan:
        header = f"<|im_start|>{msg.role}\n"
        header_pos = text.find(header, cursor)
        open_pos = text.find(_TOOL_RESPONSE_OPEN, cursor) if msg.role == "tool" else -1
        if msg.role == "tool" and (header_pos < 0 or 0 <= open_pos < header_pos):
            if open_pos < 0:
                raise RuntimeError(
                    f"could not locate <tool_response> for tool message after cursor {cursor} "
                    f"in rendered chat template output"
                )
            content_start = open_pos + len(_TOOL_RESPONSE_OPEN)
            close_pos = text.find(_TOOL_RESPONSE_CLOSE, content_start)
            if close_pos < 0:
                raise RuntimeError("could not locate </tool_response> for tool message")
            span_end = close_pos
            next_cursor = close_pos + len(_TOOL_RESPONSE_CLOSE)
        else:
            if header_pos < 0:
                raise RuntimeError(
                    f"could not locate {msg.role!r} message after cursor {cursor} in rendered chat template output"
                )
            content_start = header_pos + len(header)
            end_pos = text.find(_IM_END, content_start)
            if end_pos < 0:
                raise RuntimeError(f"could not locate <|im_end|> for {msg.role!r} message")
            span_end = end_pos + len(_IM_END)
            if span_end < len(text) and text[span_end] == "\n":
                span_end += 1
            next_cursor = span_end

        learn_start = content_start
        # Keep the leading `<think>\n` opener out of the loss (it's a scaffold tag).
        if msg.role == "assistant" and text[content_start : content_start + len(_THINK_OPEN)] == _THINK_OPEN:
            learn_start += len(_THINK_OPEN)
        return _MsgSpan(learn_start=learn_start, span_end=span_end, next_cursor=next_cursor)


class _DeepSeekV4Dialect:
    """DeepSeek-V4: ``<｜User｜>`` / ``<｜Assistant｜>`` … ``<｜end▁of▁sentence｜>``.

    Each assistant turn skips its leading thinking/plain-mode scaffold, then
    learns the reasoning body, closing ``</think>``, answer content,
    ``<｜DSML｜tool_calls>`` block, and ``<｜end▁of▁sentence｜>``. Non-assistant
    turns (system / user / developer / tool / latest_reminder) are never
    learned and never move the cursor, so multi-turn + system + tool_calls +
    tool-return agent sessions work: DeepSeek merges tool results into the user
    block with no own ``<｜User｜>`` opener, so only the forward
    ``<｜Assistant｜>`` scan is reliable. (Two consecutive assistant turns with
    no encoder-emitted prefix fall back to learning from the cursor.)
    """

    name = "deepseek_v4"

    def matches(self, template: str | None) -> bool:
        return bool(template) and _DS_ASSISTANT in template and _DS_USER in template

    def locate(self, text: str, cursor: int, msg: CanonicalMessage) -> _MsgSpan:
        if msg.role == "assistant":
            # Locate the assistant turn between its optional `<｜Assistant｜>`
            # prompt and inclusive EOS. The leading mode scaffold is trimmed
            # from the learn region below.
            end_pos = text.find(_DS_EOS, cursor)
            if end_pos < 0:
                raise RuntimeError(f"could not locate {_DS_EOS!r} for assistant message after cursor {cursor}")
            prefix_pos = text.find(_DS_ASSISTANT, cursor)
            if 0 <= prefix_pos < end_pos:
                learn_start = prefix_pos + len(_DS_ASSISTANT)
            else:
                # No own `<｜Assistant｜>` prefix (e.g. consecutive assistant turns, where
                # the encoder emits no transition): learn from the current cursor.
                learn_start = cursor
            # Match the ChatML/Qwen scaffold contract: prompt-format tokens that
            # select thinking/plain mode are context, not prediction targets.
            # Keep the reasoning body, its closing `</think>`, answer/tool calls,
            # and EOS supervised. In plain mode DeepSeek emits only a leading
            # `</think>` scaffold, which is excluded in full.
            if text.startswith(_THINK_CLOSE_TAG, learn_start):
                learn_start += len(_THINK_CLOSE_TAG)
            if text.startswith(_THINK_OPEN, learn_start):
                learn_start += len(_THINK_OPEN)
            elif text.startswith(_THINK_OPEN_TAG, learn_start):
                learn_start += len(_THINK_OPEN_TAG)
            span_end = end_pos + len(_DS_EOS)  # EOS inclusive — model learns to stop
            return _MsgSpan(learn_start=learn_start, span_end=span_end, next_cursor=span_end)

        # Non-learned turns (system / user / developer / tool / latest_reminder): do NOT
        # advance the cursor by marker. In DeepSeek-V4 a `tool` result merges into the
        # current user block with NO own `<｜User｜>` opener (chat_template.jinja:96-103),
        # and consecutive user/tool turns share one `<｜User｜>`, so any per-message marker
        # search mis-advances the cursor and breaks the next `<｜Assistant｜>` scan. Since
        # these turns contribute nothing to the loss, leave the cursor put — the assistant
        # branch forward-finds the next `<｜Assistant｜>`, correctly skipping this content.
        # This is what makes multi-turn + system + tool_calls + tool-return sessions work.
        return _MsgSpan(learn_start=cursor, span_end=cursor, next_cursor=cursor)


class _GLMDialect:
    """GLM role tokens delimit turns without a separate end-of-message
    token."""

    name = "glm"
    _observation = "<|observation|>"
    _user = "<|user|>"
    _headers = ("<|system|>", _user, "<|assistant|>", _observation)

    def matches(self, template: str | None) -> bool:
        return is_glm_chat_template(template)

    _probe_marker = re.compile(r"\x00relax-glm-mask:(\d+):\d+\x00")

    _boundary_marker = "\x00relax-glm-boundary\x00"
    _delimiters = (*_headers, "<tool_response>", "</tool_response>")
    _delimiter_pattern = "|".join(map(re.escape, _delimiters))
    _tagged_delimiters = re.compile(f"({re.escape(_boundary_marker)})?({_delimiter_pattern})")

    def _mark_delimiters(self, text: str) -> str:
        return re.sub(self._delimiter_pattern, lambda match: self._boundary_marker + match[0], text)

    def _mark_output_expression(self, environment, tokens: list[tuple[str, str]]) -> str:
        from jinja2 import nodes

        # Tag candidate literals in an AST-only probe. Walk expressions that
        # produce output, leaving predicate and function argument literals alone.
        literals = {
            index: f"\x00{index}\x00"
            for index, (kind, value) in enumerate(tokens)
            if kind == "string" and (value[1:-1] == "<|" or re.search(self._delimiter_pattern, value))
        }
        if not literals:
            return "".join(value for _, value in tokens)
        probe = "".join(
            value[:1] + literals[index] + value[1:] if index in literals else value
            for index, (_, value) in enumerate(tokens)
        )
        output = environment.parse("{{" + probe + "}}").body[0]
        pending = list(output.nodes)
        emitted = []
        dynamic_starts = set()
        while pending:
            node = pending.pop()
            if isinstance(node, nodes.Const) and isinstance(node.value, str):
                emitted.append(node.value)
            elif isinstance(node, nodes.Concat):
                # The opening literal can be emitted as part of a dynamically
                # assembled role header, e.g. '<|' ~ message.role ~ '|>'.
                for start, role, end in zip(node.nodes, node.nodes[1:], node.nodes[2:], strict=False):
                    if (
                        isinstance(start, nodes.Const)
                        and isinstance(start.value, str)
                        and start.value.endswith("<|")
                        and isinstance(end, nodes.Const)
                        and isinstance(end.value, str)
                        and end.value.startswith("|>")
                        and (
                            isinstance(role, nodes.Getattr)
                            and role.attr == "role"
                            or isinstance(role, nodes.Getitem)
                            and isinstance(role.arg, nodes.Const)
                            and role.arg.value == "role"
                        )
                    ):
                        dynamic_starts.add(start.value.removesuffix("<|"))
                pending.extend(node.nodes)
            elif isinstance(node, nodes.Add):
                pending.extend((node.left, node.right))
            elif isinstance(node, nodes.CondExpr):
                pending.extend((node.expr1, node.expr2))
        marked = []
        for index, (_, value) in enumerate(tokens):
            literal = literals.get(index)
            if literal in dynamic_starts:
                value = value[:1] + self._boundary_marker + value[1:]
            elif literal is not None and any(text.startswith(literal) for text in emitted):
                value = self._mark_delimiters(value)
            marked.append(value)
        return "".join(marked)

    @lru_cache(maxsize=128)
    def marked_template(self, template: str) -> str:
        from jinja2 import Environment

        environment = Environment(keep_trailing_newline=True)
        rendered = []
        expression = None
        for _, kind, value in environment.lex(template):
            if kind == "variable_begin":
                rendered.append(value)
                expression = []
            elif kind == "variable_end":
                rendered.extend((self._mark_output_expression(environment, expression), value))
                expression = None
            elif expression is not None:
                expression.append((kind, value))
            else:
                rendered.append(self._mark_delimiters(value) if kind == "data" else value)
        return "".join(rendered)

    def mask_text(self, marked_text: str) -> str:
        # Keep only delimiters emitted by the template. Payload positions
        # still index the original rendering, including any literal delimiters.
        shadow = self._tagged_delimiters.sub(lambda match: match[2] if match[1] else " " * len(match[2]), marked_text)
        return shadow.replace(self._boundary_marker, "")

    def locate_nonassistant_spans(
        self, text: str, messages: list[dict[str, Any]], render: Callable[[list[dict[str, Any]]], str]
    ) -> dict[int, list[_MsgSpan]]:
        """Trace system and tool payloads through the native template's
        rendering order."""
        tagged_messages = list(messages)
        expected_markers = set()
        if self._probe_marker.search(text):
            raise ValueError("GLM message contains a reserved supervision marker")

        for index, message in enumerate(messages):
            role = message["role"]
            if role not in ("system", "tool"):
                continue
            content = message["content"]
            grouped = (
                role == "tool"
                and isinstance(content, list)
                and content
                and isinstance(content[0], dict)
                and "output" in content[0]
            )
            markers = [f"\x00relax-glm-mask:{index}:{part}\x00" for part in range(len(content) if grouped else 1)]
            expected_markers.update(markers)
            tagged_content = (
                [{**entry, "output": marker} for entry, marker in zip(content, markers, strict=True)]
                if grouped
                else markers[0]
            )
            tagged_messages[index] = {**message, "content": tagged_content}

        probe = render(tagged_messages)
        matches = list(self._probe_marker.finditer(probe))
        if len(matches) != len(expected_markers) or {match[0] for match in matches} != expected_markers:
            raise ValueError("GLM chat template did not render each system or tool payload exactly once")
        if any(text.count(tag) != probe.count(tag) for tag in self._delimiters):
            raise ValueError("GLM template changed the boundaries while tracing system or tool payloads")

        prefix = probe[: matches[0].start()]
        if not text.startswith(prefix):
            raise ValueError("Cannot align GLM system and tool payloads with rendered messages")
        spans: dict[int, list[_MsgSpan]] = {}
        start = len(prefix)
        for position, match in enumerate(matches):
            index = int(match[1])
            last = position + 1 == len(matches)
            boundary = probe[match.end() : len(probe) if last else matches[position + 1].start()]
            end = len(text) - len(boundary) if last else text.find(boundary, start)
            if end < start or not text.startswith(boundary, end):
                raise ValueError("Cannot align GLM system and tool payloads with rendered messages")
            closing_tag = "</tool_response>"
            next_cursor = end + (len(closing_tag) if boundary.startswith(closing_tag) else 0)
            spans.setdefault(index, []).append(_MsgSpan(start, end, next_cursor))
            start = end + len(boundary)
        return spans

    def locate(self, text: str, cursor: int, msg: CanonicalMessage) -> _MsgSpan:
        if msg.role == "tool":
            opener, closer = "<tool_response>", "</tool_response>"
            start = text.find(opener, cursor)
            end = text.find(closer, start + len(opener)) if start >= 0 else -1
            if start < 0 or end < 0:
                raise RuntimeError(f"could not locate GLM tool response after cursor {cursor}")
            return _MsgSpan(start + len(opener), end, end + len(closer))
        header = f"<|{msg.role}|>"
        start = text.find(header, cursor)
        if start < 0:
            raise RuntimeError(f"could not locate GLM {msg.role!r} message after cursor {cursor}")
        start += len(header)
        ends = [pos for marker in self._headers if (pos := text.find(marker, start)) >= 0]
        end = min(ends, default=len(text))
        learn_end = end
        if msg.role == "assistant":
            if text.startswith(_THINK_OPEN_TAG, start):
                start += len(_THINK_OPEN_TAG)
            elif text.startswith(_THINK_CLOSE_TAG, start):
                # A bare close tag selects non-thinking mode in the prompt.
                start += len(_THINK_CLOSE_TAG)
            # GLM can end a completed assistant turn by handing off to the
            # tool or user. The next message's payload is outside this span.
            handoff = self._observation if msg.tool_calls else self._user
            if (msg.tool_calls or msg.content) and text.startswith(handoff, end):
                learn_end += len(handoff)
        return _MsgSpan(start, learn_end, end)


# ChatML is the implicit default: unknown non-ChatML templates degrade to it
# rather than mis-parsing. Non-default dialects are sniffed from the effective
# template first.
_NON_DEFAULT_DIALECTS: tuple[_ChatTemplateDialect, ...] = (_DeepSeekV4Dialect(), _GLMDialect())
_DEFAULT_DIALECT: _ChatTemplateDialect = _ChatMLDialect()


def _select_dialect(template: str | None) -> _ChatTemplateDialect:
    for dialect in _NON_DEFAULT_DIALECTS:
        if dialect.matches(template):
            return dialect
    return _DEFAULT_DIALECT


@dataclass(frozen=True)
class _Dialect:
    """Turn delimiters for the fallback's text scan.

    ChatML and gemma-4 frame turns differently; same scan, other delimiters.
    """

    name: str
    role_names: dict  # canonical role -> the name the template renders
    header_fmt: str  # "{role}" placeholder
    end: str
    think_open: str | None  # None: nothing to exclude — the whole reply is learned
    think_close: str | None  # None: skip only the opener (ChatML <think>\n)
    supports_tools: bool

    def header(self, role: str) -> str:
        return self.header_fmt.format(role=self.role_names.get(role, role))


_CHATML = _Dialect(
    name="chatml",
    role_names={},
    header_fmt="<|im_start|>{role}\n",
    end=_IM_END,
    think_open=_THINK_OPEN,
    think_close=None,
    supports_tools=True,
)

# gemma-4 renders the assistant role as "model". Reasoning is a delimited block,
# so the mask must resume after <channel|> rather than after a fixed-length
# opener. Matches THUDM/slime's gen_multi_turn_loss_mask_gemma4.
_GEMMA4 = _Dialect(
    name="gemma4",
    role_names={"assistant": "model"},
    header_fmt="<|turn>{role}\n",
    end="<turn|>",
    think_open="<|channel>thought\n",
    think_close="<channel|>",
    supports_tools=False,
)

# Same delimiters, but the reasoning block stays IN the loss. Only reachable via
# GEMMA4_SFT_THINKING=1, which patches the Jinja to emit an empty thought block
# on every assistant turn -- see gemma4_chat_template_patch.py.
_GEMMA4_THINKING = replace(_GEMMA4, name="gemma4_thinking", think_open=None, think_close=None)


def _detect_dialect(rendered_text: str) -> _Dialect:
    """Pick delimiters from what the template actually emitted."""
    if "<|turn>" in rendered_text and "<turn|>" in rendered_text:
        if os.environ.get("GEMMA4_SFT_THINKING", "0") in ("1", "true", "True"):
            return _GEMMA4_THINKING
        return _GEMMA4
    return _CHATML


def _prepare_chat_messages(
    sample: CanonicalSample,
    apply_chat_template_kwargs: dict | None,
    *,
    last_turn_only: bool,
    normalize_deepseek_reasoning: bool = False,
    normalize_qwen38_reasoning: bool = False,
    normalize_mimo_reasoning: bool = False,
    normalize_muse_glimmer: bool = False,
    mask_reasoning: bool = False,
) -> tuple[list[dict[str, Any]], dict]:
    """Prepare template input, including the ms-swift non-thinking prefix.

    ``add_non_thinking_prefix`` is an ms-swift preprocessing option rather than
    a Hugging Face chat-template variable.  Consume it here so launchers can
    request the same training input without forwarding an inert kwarg to Jinja.
    With last-round loss, ms-swift only adds the prefix to assistant messages
    after the final user query; otherwise it considers every assistant message.
    """
    template_kwargs = dict(apply_chat_template_kwargs or {})
    ms_swift_compat = bool(template_kwargs.pop(GEMMA4_MS_SWIFT_COMPAT_KWARG, False))
    add_non_thinking_prefix = bool(template_kwargs.pop("add_non_thinking_prefix", False))
    messages = _to_chat_messages(
        sample,
        normalize_deepseek_reasoning=normalize_deepseek_reasoning,
        include_tool_correlation=not ms_swift_compat,
        normalize_qwen38_reasoning=normalize_qwen38_reasoning,
        normalize_mimo_reasoning=normalize_mimo_reasoning,
        mask_reasoning=mask_reasoning,
    )
    if normalize_muse_glimmer:
        messages = _normalize_muse_glimmer_messages(messages)
    if _ASSISTANT_LEARN in template_kwargs:
        # MiniMax renders only assistant turns, including legacy function calls.
        for message in messages:
            if message["role"] == "function_call":
                message["role"] = "assistant"
    if not add_non_thinking_prefix or normalize_qwen38_reasoning or normalize_mimo_reasoning:
        # Both native templates render their own think scaffold.
        return messages, template_kwargs

    start_index = (
        max((i for i, message in enumerate(messages) if message["role"] == "user"), default=-1)
        if last_turn_only
        else -1
    )
    for index, message in enumerate(messages):
        content = message.get("content")
        if (
            index >= start_index
            and message["role"] == "assistant"
            and isinstance(content, str)
            and message.get("reasoning_content") is None
            and not content.startswith((_THINK_OPEN_TAG, _NON_THINKING_PREFIX))
        ):
            message["content"] = _NON_THINKING_PREFIX + content
    return messages, template_kwargs


def _empty_think_region_end(rendered_text: str, content_start: int, span_end: int) -> int:
    """If the assistant content at ``content_start`` opens with a `<think>`
    block whose inner text is empty/whitespace, return the char offset just
    past the closing `</think>` and any trailing whitespace (so the whole
    empty-think region can be kept out of the loss). Otherwise return -1.

    Handles both `<think>\\n\\n</think>` (Qwen3.5 non-thinking default) and
    `<think></think>`. Only the region up to ``span_end`` is considered.
    """
    if rendered_text[content_start : content_start + len(_THINK_OPEN_TAG)] != _THINK_OPEN_TAG:
        return -1
    inner_start = content_start + len(_THINK_OPEN_TAG)
    close_pos = rendered_text.find(_THINK_CLOSE_TAG, inner_start, span_end)
    if close_pos < 0:
        return -1
    if rendered_text[inner_start:close_pos].strip() != "":
        return -1  # non-empty think — keep it (only default opener-skip applies)
    end = close_pos + len(_THINK_CLOSE_TAG)
    # swallow trailing whitespace/newlines after </think> so they don't train
    while end < span_end and rendered_text[end] in (" ", "\n", "\t", "\r"):
        end += 1
    return end


def _reasoning_region_end(text: str, start: int, end: int, reasoning: str | None) -> int:
    """Exclude a leading think block, retaining the original rendered input.

    A structured reasoning field disambiguates literal closing tags inside
    reasoning or answers. Without it, reject ambiguous or incomplete blocks
    instead of silently supervising reasoning or masking an answer.
    """
    if not text.startswith(_THINK_OPEN_TAG, start):
        return start
    body_start = start + len(_THINK_OPEN_TAG)
    close = text.find(_THINK_CLOSE_TAG, body_start, end)
    if isinstance(reasoning, str):
        while close >= 0 and text[body_start:close].strip() != reasoning.strip():
            close = text.find(_THINK_CLOSE_TAG, close + len(_THINK_CLOSE_TAG), end)
        if close < 0:
            raise ValueError("Cannot align reasoning_content with the rendered thinking block")
    elif close >= 0 and text[body_start:close].strip():
        if text.find(_THINK_CLOSE_TAG, close + len(_THINK_CLOSE_TAG), end) >= 0:
            raise ValueError("Ambiguous thinking block; provide structured reasoning_content to mask reasoning")
    if close < 0:
        raise ValueError("Cannot mask an unterminated thinking block")
    return close + len(_THINK_CLOSE_TAG)


def _render_per_message_fallback(
    sample: CanonicalSample,
    *,
    tokenizer,
    apply_chat_template_kwargs: dict | None = None,
    effective_template: str | None = None,
    last_turn_only: bool = False,
    ignore_empty_think: bool = False,
    mask_reasoning: bool = False,
    message_selection_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Path 2: single full render + char-level mask projected back through
    `offset_mapping`.

    Approach mirrors slime PR THUDM/slime#1742: rendering messages one at a
    time breaks on templates that validate the message list as a whole
    (e.g. Qwen3.5-VL aborts with "No user query found in messages." on an
    assistant-only list) and also on templates that re-render past turns
    based on the full message sequence (Qwen3.5-VL drops `<think>` blocks
    from prior assistants once a new user turn appears, so any
    chunked-prefix length delta is wrong on multi-turn). Instead:

      1. ``apply_chat_template(messages, tokenize=False)`` → ``rendered_text``
      2. fast-tokenize that text with ``return_offsets_mapping=True``
      3. sanity-check the re-tokenize matches the direct tokenize
      4. scan the text for per-message spans using the marker DIALECT selected
         from ``effective_template`` (ChatML by default, DeepSeek-V4 for its
         ``<｜User｜>``/``<｜Assistant｜>`` markers), marking chars 1 for messages
         where ``learn=True``
      5. project char-mask → token-mask via a prefix-sum on ``offset_mapping``

    Requires a fast tokenizer; raises ``ValueError`` otherwise. Templates
    outside the supported ChatML, DeepSeek-V4, GLM, and Gemma4 dialects should expose
    ``{% generation %}`` markers so Path 1 handles them natively.
    """
    deepseek_dialect = _select_dialect(effective_template)
    qwen38_template = is_qwen38_chat_template(effective_template)
    mimo_template = _is_mimo_chat_template(effective_template)
    msgs, extra_kwargs = _prepare_chat_messages(
        sample,
        apply_chat_template_kwargs,
        last_turn_only=last_turn_only,
        normalize_deepseek_reasoning=(
            deepseek_dialect.name == "deepseek_v4"
            and _EMBEDDED_THINK_INDICES_KEY in (apply_chat_template_kwargs or {})
        ),
        normalize_qwen38_reasoning=qwen38_template,
        normalize_mimo_reasoning=mimo_template,
        mask_reasoning=mask_reasoning,
    )
    rendered_text = tokenizer.apply_chat_template(msgs, tools=sample.tools, tokenize=False, **extra_kwargs)
    boundary_text = rendered_text
    glm = deepseek_dialect if isinstance(deepseek_dialect, _GLMDialect) else None
    if glm is not None:
        assert effective_template is not None
        marked_kwargs = {**extra_kwargs, "chat_template": glm.marked_template(effective_template)}

        def render_marked(messages: list[dict[str, Any]]) -> str:
            return tokenizer.apply_chat_template(messages, tools=sample.tools, tokenize=False, **marked_kwargs)

        marked_text = render_marked(msgs)
        if marked_text.replace(glm._boundary_marker, "") != rendered_text:
            raise ValueError("GLM template boundary probe changed the original rendering")
        boundary_text = glm.mask_text(marked_text)

    # Match HF apply_chat_template's encoding options. In particular, it
    # defaults truncation to False, while tokenizer(text, max_length=N) can truncate.
    offset_kwargs = dict(extra_kwargs.get("tokenizer_kwargs") or {})
    offset_kwargs.update(
        add_special_tokens=False,
        return_offsets_mapping=True,
        padding=extra_kwargs.get("padding", False),
        truncation=extra_kwargs.get("truncation", False),
        max_length=extra_kwargs.get("max_length"),
    )
    tokenized = tokenizer(rendered_text, **offset_kwargs)
    token_ids = tokenized["input_ids"]
    offset_mapping = tokenized.get("offset_mapping")
    if offset_mapping is None:
        raise ValueError(
            "SFT loss-mask fallback requires a fast tokenizer with "
            "`return_offsets_mapping` support; got a slow tokenizer."
        )

    expected = tokenizer.apply_chat_template(msgs, tools=sample.tools, tokenize=True, **extra_kwargs)
    if isinstance(expected, Mapping):
        expected = expected["input_ids"]
    if isinstance(expected, torch.Tensor):
        if expected.dim() > 1:
            expected = expected[0]
        expected = expected.tolist()
    elif len(expected) > 0 and isinstance(expected[0], list):
        expected = expected[0]
    if list(token_ids) != list(expected):
        raise RuntimeError(
            "Rendered-text re-tokenization does not match direct "
            "`apply_chat_template(..., tokenize=True)` output; mask projection "
            "via offset_mapping would be unreliable."
        )

    dialect = _detect_dialect(rendered_text)
    if mask_reasoning:
        if dialect.name.startswith("gemma4"):
            dialect = _GEMMA4
        elif deepseek_dialect.name != "deepseek_v4" and "<|im_start|>" not in rendered_text:
            raise ValueError("Reasoning masking requires a ChatML, DeepSeek-V4, or Gemma4 chat template")
    if (
        not message_selection_only
        and dialect.name.startswith("gemma4")
        and any(message.role == "tool" for message in sample.messages)
    ):
        mask_text = _gemma4_context_safe_render(rendered_text, msgs, tokenizer, sample.tools, extra_kwargs)
        char_mask = _mask_gemma4_model_turns(
            mask_text,
            sample,
            dialect,
            last_turn_only=last_turn_only,
            tool_turn_boundary=GEMMA4_SFT_TOOL_TURN_BOUNDARY_SENTINEL in (effective_template or ""),
        )
        return _project_char_mask(token_ids, offset_mapping, char_mask, require_full_token=mask_reasoning)

    last_round_learn_indices = _last_round_learn_indices(sample) if last_turn_only else set()
    char_mask = bytearray(len(rendered_text))  # zeros
    glm_spans = {}
    skip_glm_empty_think = glm is not None and ignore_empty_think and not message_selection_only
    if glm is not None and any(msg.learn and msg.role in ("system", "tool") for msg in sample.messages):
        glm_spans = glm.locate_nonassistant_spans(
            boundary_text, msgs, lambda messages: glm.mask_text(render_marked(messages))
        )
    cursor = 0
    for msg_idx, msg in enumerate(sample.messages):
        if msg_idx in glm_spans:
            for span in glm_spans[msg_idx]:
                if msg.learn and (not last_turn_only or msg_idx in last_round_learn_indices):
                    char_mask[span.learn_start : span.span_end] = b"\x01" * (span.span_end - span.learn_start)
                cursor = max(cursor, span.next_cursor)
            continue
        if deepseek_dialect.name in ("deepseek_v4", "glm"):
            span = deepseek_dialect.locate(boundary_text, cursor, msg)
            if msg.learn and (not last_turn_only or msg_idx in last_round_learn_indices):
                mask_start = cursor if message_selection_only else span.learn_start
                if msg.role == "assistant" and (mask_reasoning or skip_glm_empty_think):
                    # The dialect skips the opener by default; recover its
                    # start to locate the complete leading reasoning block.
                    reasoning = msgs[msg_idx].get("reasoning_content")
                    for opener in (_THINK_OPEN, _THINK_OPEN_TAG):
                        start = span.learn_start - len(opener)
                        if start >= cursor and rendered_text[start : span.learn_start] == opener:
                            if mask_reasoning:
                                mask_start = _reasoning_region_end(rendered_text, start, span.span_end, reasoning)
                            elif (empty_end := _empty_think_region_end(rendered_text, start, span.span_end)) >= 0:
                                # A literal </think> at the start of structured reasoning
                                # looks identical to an empty rendered block. Check whether
                                # this field survived the template's history-clearing gate.
                                if reasoning and reasoning.lstrip().startswith(_THINK_CLOSE_TAG):
                                    probe = list(msgs)
                                    probe[msg_idx] = {
                                        **msgs[msg_idx],
                                        "reasoning_content": reasoning.replace(_THINK_CLOSE_TAG, "", 1),
                                    }
                                    if render_marked(probe) != marked_text:
                                        break
                                mask_start = empty_end
                            break
                for pos in range(mask_start, span.span_end):
                    char_mask[pos] = 1
            cursor = span.next_cursor
            continue
        if msg.role == "tool":
            if not dialect.supports_tools:
                raise RuntimeError(
                    f"tool messages are not supported by the {dialect.name!r} loss-mask dialect; "
                    f"add its tool-call delimiters to _Dialect first"
                )
            span = _DEFAULT_DIALECT.locate(rendered_text, cursor, msg)
            content_start = span.learn_start
            span_end = span.span_end
            cursor = span.next_cursor
        else:
            header = dialect.header(msg.role)
            header_pos = rendered_text.find(header, cursor)
            if header_pos < 0:
                raise RuntimeError(
                    f"could not locate {msg.role!r} message after cursor {cursor} in rendered chat "
                    f"template output (dialect={dialect.name!r}, header={header!r})"
                )
            content_start = header_pos + len(header)
            end_pos = rendered_text.find(dialect.end, content_start)
            if end_pos < 0:
                raise RuntimeError(
                    f"could not locate {dialect.end!r} for {msg.role!r} message (dialect={dialect.name!r})"
                )
            span_end = end_pos + len(dialect.end)
            if span_end < len(rendered_text) and rendered_text[span_end] == "\n":
                span_end += 1
            cursor = span_end

        if not msg.learn:
            continue
        if last_turn_only and msg_idx not in last_round_learn_indices:
            continue

        mask_start = (header_pos if msg.role != "tool" else content_start) if message_selection_only else content_start
        if msg.role == "assistant" and not message_selection_only:
            reasoning = msgs[msg_idx].get("reasoning_content")
            # A literal closing tag at the start of structured reasoning can look like an empty block.
            think_end = -1
            if dialect is _CHATML and not (mask_reasoning and reasoning and reasoning.strip()):
                if ignore_empty_think:
                    think_end = _empty_think_region_end(rendered_text, content_start, span_end)
                elif extra_kwargs.get("enable_thinking") is False and msg_idx:
                    # Custom ChatML templates can ignore enable_thinking. Only exclude an exact prompt suffix.
                    for prefix in (_NON_THINKING_PREFIX, "<think></think>"):
                        if not rendered_text.startswith(prefix, content_start):
                            continue
                        prompt = tokenizer.apply_chat_template(
                            msgs[:msg_idx],
                            tools=sample.tools,
                            tokenize=False,
                            **{**extra_kwargs, "add_generation_prompt": True},
                        )
                        if prompt.endswith(header + prefix):
                            think_end = content_start + len(prefix)
                        break
            if think_end >= 0:
                # empty `<think>…</think>` region (plus trailing whitespace)
                # stays out of the loss.
                mask_start = think_end
            elif mask_reasoning and dialect is _CHATML:
                mask_start = _reasoning_region_end(rendered_text, content_start, span_end, reasoning)
            elif mimo_template and rendered_text.startswith(_THINK_OPEN_TAG, content_start):
                # Thinking mode generates the opener. Chat mode prefills the entire empty block.
                if extra_kwargs.get("enable_thinking") is False:
                    mask_start = _reasoning_region_end(rendered_text, content_start, span_end, reasoning)
            elif dialect.think_open is not None and rendered_text.startswith(dialect.think_open, content_start):
                if dialect.think_close is None:
                    mask_start += len(dialect.think_open)
                else:
                    # Delimited block (gemma-4): the whole reasoning span stays out of
                    # the loss, so training targets only the visible reply.
                    close_pos = rendered_text.find(dialect.think_close, content_start, span_end)
                    if close_pos < 0:
                        raise RuntimeError(f"found {dialect.think_open!r} without a matching {dialect.think_close!r}")
                    mask_start = close_pos + len(dialect.think_close)
        for pos in range(mask_start, span_end):
            char_mask[pos] = 1

    return _project_char_mask(token_ids, offset_mapping, char_mask, require_full_token=mask_reasoning)


def _gemma4_context_safe_render(
    rendered_text: str,
    messages: list[dict[str, Any]],
    tokenizer: Any,
    tools: list[dict] | None,
    template_kwargs: dict,
) -> str:
    """Hide literal context delimiters while preserving every character offset.

    Only the shadow render is scanned for structure. Its inverse must reproduce
    the original render exactly; training always tokenizes the original text.
    """
    delimiters = ("<|turn>", "<turn|>", "<|tool_response>", "<tool_response|>")
    replacements: dict[str, str] = {}
    source = rendered_text + str(messages) + str(tools)
    for index, token in enumerate(delimiters):
        attempt = 0
        while True:
            replacement = hashlib.sha256(f"relax_context_{index}_{attempt}".encode()).hexdigest()[: len(token)]
            if replacement not in source:
                replacements[token] = replacement
                break
            attempt += 1

    def hide(value: Any) -> Any:
        if isinstance(value, str):
            for token, replacement in replacements.items():
                value = value.replace(token, replacement)
            return value
        if isinstance(value, list):
            return [hide(part) for part in value]
        if isinstance(value, dict):
            return {hide(key): hide(part) for key, part in value.items()}
        return value

    shadow_messages = [
        {**message, "content": hide(message.get("content"))} if message["role"] != "assistant" else message
        for message in messages
    ]
    # Tool schemas are system context. Keep their input untouched: rewriting
    # keys before Jinja's dictsort can change their order and character offsets.
    mask_tool_context = any(token in str(tools) for token in delimiters)
    if shadow_messages == messages and not mask_tool_context:
        return rendered_text
    shadow = tokenizer.apply_chat_template(shadow_messages, tools=tools, tokenize=False, **template_kwargs)
    if mask_tool_context:
        without_tools = tokenizer.apply_chat_template(shadow_messages, tools=[], tokenize=False, **template_kwargs)
        role = next((message["role"] for message in messages if message["role"] in {"user", "assistant"}), None)
        start = without_tools.find(_GEMMA4.header(role)) if role is not None else -1
        if start < 0 or not shadow.endswith(without_tools[start:]):
            raise RuntimeError("Could not align Gemma4 tool context with the rendered conversation")
        # The unchanged conversation suffix locates the complete system/tool
        # prefix, including schemas whose parameter names contain turn markers.
        context_end = len(shadow) - len(without_tools[start:])
        shadow = hide(shadow[:context_end]) + shadow[context_end:]
    restored = shadow
    for token, replacement in replacements.items():
        restored = restored.replace(replacement, token)
    if restored != rendered_text or len(shadow) != len(rendered_text):
        raise RuntimeError("Could not align Gemma4 context delimiters with the rendered messages")
    return shadow


def _mask_gemma4_model_turns(
    rendered_text: str,
    sample: CanonicalSample,
    dialect: _Dialect,
    *,
    last_turn_only: bool,
    tool_turn_boundary: bool = False,
) -> bytearray:
    """Mask Gemma4 model turns while excluding embedded tool responses."""
    selected_messages = sample.messages
    if last_turn_only:
        last_user_index = max((i for i, message in enumerate(selected_messages) if message.role == "user"), default=-1)
        selected_messages = selected_messages[last_user_index + 1 :]
    assistant_only = all(message.learn == (message.role == "assistant") for message in selected_messages)
    learned_indices = [index for index, message in enumerate(selected_messages) if message.learn]
    final_only = (
        bool(selected_messages)
        and learned_indices == [len(selected_messages) - 1]
        and selected_messages[-1].role == "assistant"
    )
    if not assistant_only and not final_only:
        raise RuntimeError("Gemma4 tool-call fallback supports all assistant messages or only the final assistant")

    spans = []
    model_header = dialect.header("assistant")
    cursor = 0
    while True:
        header_pos = rendered_text.find(model_header, cursor)
        if header_pos < 0:
            break
        content_start = header_pos + len(model_header)
        end_pos = rendered_text.find(dialect.end, content_start)
        if end_pos < 0:
            raise RuntimeError(f"could not locate {dialect.end!r} for a Gemma4 model turn")
        span_end = end_pos + len(dialect.end)
        if span_end < len(rendered_text) and rendered_text[span_end] == "\n":
            span_end += 1
        spans.append((header_pos, content_start, end_pos, span_end))
        cursor = span_end

    if not spans:
        raise RuntimeError("could not locate a Gemma4 model turn in rendered chat template output")
    if last_turn_only and tool_turn_boundary:
        # A tool trajectory can contain several model spans after the final
        # user turn: each tool call now ends with its own supervised EOT, and
        # the following tool response starts a fresh model span. Keep all of
        # those spans, not just the final answer span.
        last_user_index = max((i for i, message in enumerate(sample.messages) if message.role == "user"), default=-1)
        final_round = sample.messages[last_user_index + 1 :]
        if not any(message.role == "assistant" for message in final_round):
            raise RuntimeError("could not locate an assistant message in the final Gemma4 user round")
        span_count = 1 + sum(
            message.role == "assistant"
            and bool(message.tool_calls)
            and index + 1 < len(final_round)
            and final_round[index + 1].role == "tool"
            for index, message in enumerate(final_round)
        )
        spans = spans[-span_count:]
    elif last_turn_only:
        spans = spans[-1:]
    if final_only and not assistant_only:
        final = sample.messages[-1]
        content = final.content
        if isinstance(content, list) and all(part.get("type") == "text" for part in content):
            content = "".join(part["text"].strip() for part in content)
        if not isinstance(content, str) or not content.strip() or final.tool_calls:
            raise RuntimeError("Gemma4 final-only tool-call loss requires a nonempty final text answer")
        header_pos, content_start, end_pos, span_end = spans[-1]
        # A tool-call and its final answer can share one rendered model turn.
        # Match the complete final payload at the turn's end, so earlier model
        # text, calls and embedded tool responses remain context-only.
        answer_start = rendered_text.rfind(content.strip(), content_start, end_pos)
        if answer_start < 0 or rendered_text[answer_start + len(content.strip()) : end_pos].strip():
            raise RuntimeError("Could not align the complete final Gemma4 answer with the rendered model turn")
        spans = [(header_pos, answer_start, end_pos, span_end)]

    char_mask = bytearray(len(rendered_text))
    for _, content_start, end_pos, span_end in spans:
        for pos in range(content_start, span_end):
            char_mask[pos] = 1

        excluded_spans = [("<|tool_response>", "<tool_response|>")]
        if dialect.think_open is not None and dialect.think_close is not None:
            excluded_spans.append((dialect.think_open, dialect.think_close))
        for open_marker, close_marker in excluded_spans:
            search_pos = content_start
            while True:
                open_pos = rendered_text.find(open_marker, search_pos, end_pos)
                if open_pos < 0:
                    break
                if not char_mask[open_pos]:
                    # Tool payloads already excluded above can contain literal
                    # (including unmatched) thought delimiters.
                    search_pos = open_pos + len(open_marker)
                    continue
                close_pos = rendered_text.find(close_marker, open_pos + len(open_marker), end_pos)
                if close_pos < 0:
                    raise RuntimeError(f"found {open_marker!r} without a matching {close_marker!r}")
                excluded_end = close_pos + len(close_marker)
                for pos in range(open_pos, excluded_end):
                    char_mask[pos] = 0
                search_pos = excluded_end
    return char_mask


def _project_char_mask(
    token_ids: list[int],
    offset_mapping: list[tuple[int, int]],
    char_mask: bytearray,
    *,
    require_full_token: bool = False,
):
    """Project a rendered-text character mask onto tokenizer offsets."""
    psum = [0] * (len(char_mask) + 1)
    for index, value in enumerate(char_mask):
        psum[index + 1] = psum[index] + value

    loss_mask = [0] * len(token_ids)
    for index, (start, end) in enumerate(offset_mapping):
        covered = psum[end] - psum[start]
        # A boundary token must not leak masked reasoning into the loss.
        if end > start and (covered == end - start if require_full_token else covered > 0):
            loss_mask[index] = 1
    return torch.tensor(token_ids, dtype=torch.long), torch.tensor(loss_mask, dtype=torch.long)


def _merge_per_sample_kwargs(
    sample: CanonicalSample,
    apply_chat_template_kwargs: dict | None,
    tokenizer: Any,
    *,
    thinking_key: str | None = None,
) -> dict:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    per_sample = metadata.get("apply_chat_template_kwargs") or {}
    dataset_kwargs = metadata.get("chat_template_kwargs")
    if isinstance(dataset_kwargs, dict) and isinstance(dataset_kwargs.get("enable_thinking"), bool):
        # MiMo's dataset flag overrides recipe defaults, but never an explicit row switch or alias.
        template = per_sample.get("chat_template", (apply_chat_template_kwargs or {}).get("chat_template"))
        if _is_mimo_chat_template(template or getattr(tokenizer, "chat_template", None)) and not any(
            per_sample.get(key) is not None for key in THINKING_KEYS
        ):
            per_sample = {**per_sample, "enable_thinking": dataset_kwargs["enable_thinking"]}
    return merge_chat_template_kwargs(
        apply_chat_template_kwargs, per_sample, tokenizer=tokenizer, tools=sample.tools, thinking_key=thinking_key
    )


def _resolve_sft_template_kwargs(
    sample: CanonicalSample,
    *,
    tokenizer,
    apply_chat_template_kwargs: dict | None,
) -> TemplatePatchResult:
    """Merge template kwargs and apply the unique matching model adapter."""
    merged = _merge_per_sample_kwargs(sample, apply_chat_template_kwargs, tokenizer)
    effective_template = merged.get("chat_template") or getattr(tokenizer, "chat_template", None)
    return apply_chat_template_patchers(
        sample,
        effective_template,
        merged,
        patchers=_CHAT_TEMPLATE_PATCHERS,
    )


def supports_text_chat_batching(tokenizer: Any, template_kwargs: dict[str, Any] | None) -> bool:
    template = (template_kwargs or {}).get("chat_template") or getattr(tokenizer, "chat_template", None)
    return (
        not raw_text_concat_enabled()
        and getattr(tokenizer, "is_fast", False)
        and supports_batched_qwen_chat_template(template)
    )


def _log_effective_chat_template(tokenizer: Any, patch_result: TemplatePatchResult) -> None:
    eff = patch_result.template or ""
    preserve = patch_result.kwargs.get("preserve_thinking")
    log_key = (id(tokenizer), hash(eff), repr(preserve))
    if log_key in _TEMPLATE_LOGGED:
        return
    template_hash = hashlib.sha256(eff.encode()).hexdigest()[:16]
    bound = getattr(tokenizer, "chat_template", None) or ""
    if patch_result.patch_name:
        status = "patched" if patch_result.changed else "native"
        source = f"{patch_result.patch_name} ({status})"
    elif patch_result.kwargs.get("chat_template"):
        source = "override (apply_chat_template_kwargs)"
    else:
        source = "tokenizer.chat_template"
    eff_preview = eff[:120].replace("\n", "\\n")
    logger.info(
        f"SFT chat_template source={source} "
        f"sha256={template_hash} "
        f"len={len(eff)} "
        f"matches_bound={eff == bound} "
        f"has_generation_marker={HAS_GENERATION_MARKER(eff)} "
        f"preserve_thinking={preserve!r} "
        f"preview={eff_preview!r}"
    )
    _TEMPLATE_LOGGED.add(log_key)


def render_text_chat_batch(
    samples: list[CanonicalSample],
    *,
    tokenizer: Any,
    apply_chat_template_kwargs: dict[str, Any] | None,
) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
    """Batch native Qwen assistant masks for plain, unfiltered conversations.

    The caller supplies full-round text SFT samples and renders entries with no
    batch result using the ordinary per-sample path.
    """
    rendered: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(samples)
    groups: dict[tuple[tuple[str, Any], ...], list[tuple[int, list[dict[str, Any]]]]] = {}
    for position, sample in enumerate(samples):
        if (
            sample.tools is not None
            or sample.images
            or sample.videos
            or sample.audios
            or any(
                msg.role not in ("system", "user", "assistant")
                or msg.tool_calls
                or (msg.role == "assistant" and not msg.learn)
                for msg in sample.messages
            )
        ):
            continue
        result = _resolve_sft_template_kwargs(
            sample, tokenizer=tokenizer, apply_chat_template_kwargs=apply_chat_template_kwargs
        )
        if (
            result.patch_name != "qwen_history_thinking"
            or not HAS_GENERATION_MARKER(result.template)
            or is_qwen38_chat_template(result.template)
            or result.kwargs.keys() - {"chat_template", "preserve_thinking", "enable_thinking"}
            or not isinstance(result.kwargs.get("enable_thinking"), (bool, type(None)))
        ):
            continue
        _log_effective_chat_template(tokenizer, result)
        messages, kwargs = _prepare_chat_messages(sample, result.kwargs, last_turn_only=False)
        groups.setdefault(tuple(sorted(kwargs.items())), []).append((position, messages))

    for kwargs, group in groups.items():
        if len(group) < 2:
            continue
        try:
            encoded = tokenizer.apply_chat_template(
                [messages for _, messages in group],
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                **_thread_local_chat_template_kwargs(tokenizer, dict(kwargs)),
            )
            ids, masks = encoded["input_ids"], encoded["assistant_masks"]
            lengths = [len(row) for row in ids]
            if len(lengths) != len(group) or [len(row) for row in masks] != lengths:
                raise ValueError("Batched tokenizer returned misaligned input IDs and assistant masks")
            token_rows = [torch.tensor(row, dtype=torch.long) for row in ids]
            mask_rows = [torch.tensor(row, dtype=torch.long) for row in masks]
        except Exception:
            # A tokenizer may support scalar templates only. Retry each row
            # through the scalar path so genuine sample errors still surface.
            logger.debug("Batched SFT tokenization failed; falling back to scalar rendering", exc_info=True)
            continue
        for (position, _), token_row, mask_row in zip(group, token_rows, mask_rows, strict=True):
            rendered[position] = (token_row, mask_row)
    return rendered


def render_with_loss_mask(
    sample: CanonicalSample,
    *,
    tokenizer,
    apply_chat_template_kwargs: dict | None = None,
    last_turn_only: bool = False,
    ignore_empty_think: bool = False,
    mask_reasoning: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a single sample.

    Returns 1D `(input_ids, loss_mask)` int64 tensors.

    ``apply_chat_template_kwargs`` is forwarded to
    ``tokenizer.apply_chat_template`` so callers can pass e.g.
    ``{"chat_template": "<custom jinja>"}`` to override the model's
    native chat template — useful when the native template is designed
    for inference and silently drops content needed for training
    (e.g. DeepSeek-R1 distill templates strip ``<think>...</think>``).

    ``last_turn_only``: when True, only the final learnable round contributes to
    the loss; earlier assistant/function_call turns are masked. Applied to both
    render paths.

    ``ignore_empty_think``: when True, an empty ``<think></think>`` block inside
    an assistant turn is kept entirely out of the loss (not just its opener tag).
    Qwen templates use the per-message fallback even with generation markers,
    because HF assistant masks do not distinguish empty thinking. Other native
    generation templates keep their assistant-mask path and warn if unsupported.

    ``mask_reasoning``: exclude complete leading reasoning blocks, including
    their delimiters, without changing input tokens. Supports ChatML,
    DeepSeek-V4 and Gemma4 templates; intersects native generation masks.

    ``RELAX_SFT_RAW_TEXT_CONCAT=1`` bypasses chat templates for upstream
    raw-text comparison recipes.
    """
    if raw_text_concat_enabled():
        if mask_reasoning:
            raise ValueError("Reasoning masking is unsupported with raw-text concatenation")
        return _render_raw_text_concat(sample, tokenizer=tokenizer)
    if qwen4_chat_encoder(tokenizer) is not None:
        kwargs = _merge_per_sample_kwargs(
            sample, apply_chat_template_kwargs, tokenizer, thinking_key="enable_thinking"
        )
        if kwargs.pop("add_generation_prompt", False):
            raise ValueError("Qwen4 SFT expects complete messages, without a generation prompt")
        last_round = _last_round_learn_indices(sample) if last_turn_only else None
        learn = [
            msg.learn and (last_round is None or i in last_round)
            for i, msg in enumerate(sample.messages)
            if msg.role in _ASSISTANT_MASKED_ROLES
        ]
        ids, mask = encode_qwen4_sft(
            tokenizer,
            qwen4_chat_messages(sample, mask_reasoning=mask_reasoning),
            sample.tools,
            learn,
            kwargs,
            mask_reasoning=mask_reasoning,
            ignore_empty_think=ignore_empty_think,
        )
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)
    if is_kimi_k3_tokenizer(tokenizer):
        if mask_reasoning:
            raise ValueError("Reasoning masking is not implemented for the Kimi K3 encoder")
        request = make_kimi_k3_sft_request(
            sample,
            apply_chat_template_kwargs,
            last_turn_only=last_turn_only,
            ignore_empty_think=ignore_empty_think,
        )
        ids, mask = encode_kimi_k3_sft(tokenizer, request)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)
    patch_result = _resolve_sft_template_kwargs(
        sample,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )
    merged = patch_result.kwargs
    effective_template = patch_result.template
    # Effective template is the override if provided, else the tokenizer's
    # bound template. We must consult the EFFECTIVE template (not the
    # tokenizer's) to pick path 1 vs path 2 — passing a chat_template kwarg
    # that has {% generation %} markers should still take the fast path
    # even if the tokenizer's own bound template lacks them.
    # Log the effective template once per tokenizer instance so users can
    # confirm an apply_chat_template_kwargs override is actually taking
    # effect (sha256 + short prefix; the full template can be 1000s of chars).
    tok_id = id(tokenizer)
    _log_effective_chat_template(tokenizer, patch_result)

    has_generation_marker = HAS_GENERATION_MARKER(effective_template)
    use_empty_think_fallback = ignore_empty_think and patch_result.patch_name == "qwen_history_thinking"
    if has_generation_marker and not use_empty_think_fallback:
        if ignore_empty_think and not mask_reasoning and tok_id not in _EMPTY_THINK_UNSUPPORTED_WARNED:
            logger.warning(
                "--sft-ignore-empty-think is unsupported for this native generation template; "
                "preserving its assistant-mask path."
            )
            _EMPTY_THINK_UNSUPPORTED_WARNED.add(tok_id)
        return _render_with_assistant_mask(
            sample,
            tokenizer=tokenizer,
            apply_chat_template_kwargs=merged,
            normalize_deepseek_reasoning=_EMBEDDED_THINK_INDICES_KEY in merged,
            normalize_qwen38_reasoning=is_qwen38_chat_template(effective_template),
            last_turn_only=last_turn_only,
            effective_template=effective_template,
            mask_reasoning=mask_reasoning,
            ignore_empty_think=ignore_empty_think,
        )

    if has_generation_marker:
        logger.debug("Using per-message SFT loss_mask to exclude empty thinking while preserving input boundaries.")
    elif tok_id not in _FALLBACK_WARNED:
        logger.warning(
            "Tokenizer chat_template does not contain {%% generation %%} tag — "
            "falling back to per-message tokenization for SFT loss_mask. "
            "Mask boundaries may differ slightly from the template-aware path. "
            "(This warning is shown once per tokenizer instance.)"
        )
        _FALLBACK_WARNED.add(tok_id)
    return _render_per_message_fallback(
        sample,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=merged,
        effective_template=effective_template,
        last_turn_only=last_turn_only,
        ignore_empty_think=ignore_empty_think,
        mask_reasoning=mask_reasoning,
    )


def _prepare_sft_chat(
    sample: CanonicalSample,
    *,
    tokenizer: Any,
    apply_chat_template_kwargs: dict | None,
    last_turn_only: bool,
) -> tuple[list[dict[str, Any]], dict]:
    """Prepare SFT history and template options for training or prediction."""
    patch_result = _resolve_sft_template_kwargs(
        sample,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )
    return _prepare_chat_messages(
        sample,
        patch_result.kwargs,
        last_turn_only=last_turn_only,
        normalize_deepseek_reasoning=_EMBEDDED_THINK_INDICES_KEY in patch_result.kwargs,
        normalize_qwen38_reasoning=is_qwen38_chat_template(patch_result.template),
        normalize_mimo_reasoning=_is_mimo_chat_template(patch_result.template),
        normalize_muse_glimmer=_is_muse_glimmer_chat_template(patch_result.template),
    )


def render_to_text(
    sample: CanonicalSample,
    *,
    tokenizer,
    apply_chat_template_kwargs: dict | None = None,
    last_turn_only: bool = False,
) -> str:
    """Render a sample to the chat-template text WITHOUT tokenizing.

    Used by the multimodal path: the text (containing un-expanded
    ``<|image_pad|>`` etc. placeholders) is fed into the HF processor, which
    expands those placeholders to per-image-grid token runs and produces the
    ``input_ids`` the model actually consumes.
    """
    if is_kimi_k3_tokenizer(tokenizer):
        request = make_kimi_k3_sft_request(sample, apply_chat_template_kwargs, last_turn_only=last_turn_only)
        return tokenizer.apply_chat_template(
            request["messages"], tools=request["tools"], tokenize=False, **request["kwargs"]
        )
    messages, template_kwargs = _prepare_sft_chat(
        sample,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
        last_turn_only=last_turn_only,
    )
    return tokenizer.apply_chat_template(
        messages,
        tools=sample.tools,
        tokenize=False,
        **template_kwargs,
    )


def align_glm_sft_media(
    sample: CanonicalSample,
    *,
    tokenizer: Any,
    apply_chat_template_kwargs: dict | None,
    last_turn_only: bool,
    rendered_text: str,
) -> CanonicalSample:
    if not has_reorderable_tool_media(sample):
        return sample
    messages, template_kwargs = _prepare_sft_chat(
        sample,
        tokenizer=tokenizer,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
        last_turn_only=last_turn_only,
    )
    return align_glm_tool_media(
        sample, messages, tokenizer=tokenizer, template_kwargs=template_kwargs, rendered_text=rendered_text
    )
