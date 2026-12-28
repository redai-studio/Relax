# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Muse Glimmer chat-template, media-wrapper, and RL channel helpers.

Kept free of Megatron/model imports so SFT dataset workers, CPU unit tests,
and Ray reward workers can import it without GPU training dependencies.
"""

from __future__ import annotations

import json
import re
from typing import Any


_THINK_OPEN_TAG = "<think>"
_THINK_CLOSE_TAG = "</think>"

_MUSE_CHANNEL_PREFIXES = (
    " to=self<|message|>",
    " to=user<|message|>",
    " to=tool_call<|message|>",
    " to=commentary<|message|>",
    "<|start|>assistant to=",
)
_MUSE_CHANNEL_HEADER_RE = re.compile(r"(?:^|<\|start\|>assistant)\s*to=([^\s<]+)<\|message\|>")


def is_muse_glimmer_chat_template(template: str | None) -> bool:
    if not isinstance(template, str):
        return False
    if "<|start|>assistant to=" in template:
        return True
    return "<atem:function_calls>" in template and "<|im_start|>" not in template


def _split_leading_think(text: str) -> tuple[str | None, str]:
    if not text.startswith(_THINK_OPEN_TAG):
        return None, text
    close_pos = text.find(_THINK_CLOSE_TAG, len(_THINK_OPEN_TAG))
    if close_pos < 0:
        return None, text
    return text[len(_THINK_OPEN_TAG) : close_pos], text[close_pos + len(_THINK_CLOSE_TAG) :]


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


def normalize_muse_glimmer_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
                    extracted_reasoning, rest = _split_leading_think(content.lstrip())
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
                            extracted_reasoning, rest = _split_leading_think(text.lstrip())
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


def muse_glimmer_media_token_wrappers(
    tokenizer: Any, pad_token_ids: frozenset[int]
) -> dict[int, tuple[int, int] | tuple[int, int, bool]]:
    template = getattr(tokenizer, "chat_template", None)
    if not is_muse_glimmer_chat_template(template) or not hasattr(tokenizer, "convert_tokens_to_ids"):
        return {}
    unk_id = getattr(tokenizer, "unk_token_id", None)

    def _valid(tid: Any) -> bool:
        return tid is not None and (unk_id is None or tid != unk_id)

    wrappers: dict[int, tuple[int, int] | tuple[int, int, bool]] = {}
    image_id = tokenizer.convert_tokens_to_ids("<|patch|>")
    img_start = tokenizer.convert_tokens_to_ids("<|image_start|>")
    img_end = tokenizer.convert_tokens_to_ids("<|image_end|>")
    if image_id in pad_token_ids and all(_valid(t) for t in (image_id, img_start, img_end)):
        wrappers[image_id] = (img_start, img_end)

    video_id = tokenizer.convert_tokens_to_ids("<|video|>")
    vid_start = tokenizer.convert_tokens_to_ids("<|vid_start|>")
    vid_end = tokenizer.convert_tokens_to_ids("<|vid_end|>")
    if video_id in pad_token_ids and all(_valid(t) for t in (video_id, vid_start, vid_end)):
        # Muse Glimmer interleaves frame timestamp text between <|vid_start|> and <|vid_end|>.
        wrappers[video_id] = (vid_start, vid_end, True)

    return wrappers


def extract_muse_user_response(response: str) -> str | None:
    """Extract the single user-facing channel for Muse-Glimmer recipient-channel outputs.

    Returns ``None`` for non-Muse responses (leaving standard verification untouched),
    or ``""`` when a Muse-formatted output is missing ``to=user`` or emits multiple
    ``to=user`` channels (which must be rejected with reward 0.0).
    """
    if not response.startswith(_MUSE_CHANNEL_PREFIXES) and _MUSE_CHANNEL_HEADER_RE.match(response) is None:
        return None
    matches = list(_MUSE_CHANNEL_HEADER_RE.finditer(response))
    if not matches:
        return ""
    user_messages: list[str] = []
    for idx, match in enumerate(matches):
        recipient = match.group(1)
        if recipient != "user":
            continue
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(response)
        body = response[body_start:body_end]
        for end_tok in ("<|eot|>", "<|eom|>", "<|end|>"):
            if end_tok in body:
                body = body.split(end_tok, 1)[0]
        user_messages.append(body.strip())
    if len(user_messages) != 1:
        return ""
    return user_messages[0]


def muse_openr1mm_reward_func(args: Any, sample: Any) -> float:
    """Synchronous ``--custom-rm-path`` OpenR1-MM reward adapter for Muse-Glimmer.

    Extracts Muse-Glimmer's single ``to=user`` recipient channel before delegating
    to the unmodified built-in ``get_openr1mm_rule_based_reward``.
    """
    from relax.engine.rewards.openr1mm import get_openr1mm_rule_based_reward

    response = getattr(sample, "response", "") or ""
    label = getattr(sample, "label", "") or ""
    muse_user = extract_muse_user_response(response)
    if muse_user is not None:
        if not muse_user:
            return 0.0
        response = muse_user
    return float(get_openr1mm_rule_based_reward(response, label))


__all__ = [
    "extract_muse_user_response",
    "is_muse_glimmer_chat_template",
    "muse_glimmer_media_token_wrappers",
    "muse_openr1mm_reward_func",
    "normalize_muse_glimmer_messages",
]
