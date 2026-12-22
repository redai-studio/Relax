# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared text preparation, tokenizer identity and supervision for capture."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from examples.specforge.data.io import fingerprint
from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample
from relax.utils.data.kimi_k3 import is_kimi_k3_tokenizer


def tokenizer_digest(tokenizer: Any, model_path: str) -> str:
    if is_kimi_k3_tokenizer(tokenizer):
        from relax.utils.replay.bundle import sha256_file

        root = Path(model_path)
        files = ["tokenization_kimi.py", "encoding_k3.py", "tokenizer_config.json", "tiktoken.model"]
        if (root / "added_tokens.json").is_file():
            files.append("added_tokens.json")
        return fingerprint({name: sha256_file(root / name) for name in files})
    return hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()


@dataclass
class RenderedSample:
    text: str
    loss_spans: list[list[int]]


def merge_spans(spans: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, end in spans:
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def project_loss_spans(spans: list, offsets: list) -> list[int]:
    mask = [0] * len(offsets)
    cursor = 0
    for index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        while cursor < len(spans) and spans[cursor][1] <= start:
            cursor += 1
        if cursor == len(spans):
            break
        if spans[cursor][0] < end:
            mask[index] = 1
    return mask


def tokenize_rendered(rendered: RenderedSample, tokenizer: Any) -> tuple[list[int], list[int]]:
    encoded = tokenizer(rendered.text, add_special_tokens=False, return_offsets_mapping=True)
    return tokens_with_loss_mask(rendered, encoded["input_ids"], encoded["offset_mapping"])


def tokens_with_loss_mask(rendered: RenderedSample, ids: list[int], offsets: list) -> tuple[list[int], list[int]]:
    if len(ids) != len(offsets):
        raise ValueError("tokenizer returned different numbers of token IDs and offsets")
    previous = 0
    for span in rendered.loss_spans:
        if (
            not isinstance(span, (list, tuple))
            or len(span) != 2
            or any(type(value) is not int for value in span)
            or not previous <= span[0] < span[1] <= len(rendered.text)
        ):
            raise ValueError("loss_spans must be sorted non-overlapping character intervals within text")
        previous = span[1]
    return list(ids), project_loss_spans(rendered.loss_spans, offsets)


def _check_supervision(messages: list[dict]) -> None:
    for message in messages:
        learn = message.get("learn", message["role"] == "assistant")
        if not isinstance(learn, bool):
            raise ValueError("learn must be a JSON boolean")
        if learn and message["role"] != "assistant":
            raise ValueError(
                "capture supports learn=true on assistant messages only; other roles must use learn=false"
            )


def prepare_capture_row(row: dict) -> dict:
    """Adapt canonical data on a copy at the text-model boundary."""
    row = copy.deepcopy(row)
    messages = row["messages"]
    for message in messages:
        # Relax also uses function_call as an assistant-like text role; unlike
        # tool_call, its content is not necessarily a JSON function invocation.
        if message["role"] == "function_call":
            message["role"] = "assistant"
        content = message["content"]
        if isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            for part in content
        ):
            content = "".join(part["text"] for part in content)
        if not isinstance(content, str):
            raise ValueError("Capture requires text content; multimodal content is not supported")
        message["content"] = content
    _check_supervision(messages)
    for container in [row, *messages]:
        if container.get("tools"):
            container["tools"] = [
                {"type": "function", "function": tool} if "type" not in tool and "name" in tool else tool
                for tool in container["tools"]
            ]
    # DSv4 consumes results positionally. Only reorder when actual IDs provide
    # an unambiguous order; Relax's ID-less tool dialogue keeps its input order.
    calls = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if message["role"] == "tool":
            end = index
            while end < len(messages) and messages[end]["role"] == "tool":
                end += 1
            results = messages[index:end]
            call_ids = [call.get("id") for call in calls]
            result_ids = [result.get("tool_call_id") for result in results]
            if any(call_ids) or any(result_ids):
                if (
                    not all(call_ids)
                    or len(set(call_ids)) != len(call_ids)
                    or any(call_id not in call_ids for call_id in result_ids)
                ):
                    raise ValueError("Cannot order tool results with incomplete or unknown call IDs")
                order = {call_id: position for position, call_id in enumerate(call_ids)}
                messages[index:end] = sorted(results, key=lambda result: order[result["tool_call_id"]])
            calls = []
            index = end
        else:
            if message["role"] != "assistant":
                calls = []
            calls.extend(message.get("tool_calls") or [])
            index += 1
    return row


def prepare_chat_sample(row: dict) -> CanonicalSample:
    row = prepare_capture_row(row)
    # HF passes tool schemas to Jinja as a top-level variable. Canonical
    # rows also allow them on system messages; keep both forms equivalent.
    for message in row["messages"]:
        if message["role"] == "system" and message.get("tools"):
            if row.get("tools") is not None and row["tools"] != message["tools"]:
                raise ValueError("Conflicting top-level and system-message tool schemas")
            row["tools"] = message["tools"]
        for call in message.get("tool_calls") or []:
            function = call["function"]
            # HF templates consume argument objects, unlike the DSv4 encoder.
            if isinstance(function.get("arguments"), str):
                function["arguments"] = json.loads(function["arguments"])
    return CanonicalSample(
        messages=[CanonicalMessage(**message) for message in row["messages"]],
        metadata=row["metadata"],
        tools=row.get("tools"),
    )


class HFJinjaRenderer:
    def __init__(self, tokenizer: Any, template_kwargs: dict | None = None) -> None:
        if not getattr(tokenizer, "chat_template", None):
            raise ValueError("Model tokenizer has no chat_template; supply its Jinja or select deepseek-v4-encoding")
        self.tokenizer = tokenizer
        self.template_kwargs = template_kwargs or {}
        self.identity = {
            "renderer": "hf-jinja",
            "template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
            "template_kwargs": self.template_kwargs,
        }

    def render_prompt(self, row: dict) -> str:
        from relax.engine.sft.dataset.chat_template import render_to_text

        return render_to_text(
            prepare_chat_sample(row),
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs={**self.template_kwargs, "add_generation_prompt": True},
        )

    def render(self, row: dict) -> RenderedSample:
        from relax.engine.sft.dataset.chat_template import HAS_GENERATION_MARKER, render_to_text, render_with_loss_mask

        sample = prepare_chat_sample(row)
        # Without generation spans the SFT fallback recognizes textual role
        # delimiters. Literal delimiters in source data must not become labels.
        effective = (
            sample.metadata.get("apply_chat_template_kwargs", {}).get("chat_template")
            or self.template_kwargs.get("chat_template")
            or self.tokenizer.chat_template
        )
        if not HAS_GENERATION_MARKER(effective):
            controls = set(getattr(self.tokenizer, "all_special_tokens", [])) - {"<think>", "</think>"}
            # Role headers need not be registered as tokenizer special tokens.
            controls.update(
                token
                for token in (
                    "<｜User｜>",
                    "<｜Assistant｜>",
                    "<｜end▁of▁sentence｜>",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<tool_response>",
                    "</tool_response>",
                    "<|turn>",
                    "<turn|>",
                )
                if token in str(effective)
            )
            source_text = json.dumps(
                {"messages": [asdict(message) for message in sample.messages], "tools": sample.tools},
                ensure_ascii=False,
            )
            for token in controls:
                if token and token in source_text:
                    raise ValueError(
                        f"Literal control token {token!r} is unsafe for the Jinja fallback loss mask; "
                        "use deepseek-v4-encoding for DSv4 or a template with generation spans"
                    )
        text = render_to_text(sample, tokenizer=self.tokenizer, apply_chat_template_kwargs=self.template_kwargs)
        # Reuse SFT's effective template and native HF generation mask or its
        # message-aware fallback. Regen intersects this mask with the sampled suffix.
        ids, mask = render_with_loss_mask(
            sample, tokenizer=self.tokenizer, apply_chat_template_kwargs=self.template_kwargs
        )
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded["input_ids"]) != ids.tolist():
            raise ValueError("Jinja text and loss-mask tokenization disagree")
        return RenderedSample(
            text, merge_spans([offset for offset, learn in zip(encoded["offset_mapping"], mask.tolist()) if learn])
        )
