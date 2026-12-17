# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Model renderers for capture; supervision is tracked before tokenization."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample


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
    encoded = tokenizer(rendered.text, add_special_tokens=False, return_offsets_mapping=True)
    return list(encoded["input_ids"]), project_loss_spans(rendered.loss_spans, encoded["offset_mapping"])


def _check_supervision(messages: list[dict]) -> None:
    for message in messages:
        learn = message.get("learn", message["role"] == "assistant")
        if not isinstance(learn, bool):
            raise ValueError("learn must be a JSON boolean")
        if learn and message["role"] != "assistant":
            raise ValueError(
                "capture supports learn=true on assistant messages only; other roles must use learn=false"
            )


def _prepare_capture_row(row: dict) -> dict:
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


class DeepSeekV4Encoder:
    """Trace reference render_message on the complete preprocessed
    conversation.

    Assistant fragments contain reasoning, answer, calls and EOS. The preceding
    user fragment owns the assistant header and thinking scaffold, which are
    not prediction targets. No substring search or unstable prefix differencing
    is used.
    """

    def __init__(
        self,
        encoding_path: str,
        *,
        thinking_mode: str = "thinking",
        drop_thinking: bool = False,
        reasoning_effort: str = "low",
    ) -> None:
        path = Path(encoding_path)
        spec = importlib.util.spec_from_file_location("_specforge_dsv4_encoding", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load DSv4 encoder: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in (
            "encode_messages",
            "render_message",
            "merge_tool_messages",
            "sort_tool_results_by_call_order",
            "_drop_thinking_messages",
            "bos_token",
        ):
            if not hasattr(module, name):
                raise ValueError(f"DSv4 encoder lacks required API {name}: {path}")
        if thinking_mode not in ("chat", "thinking") or reasoning_effort not in ("low", "high", "max"):
            raise ValueError("Invalid DSv4 thinking mode or reasoning effort")
        self.module = module
        self.thinking_mode = thinking_mode
        self.drop_thinking = drop_thinking
        self.reasoning_effort = reasoning_effort
        self.identity = {
            "renderer": "deepseek-v4-encoding",
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "thinking_mode": thinking_mode,
            "drop_thinking": drop_thinking,
            "reasoning_effort": reasoning_effort,
        }

    def prepare_messages(self, row: dict) -> list[dict]:
        row = _prepare_capture_row(row)
        messages = row["messages"]
        if not messages or messages[0]["role"] not in ("system", "user", "developer"):
            raise ValueError("A training conversation must start with system, user or developer")
        for index, message in enumerate(messages):
            message["_capture_source_index"] = index
            message["learn"] = message.get("learn", message["role"] == "assistant")
            if message.get("task") is not None or message.get("wo_eos"):
                raise ValueError("Task prompts and unfinished wo_eos assistant turns are not supported for capture")
            if message["role"] == "assistant":
                content = message["content"]
                if content.startswith("<think>") and "</think>" in content:
                    reasoning, answer = content[len("<think>") :].split("</think>", 1)
                    if message.get("reasoning_content") not in (None, reasoning):
                        raise ValueError("Conflicting inline and structured reasoning_content")
                    message["reasoning_content"], message["content"] = reasoning, answer
                if message.get("reasoning_content") and message["learn"] and self.thinking_mode == "chat":
                    raise ValueError("chat mode would discard supervised reasoning; use thinking mode")
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    parsed = json.loads(arguments)
                else:
                    parsed = arguments
                if not isinstance(parsed, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                # The reference calls json.loads; passing a dict changes DSML semantics.
                function["arguments"] = (
                    arguments if isinstance(arguments, str) else json.dumps(parsed, ensure_ascii=False)
                )
        tools = row.get("tools") or []
        if tools:
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": "", "learn": False})
            existing = messages[0].get("tools")
            if existing and existing != tools:
                raise ValueError("Conflicting top-level and system-message tools")
            messages[0]["tools"] = copy.deepcopy(tools)
        return messages

    def render(self, row: dict) -> RenderedSample:
        messages = self.prepare_messages(row)
        encoder = self.module
        processed = encoder.sort_tool_results_by_call_order(encoder.merge_tool_messages(messages))
        drop = self.drop_thinking and not any(message.get("tools") for message in processed)
        if self.thinking_mode == "thinking" and drop:
            original = {message.get("_capture_source_index"): message for message in processed}
            processed = encoder._drop_thinking_messages(processed)
            for message in processed:
                source = original.get(message.get("_capture_source_index"), {})
                if message.get("learn") and source.get("reasoning_content") != message.get("reasoning_content"):
                    raise ValueError("drop_thinking would remove supervised historical reasoning")
        chunks = [encoder.bos_token]
        position = len(chunks[0])
        spans = []
        for index, message in enumerate(processed):
            fragment = encoder.render_message(
                index,
                processed,
                thinking_mode=self.thinking_mode,
                drop_thinking=drop,
                reasoning_effort=self.reasoning_effort,
            )
            if message["role"] == "assistant" and message.get("learn", True):
                spans.append((position, position + len(fragment)))
            chunks.append(fragment)
            position += len(fragment)
        text = "".join(chunks)
        reference = encoder.encode_messages(
            copy.deepcopy(messages),
            thinking_mode=self.thinking_mode,
            drop_thinking=self.drop_thinking,
            add_default_bos_token=True,
            reasoning_effort=self.reasoning_effort,
        )
        if text != reference:
            raise ValueError(
                "DSv4 traced rendering differs from reference encode_messages; encoder version unsupported"
            )
        return RenderedSample(text, merge_spans(spans))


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

    def _prepare_sample(self, row: dict) -> CanonicalSample:
        row = _prepare_capture_row(row)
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

    def render_prompt(self, row: dict) -> str:
        from relax.engine.sft.dataset.chat_template import render_to_text

        return render_to_text(
            self._prepare_sample(row),
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs={**self.template_kwargs, "add_generation_prompt": True},
        )

    def render(self, row: dict) -> RenderedSample:
        from relax.engine.sft.dataset.chat_template import HAS_GENERATION_MARKER, render_to_text, render_with_loss_mask

        sample = self._prepare_sample(row)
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
        if HAS_GENERATION_MARKER(effective):
            from examples.specforge.data.jinja_supervision import generation_spans
            from relax.engine.sft.dataset.chat_template import (
                _EMBEDDED_THINK_INDICES_KEY,
                _prepare_chat_messages,
                _resolve_sft_template_kwargs,
            )

            patch = _resolve_sft_template_kwargs(
                sample, tokenizer=self.tokenizer, apply_chat_template_kwargs=self.template_kwargs
            )
            messages, kwargs = _prepare_chat_messages(
                sample,
                patch.kwargs,
                last_turn_only=False,
                normalize_deepseek_reasoning=_EMBEDDED_THINK_INDICES_KEY in patch.kwargs,
            )
            spans = generation_spans(
                template=patch.template,
                reference=text,
                messages=messages,
                learns=[message.learn for message in sample.messages],
                tools=sample.tools,
                template_kwargs=kwargs,
                tokenizer=self.tokenizer,
            )
            return RenderedSample(text, merge_spans(spans))
        ids, mask = render_with_loss_mask(
            sample, tokenizer=self.tokenizer, apply_chat_template_kwargs=self.template_kwargs
        )
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded["input_ids"]) != ids.tolist():
            raise ValueError("Jinja text and loss-mask tokenization disagree")
        return RenderedSample(
            text, merge_spans([offset for offset, learn in zip(encoded["offset_mapping"], mask.tolist()) if learn])
        )
