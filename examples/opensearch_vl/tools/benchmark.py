# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared multimodal HTTP client and hashes for benchmark tools."""

import base64
import hashlib
import html
import io
import json
import re
from functools import lru_cache
from pathlib import Path

from common import extract_calls, normalized_text


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def question_hash(question: str) -> str:
    return sha256(normalized_text(question.replace("<image>", "")).encode())


def image_hash(payload: bytes) -> str:
    from PIL import Image

    with Image.open(io.BytesIO(payload)) as source:
        image = source.convert("RGB")
        return sha256(str(image.size).encode() + image.tobytes())


def _is_muse_processor(processor) -> bool:
    return type(processor).__name__ == "MuseGlimmerProcessor"


def _muse_extract_system_tools(processor, system_instruction: str | None) -> tuple[str | None, list[dict] | None]:
    if not _is_muse_processor(processor) or not isinstance(system_instruction, str):
        return system_instruction, None
    match = re.search(r"<tools>\s*(.*?)\s*</tools>", system_instruction, re.DOTALL)
    if not match:
        return system_instruction, None
    tools = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, list):
            tools.extend(obj)
        elif isinstance(obj, dict):
            tools.append(obj)
    if not tools:
        return system_instruction, None
    cleaned = re.sub(r"<tools>.*?</tools>\s*", "", system_instruction, flags=re.DOTALL)
    cleaned = re.sub(r"Call it as <tool_call>.*?</tool_call>\.\s*", "", cleaned, flags=re.DOTALL)
    return cleaned.strip(), tools


_MUSE_CHANNEL_HEADER_PREFIX = r"(?:(?:<\|start\|>assistant\s+|^\s*)to=[^<\n]+<\|message\|>\s*)"
_MUSE_CTRL_END_RE = r"(?:\s*(?:<\|eom\|>|<\|eot\|>|<\|end\|>))*"
_MUSE_ATEM_FC_BLOCK_RE = re.compile(
    rf"{_MUSE_CHANNEL_HEADER_PREFIX}?<atem:function_calls>.*?</atem:function_calls>{_MUSE_CTRL_END_RE}",
    re.DOTALL,
)
_MUSE_ATEM_INVOKE_BLOCK_RE = re.compile(
    rf"{_MUSE_CHANNEL_HEADER_PREFIX}?<atem:invoke\b.*?</atem:invoke>{_MUSE_CTRL_END_RE}",
    re.DOTALL,
)
_MUSE_TO_TOOL_CALL_BLOCK_RE = re.compile(
    r"(?:<\|start\|>assistant\s+|^\s*)to=tool_call<\|message\|>\s*\{.*?\}"
    r"(?=\s*(?:<\|end\|>|<\|eot\|>|<\|eom\|>|<\|start\|>|$))",
    re.DOTALL,
)
_MUSE_CHANNEL_TAG_RE = re.compile(_MUSE_CHANNEL_HEADER_PREFIX)
_MUSE_CONTROL_TOKEN_RE = re.compile(r"(?:<\|eom\|>|<\|eot\|>|<\|end\|>)")
_MUSE_RAW_CHANNEL_SPLIT_RE = re.compile(r"(?:^|<\|start\|>assistant)\s*to=([^\s<]+)<\|message\|>")


def _split_muse_raw_channels(raw_text: str) -> tuple[str | None, str]:
    """Split raw Muse channel output into ``(self_reasoning, visible_text)``.

    Keeps ``to=self`` out of final answer text (converted to reasoning), preserves
    ``to=tool_call`` and named tool channels containing ATEM/tool blocks for
    ``common.extract_calls``, and exposes only ``to=user`` as answer text.
    Returns ``(None, raw_text)`` if no raw channel markers exist.
    """
    matches = list(_MUSE_RAW_CHANNEL_SPLIT_RE.finditer(raw_text))
    if not matches:
        return None, raw_text

    reasoning_parts: list[str] = []
    visible_parts: list[str] = []
    for idx, match in enumerate(matches):
        channel = match.group(1)
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        body = _MUSE_CONTROL_TOKEN_RE.sub("", raw_text[body_start:body_end]).strip()
        if not body:
            continue
        has_tool_markup = "<atem:function_calls>" in body or "<atem:invoke" in body or "<tool_call>" in body
        if channel == "self":
            reasoning_parts.append(body)
        elif channel == "user":
            visible_parts.append(body)
        elif channel == "tool_call":
            if has_tool_markup:
                visible_parts.append(body)
            else:
                visible_parts.append(f"<|start|>assistant to=tool_call<|message|>{body}<|eom|>")
        elif channel != "commentary" and has_tool_markup:
            visible_parts.append(body)
    reasoning = "\n".join(reasoning_parts) if reasoning_parts else None
    visible = "\n".join(visible_parts)
    return reasoning, visible


def _format_atem_tool_calls(tool_calls) -> str:
    """Serialize structured OpenAI ``tool_calls`` into Muse ATEM XML blocks."""
    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
        if fn is None:
            continue
        name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        raw_args = fn.get("arguments", {}) if isinstance(fn, dict) else getattr(fn, "arguments", {})
        if not isinstance(name, str) or not name:
            continue
        if isinstance(raw_args, str):
            args = json.loads(raw_args) if raw_args.strip() else {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            raise ValueError(f"Unsupported structured tool_call arguments type: {type(raw_args).__name__}")
        if not isinstance(args, dict):
            raise ValueError("Structured tool_call arguments must decode to a JSON object")
        lines = [f'<atem:function_calls>\n<atem:invoke name="{html.escape(name, quote=True)}">']
        for key, value in args.items():
            rendered = json.dumps(value, ensure_ascii=False)
            lines.append(
                f'<atem:parameter name="{html.escape(str(key), quote=True)}">'
                f"{html.escape(rendered, quote=False)}</atem:parameter>"
            )
        lines.append("</atem:invoke>\n</atem:function_calls>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _muse_parse_assistant_history(text: str, call_counter: list[int]) -> tuple[dict, dict, list[tuple[str, str]]]:
    """Convert flat ``<think>...</think>...`` assistant text back into structured
    Muse HF + OpenAI chat messages."""
    reasoning = None
    body = text
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        close_pos = stripped.find("</think>", len("<think>"))
        if close_pos >= 0:
            reasoning = stripped[len("<think>") : close_pos]
            body = stripped[close_pos + len("</think>") :]

    parsed_calls: list[dict] = []
    try:
        parsed_calls = extract_calls(body)
    except (ValueError, TypeError):
        parsed_calls = []
    if parsed_calls:
        body = _MUSE_ATEM_FC_BLOCK_RE.sub("", body)
        body = _MUSE_ATEM_INVOKE_BLOCK_RE.sub("", body)
        body = _MUSE_TO_TOOL_CALL_BLOCK_RE.sub("", body)
        body = re.sub(r"<tool_call>.*?</tool_call>", "", body, flags=re.DOTALL)
    body = _MUSE_CHANNEL_TAG_RE.sub("", body)
    body = _MUSE_CONTROL_TOKEN_RE.sub("", body).strip()

    hf_msg: dict = {"role": "assistant", "content": body}
    api_msg: dict = {"role": "assistant", "content": body}
    if reasoning:
        hf_msg["reasoning_content"] = reasoning
        api_msg["reasoning_content"] = reasoning

    pending: list[tuple[str, str]] = []
    if parsed_calls:
        hf_calls = []
        api_calls = []
        for call in parsed_calls:
            call_counter[0] += 1
            call_id = f"call_{call_counter[0]}"
            name = call["name"]
            args = call["arguments"]
            hf_calls.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": args}})
            api_calls.append(
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            )
            pending.append((call_id, name))
        hf_msg["tool_calls"] = hf_calls
        api_msg["tool_calls"] = api_calls
    return hf_msg, api_msg, pending


def _strip_tool_response_tags(parts: list[dict]) -> list[dict] | None:
    """If ``parts`` represent a ``<tool_response>...</tool_response>`` observation,
    return a shallow copy with the outer wrapper tags removed; otherwise ``None``."""
    text_indices = [idx for idx, part in enumerate(parts) if part.get("type") == "text"]
    if not text_indices:
        return None
    first_idx, last_idx = text_indices[0], text_indices[-1]
    first_text = parts[first_idx].get("text", "")
    last_text = parts[last_idx].get("text", "")
    if not first_text.lstrip().startswith("<tool_response>") or not last_text.rstrip().endswith("</tool_response>"):
        return None
    cleaned = [dict(part) for part in parts]
    cleaned[first_idx]["text"] = re.sub(r"^\s*<tool_response>", "", cleaned[first_idx]["text"], count=1)
    cleaned[last_idx]["text"] = re.sub(r"</tool_response>\s*$", "", cleaned[last_idx]["text"], count=1)
    return [part for part in cleaned if part.get("type") != "text" or part.get("text")]


def inference_chat_kwargs(processor) -> dict[str, bool]:
    template = processor.chat_template
    if _is_muse_processor(processor) or type(processor).__name__ == "HYV4FlashProcessor":
        return {}
    if type(processor).__name__ == "Qwen3VLProcessor" and isinstance(template, str):
        if not any(marker in template for marker in ("<think>", "enable_thinking", "reasoning_content")):
            return {}
    return {"enable_thinking": True, "preserve_thinking": True}


def preserve_history_template(processor) -> str:
    if type(processor).__name__ == "HYV4FlashProcessor":
        # Use the identical original HY4 base template on both sides.
        template = processor.chat_template.replace(
            "set no_user_assistant_token = false", "set no_user_assistant_token = true"
        )
        if "set no_user_assistant_token = true" not in template:
            raise ValueError("HY4 evaluation requires the base chat template")
        processor.chat_template = processor.tokenizer.chat_template = template
        return template
    if not inference_chat_kwargs(processor):
        return processor.chat_template
    from relax.engine.sft.dataset.qwen_chat_template_patch import try_patch_qwen_chat_template
    from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample

    sample = CanonicalSample(
        messages=[CanonicalMessage(role="assistant", content="", learn=False)],
        metadata={"source_dataset": "benchmark", "row_index": 0},
    )
    patched = try_patch_qwen_chat_template(sample, processor.chat_template, {"preserve_thinking": True})
    if patched is None:
        raise ValueError("Expected a supported Qwen history template")
    processor.chat_template = patched.template
    processor.tokenizer.chat_template = patched.template
    return patched.template


class HTTPRunner:
    def __init__(self, processor_path: Path, client, model: str) -> None:
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
        self.template_sha256 = sha256(preserve_history_template(self.processor).encode())
        self.chat_template_kwargs = inference_chat_kwargs(self.processor)
        self.client, self.model = client, model
        self.requests: list[dict] = []
        self.error: str | None = None
        self.last_response: str | None = None

    def infer(self, contents, system_instruction=None, cfg=None) -> dict:
        from PIL import Image

        is_muse = _is_muse_processor(self.processor)
        eff_sys, muse_tools = _muse_extract_system_tools(self.processor, system_instruction)
        hf_messages: list[dict] = [{"role": "system", "content": eff_sys}]
        messages: list[dict] = [{"role": "system", "content": eff_sys}]
        call_counter = [0]
        pending_tools: list[tuple[str, str]] = []

        for item in contents:
            role = "assistant" if item["role"] == "model" else "user"
            if is_muse and role == "assistant":
                raw_text = "".join(part.get("text", "") for part in item.get("parts", []) if "text" in part)
                hf_msg, api_msg, pending_tools = _muse_parse_assistant_history(raw_text, call_counter)
                hf_messages.append(hf_msg)
                messages.append(api_msg)
                continue

            parts, hf_parts = [], []
            for part in item.get("parts", []):
                if "text" in part:
                    parts.append({"type": "text", "text": part["text"]})
                    hf_parts.append(parts[-1])
                else:
                    if "inline_data" in part:
                        encoded = part["inline_data"]["data"]
                        payload = base64.b64decode(encoded.split("base64,", 1)[-1], validate=True)
                    elif "image_url" in part:
                        payload = url_image_bytes(part["image_url"]["url"])
                    else:
                        raise ValueError("Unsupported model-visible content part")
                    with Image.open(io.BytesIO(payload)) as image:
                        mime = Image.MIME[image.format]
                        hf_parts.append({"type": "image", "image": image.convert("RGB")})
                    encoded = base64.b64encode(payload).decode()
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})

            if is_muse and pending_tools:
                stripped_api = _strip_tool_response_tags(parts)
                stripped_hf = _strip_tool_response_tags(hf_parts)
                if stripped_api is not None and stripped_hf is not None:
                    call_id, tool_name = pending_tools.pop(0)
                    hf_messages.append(
                        {"role": "tool", "name": tool_name, "tool_call_id": call_id, "content": stripped_hf}
                    )
                    messages.append(
                        {"role": "tool", "name": tool_name, "tool_call_id": call_id, "content": stripped_api}
                    )
                    continue
                pending_tools.clear()

            hf_messages.append({"role": role, "content": hf_parts})
            messages.append({"role": role, "content": parts})

        tpl_extra = {"tools": muse_tools} if muse_tools else {}
        inputs = self.processor.apply_chat_template(
            hf_messages,
            tokenize=True,
            **tpl_extra,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **self.chat_template_kwargs,
        )
        tokens = int(inputs["input_ids"].shape[-1])
        # Reserve one terminal token; SGLang rejects a request at the exact context boundary.
        remaining = 32768 - tokens - 1
        if remaining <= 0:
            self.error = "context_limit"
            raise ValueError("Complete history exceeds the 32K context budget; no history was truncated")
        req_extra = {"tools": muse_tools} if muse_tools else {}
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            **req_extra,
            temperature=0,
            max_tokens=remaining,
            extra_body={"chat_template_kwargs": self.chat_template_kwargs},
        )
        if response.usage is not None and response.usage.prompt_tokens != tokens:
            self.error = "token_budget_mismatch"
            raise ValueError(
                "Local and server prompt token counts differ; verify the shared template and image processing"
            )
        choice = response.choices[0]
        raw_content = choice.message.content or ""
        raw_tool_calls = getattr(choice.message, "tool_calls", None) or []
        reasoning = getattr(choice.message, "reasoning_content", None)
        if is_muse:
            channel_reasoning, text = _split_muse_raw_channels(raw_content)
            if not reasoning and channel_reasoning:
                reasoning = channel_reasoning
        else:
            text = raw_content

        def _assemble_text(body: str) -> str:
            return f"<think>{reasoning}</think>{body}" if reasoning else body

        self.last_response = _assemble_text(text)
        self.requests.append(
            {
                "input_tokens": tokens,
                "max_tokens": remaining,
                "finish_reason": choice.finish_reason,
                "usage": response.usage.model_dump() if response.usage else None,
            }
        )
        if choice.finish_reason == "length":
            self.error = "context_limit"
            raise ValueError("Generation exhausted the 32K context budget")
        if choice.finish_reason not in ("stop", "tool_calls") or (
            choice.finish_reason == "tool_calls" and not raw_tool_calls
        ):
            self.error = "server_finish_error"
            raise ValueError(f"Model server ended the response with finish_reason={choice.finish_reason!r}")
        if raw_tool_calls:
            try:
                formatted_calls = _format_atem_tool_calls(raw_tool_calls)
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                self.error = "invalid_tool_call"
                raise ValueError(f"Malformed structured tool_calls payload: {exc}") from exc
            if formatted_calls:
                text = f"{text}\n{formatted_calls}" if text else formatted_calls
        text = _assemble_text(text)
        self.last_response = text
        return {
            "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
            "modelVersion": response.model,
            "usageMetadata": response.usage.model_dump() if response.usage else {},
        }


@lru_cache(maxsize=128)
def url_image_bytes(url: str) -> bytes:
    import requests

    if url.startswith("data:"):
        return base64.b64decode(url.split("base64,", 1)[1], validate=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


if __name__ == "__main__":
    raise SystemExit("Run vstar_benchmark.py to evaluate V*Bench.")
