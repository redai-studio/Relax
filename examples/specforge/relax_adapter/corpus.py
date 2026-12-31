# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Local corpus I/O and format conversion for Relax's canonical SFT builder."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping


SHAREGPT_KEY_MAP = {
    "from": "role",
    "value": "content",
    "human": "user",
    "gpt": "assistant",
    "function_call": "tool_call",
    "observation": "tool_response",
}


DATA_SUFFIXES = {".json", ".jsonl", ".parquet"}


def _raw_rows(path: Path) -> Iterator[tuple[bool, Any]]:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            for row in batch.to_pylist():
                yield False, row
    else:
        with path.open(encoding="utf-8") as handle:
            if path.suffix.lower() == ".json":
                rows = json.load(handle)
                if isinstance(rows, dict):
                    rows = [rows]
                if not isinstance(rows, list):
                    raise ValueError("JSON input must be an object or array of samples")
                for row in rows:
                    yield False, row
            else:
                for line in handle:
                    if line.strip():
                        yield True, line


def iter_rows(
    path: str | Path, limit: int | None = None, on_error: Callable[[int, Exception], None] | None = None
) -> Iterator[tuple[int, dict]]:
    """Read local files in stable order with one source-row limit across
    shards."""
    path = Path(path)
    files = (
        sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in DATA_SUFFIXES)
        if path.is_dir()
        else [path]
    )
    if not files:
        raise ValueError(f"No JSON/JSONL/Parquet dataset files under {path}")
    index = 0
    for file in files:
        if file.suffix.lower() not in DATA_SUFFIXES:
            raise ValueError(f"Input must be a .json, .jsonl or .parquet file: {file}")
        for line_index, (is_jsonl, raw) in enumerate(_raw_rows(file)):
            if limit is not None and index >= limit:
                return
            current = index
            index += 1
            try:
                row = json.loads(raw) if is_jsonl else raw
                if not isinstance(row, dict):
                    raise ValueError("Sample is not a JSON object")
            except (ValueError, TypeError) as error:
                contextual = ValueError(f"Invalid sample {current} ({file}:{line_index + 1}): {error}")
                if on_error is None:
                    raise contextual from error
                on_error(current, contextual)
                continue
            yield current, row
        if limit is not None and index >= limit:
            return


def validate_canonical_row(row: dict) -> None:
    """Check prepare_data's serialized contract without converting or filling
    fields."""
    from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample

    try:
        if not isinstance(row.get("id"), str) or not isinstance(row.get("metadata"), dict):
            raise ValueError("expected string id and metadata object")
        if not isinstance(row.get("messages"), list) or not row["messages"]:
            raise ValueError("expected nonempty messages")
        messages = [CanonicalMessage(**message) for message in row["messages"]]
        if any(type(message.learn) is not bool for message in messages):
            raise ValueError("learn must be a JSON boolean")
        for message in messages:
            content = message.content
            if not (
                isinstance(content, str)
                or isinstance(content, list)
                and all(
                    isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
                    for part in content
                )
            ):
                raise ValueError("capture content must be a string or a list of text parts")
        CanonicalSample(
            **{key: value for key, value in row.items() if key not in {"id", "messages"}}, messages=messages
        )
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"Capture requires canonical data from prepare_data: {error}") from error


def _normalize_refusal_content(raw: dict[str, Any]) -> None:
    """Convert OpenAI assistant refusals to text without dropping other
    content."""
    content = raw.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "refusal":
                if not isinstance(part.get("refusal"), str):
                    raise ValueError("OpenAI refusal content parts must contain refusal text")
                part = {"type": "text", "text": part["refusal"]}
            parts.append(part)
        raw["content"] = content = parts
    refusal = raw.get("refusal")
    if refusal is None:
        return
    if not isinstance(refusal, str):
        raise ValueError("OpenAI refusal must be a string")
    if content is None or content == "" or content == []:
        raw["content"] = refusal
    elif refusal:
        text = content
        if isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            for part in content
        ):
            text = "".join(part["text"] for part in content)
        if text != refusal:
            raise ValueError("OpenAI message has conflicting content and refusal text")


def _normalize_chat_message(message: dict, mask: int | None = None) -> dict:
    """Translate external chat fields before the shared SFT builder runs."""
    raw = dict(message)
    role = raw.get("role")
    if role == "assistant":
        _normalize_refusal_content(raw)
    if role == "function":
        raw["role"] = "tool"
    if raw.get("function_call") is not None:
        if raw.get("tool_calls"):
            raise ValueError("Message has both function_call and tool_calls")
        raw["tool_calls"] = [{"type": "function", "function": raw.pop("function_call")}]

    # Parquet fills missing struct fields with null. Let SFT apply its role default.
    if raw.get("learn") is None:
        raw.pop("learn", None)
    weight = raw.get("weight")
    if weight is not None:
        if type(weight) is not int or weight not in (0, 1) or role not in ("assistant", "function_call", "tool_call"):
            raise ValueError("OpenAI weight must be 0 or 1 on an assistant or function call")
        learn = raw.get("learn") if mask is None else mask
        if learn is not None and bool(learn) != bool(weight):
            raise ValueError("Message has conflicting weight and learn values")
        raw["learn"] = bool(weight)
    return raw


def normalize_row(
    row: Mapping[str, Any],
    input_format: str,
    *,
    row_index: int = 0,
    input_key: str | None = None,
    label_key: str | None = None,
    tool_key: str = "tools",
    id_key: str | None = None,
    metadata_key: str = "metadata",
    system_prompt: str | None = None,
    conversation_key_map: dict[str, str] | None = None,
) -> dict:
    """Use SFT's row builder; serialize its dataclass fields without a new
    schema."""
    from relax.engine.sft.dataset.streaming import apply_conversation_key_map, build_canonical_sample_from_row

    row = dict(row)
    if any(row.get(key) for key in ("images", "videos", "audios")):
        raise ValueError("SpecForge capture does not support multimodal rows (images/videos/audios)")
    if input_format == "alpaca":
        prompt_key = input_key or "instruction"
        label_key = label_key or "output"
        # Alpaca's optional context is part of the prompt, before SFT's
        # ordinary prompt/label conversion. Custom input keys are used verbatim.
        if input_key is None and row.get("input"):
            row[prompt_key] = row[prompt_key] + "\n\n" + row["input"]
        if row.get("history"):
            history = row["history"]
            if not isinstance(history, list) or any(
                not isinstance(turn, (list, tuple))
                or len(turn) != 2
                or any(not isinstance(text, str) for text in turn)
                for turn in history
            ):
                raise ValueError("Alpaca history must be a list of [user, assistant] text pairs")
            messages = []
            for user, assistant in history:
                messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
            messages.extend(
                [
                    {"role": "user", "content": row[prompt_key]},
                    {"role": "assistant", "content": row[label_key]},
                ]
            )
            row[prompt_key], label_key = messages, None
    elif input_format in ("sharegpt", "openai-chat"):
        prompt_key = input_key or ("conversations" if input_format == "sharegpt" else "messages")
        if input_format == "sharegpt":
            conversation_key_map = {**SHAREGPT_KEY_MAP, **(conversation_key_map or {})}
    else:
        raise ValueError(f"Unsupported input format: {input_format}")
    if input_format in ("alpaca", "sharegpt") and system_prompt is None:
        system_prompt = row.get("system")
    if label_key is None and isinstance(row.get(prompt_key), list):
        messages = row[prompt_key]
        if conversation_key_map:
            messages = apply_conversation_key_map(messages, conversation_key_map)
        mask = row.get("message_loss_mask")
        if isinstance(mask, list) and len(mask) == len(messages):
            row[prompt_key] = [_normalize_chat_message(m, bit) for m, bit in zip(messages, mask, strict=True)]
        else:
            row[prompt_key] = [_normalize_chat_message(m) for m in messages]
    sample = build_canonical_sample_from_row(
        row,
        row_index=row_index,
        prompt_key=prompt_key,
        label_key=label_key,
        multimodal_keys=None,
        metadata_key=metadata_key,
        tool_key=tool_key,
        system_prompt=system_prompt,
        require_response=False,
        source_name="specforge",
    )
    result = {key: value for key, value in asdict(sample).items() if value is not None}
    result["messages"] = [
        {key: value for key, value in message.items() if value is not None or key in {"role", "content", "learn"}}
        for message in result["messages"]
    ]
    row_id = (
        row.get(id_key)
        if id_key
        else next((row[key] for key in ("id", "_sample_id") if row.get(key) is not None), row_index)
    )
    return {"id": str(row_index if row_id is None else row_id), **result}
