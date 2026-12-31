# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Streaming SFT dataset over the shared Relax prompt-data format."""

import asyncio
import json
import pickle
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property, partial
from multiprocessing.sharedctypes import RawArray
from numbers import Integral
from pathlib import Path
from types import NotImplementedType
from typing import Any

import torch

from relax.engine.sft.dataset.chat_template import (
    _merge_per_sample_kwargs,
    align_glm_sft_media,
    qwen4_chat_messages,
    render_for_training,
    render_text_chat_batch,
    render_text_with_postprocessor,
    render_to_text,
    supports_text_chat_batching,
)
from relax.engine.sft.dataset.chat_template_patch import TemplatePostprocessor
from relax.engine.sft.dataset.completion_stop import SFTCompletionStop
from relax.engine.sft.dataset.cpt import build_cpt_sample, mask_cpt_media_tokens, render_cpt, truncate_qwen3_5_cpt
from relax.engine.sft.dataset.glm_chat_template_patch import is_glm_chat_template
from relax.engine.sft.dataset.image_transport import ImageReferenceTransport
from relax.engine.sft.dataset.multimodal import (
    has_multimodal_content,
    preprocess_multimodal,
    preprocess_multimodal_async,
    run_in_processor_pool,
    take_preprocess_stats,
)
from relax.engine.sft.dataset.oversize import keep_within_sequence_limit
from relax.engine.sft.dataset.raw_text import raw_text_concat_enabled
from relax.engine.sft.dataset.sample import CanonicalMessage, CanonicalSample
from relax.utils.data.data_utils import (
    build_messages,
    collect_message_multimodal_data,
    count_message_multimodal_items,
    resolve_path_plan,
)
from relax.utils.data.image_refs import SFT_BUNDLE_IMAGE_STRATEGY, SFT_IMAGE_REFS_FIELD
from relax.utils.data.kimi_k3 import (
    KIMI_K3_SFT_LOSS_MASK,
    KIMI_K3_SFT_REQUEST,
    is_kimi_k3_tokenizer,
    make_kimi_k3_sft_request,
)
from relax.utils.data.minimax import minimax_image_token_wrappers
from relax.utils.data.muse_glimmer import muse_glimmer_media_token_wrappers
from relax.utils.data.packed_length_rounds import sealed_assignments
from relax.utils.data.packing_consumer import ConsumptionPlan
from relax.utils.data.qwen4 import qwen4_chat_encoder
from relax.utils.data.streaming_dataset import (
    CompositeStreamingReader,
    IndexManager,
    PrefetchBuffer,
    StreamingReader,
    read_jsonl_at,
)
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.training.metadata_metrics import METADATA_GROUP_FIELD, build_metadata_group_encoder
from relax.utils.types import MultimodalTypes


logger = get_logger(__name__)

_LEARN_ROLES = {"assistant", "function_call"}

# One-shot marker so the ms-swift `loss` notice is logged once per process, not per row.
_LOSS_FIELD_SEEN = False


def _resolve_learn_flag(raw: dict, role: str) -> bool:
    """Decide whether a message contributes to the SFT loss.

    Precedence:
      1. ``learn`` — Relax's native flag, wins when present.
      2. ``loss``  — ms-swift's per-message flag, another spelling of the same
         idea (``{"role": "assistant", "loss": false}`` means "render this turn but
         do not train on it"). ms-swift honours it in
         ``LossScale.__call__``/``_inner_call``, where a falsy ``loss`` short-circuits
         to weight 0.0 ahead of any base-strategy decision.
      3. ``step_loss_mask == 0`` — exclude original Slime trajectory turns.
      4. Role default. A nonzero step mask does not make user/tool turns learnable.

    Ignoring ``loss`` silently trains on turns the dataset explicitly excluded.
    """
    # Arrow fills missing fields with nulls, including fields renamed by conversation_key_map.
    if raw.get("learn") is not None:
        return bool(raw["learn"])
    if raw.get("loss") is not None:
        global _LOSS_FIELD_SEEN
        if not _LOSS_FIELD_SEEN:
            _LOSS_FIELD_SEEN = True
            logger.info(
                "SFT data carries per-message 'loss' flags (ms-swift convention); "
                "honouring them with the same meaning as 'learn'. Messages with loss=false are "
                "rendered into the context but excluded from the loss."
            )
        return bool(raw["loss"])
    if raw.get("step_loss_mask") == 0:
        return False
    return role in _LEARN_ROLES


class SFTMultimodalContractError(ValueError):
    """A prompt's multimodal placeholders do not match its media fields."""


@dataclass
class ProcessedSample:
    """Output of ``SFTStreamingDataset._process_one``."""

    tokens: torch.Tensor
    loss_mask: torch.Tensor
    total_length: int
    multimodal_train_inputs: dict[str, Any] | None
    source_idx: int
    classification_label: torch.Tensor | None = None
    # --sft-image-preprocess-on-rank: ordered image-ref descriptor replacing
    # the dropped pixel_values; None keeps the pixel-shipping default mode.
    image_refs_descriptor: dict[str, Any] | None = None
    pre_shifted_labels: torch.Tensor | None = None
    dataset_id: int | None = None
    metric_groups: torch.Tensor | None = None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _assistant_quotes_media_tags(row: dict[str, Any], prompt_key: str, multimodal_keys: dict[str, str] | None) -> bool:
    """Recognize assistant-only literal tags in conversations without media."""
    if not multimodal_keys or any(row.get(key) for key in multimodal_keys.values()):
        return False
    messages = row.get(prompt_key)
    if not isinstance(messages, list):
        return False
    markers = tuple(media.placeholder for media in MultimodalTypes.all() if media.name in multimodal_keys)
    if len(markers) != len(multimodal_keys):
        return False
    found = False
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            return False
        if any(marker in message["content"] for marker in markers):
            if message.get("role") != "assistant":
                return False
            found = True
    return found


def _validate_multimodal_contract(
    row: dict[str, Any],
    prompt: str | list[Any],
    *,
    row_index: int,
    multimodal_keys: dict[str, str] | None,
    source_name: str,
) -> None:
    message_counts = count_message_multimodal_items(prompt, literal_modalities=set(multimodal_keys or {}))
    inline_media = collect_message_multimodal_data(prompt)
    mismatches = {}
    for media_name, message_count in message_counts.items():
        inline_count = len(inline_media[media_name])
        top_level_required_count = message_count - inline_count
        data_key = (multimodal_keys or {}).get(media_name)
        top_level_count = len(_as_list(row.get(data_key))) if data_key else 0
        if message_count > 0 and data_key is None:
            mismatches[media_name] = {
                "message_count": message_count,
                "inline_count": inline_count,
                "data_key": None,
                "reason": f"configure {media_name!r} in --multimodal-keys",
            }
            continue
        if top_level_required_count == top_level_count:
            continue
        if message_count == 0 and top_level_count == 0:
            continue
        mismatches[media_name] = {
            "message_count": message_count,
            "inline_count": inline_count,
            "top_level_required_count": top_level_required_count,
            "data_key": data_key,
            "top_level_count": top_level_count,
        }
    if mismatches:
        sample_id = row.get("_sample_id")
        raise SFTMultimodalContractError(
            f"SFT multimodal contract mismatch in {source_name!r} at sample idx={row_index}, "
            f"sample_id={sample_id!r}: {mismatches}. Structured image/image_url/video/audio items with a valid "
            "inline payload are self-contained; literal or payload-less placeholders require exactly one media "
            "entry in the field configured by --multimodal-keys."
        )


def _validate_resolved_multimodal_contract(
    messages: list[Any],
    *,
    row: dict[str, Any],
    row_index: int,
    source_name: str,
) -> dict[str, list[Any]]:
    # Configured placeholders have already become structured items. Remaining
    # literal tags (for example HTML <audio>) are ordinary training text.
    message_counts = count_message_multimodal_items(messages, literal_modalities=set())
    media = collect_message_multimodal_data(messages)
    mismatches = {
        media_name: {"message_count": message_count, "resolved_source_count": len(media[media_name])}
        for media_name, message_count in message_counts.items()
        if message_count != len(media[media_name])
    }
    if mismatches:
        sample_id = row.get("_sample_id")
        raise SFTMultimodalContractError(
            f"SFT multimodal source resolution failed in {source_name!r} at sample idx={row_index}, "
            f"sample_id={sample_id!r}: {mismatches}. Each rendered media marker must resolve to exactly one "
            "inline or top-level media source."
        )
    return media


def _normalize_tools(value: Any) -> list[dict] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value or value.isspace():
            return None
        value = json.loads(value)
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        raise TypeError(f"tools must be a list, got {type(value)}")
    tools = []
    for index, tool in enumerate(value):
        if isinstance(tool, str):
            tool = json.loads(tool)
        if not isinstance(tool, dict):
            raise TypeError(f"tools[{index}] must be a JSON object, got {type(tool)}")
        tools.append(tool)
    return tools


def _normalize_tool_calls(value: Any) -> list[dict] | None:
    """Decode function arguments without mutating the reader's cached row."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise TypeError(f"tool_calls must be a list, got {type(value)}")
    calls = []
    for index, call in enumerate(value):
        if not isinstance(call, dict):
            raise TypeError(f"tool_calls[{index}] must be an object, got {type(call)}")
        call = dict(call)
        if "function" in call:
            function = call["function"]
            if not isinstance(function, dict):
                raise TypeError(f"tool_calls[{index}].function must be an object, got {type(function)}")
            function = dict(function)
            if "arguments" in function:
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments) if arguments.strip() else {}
                if not isinstance(arguments, dict):
                    raise TypeError(
                        f"tool_calls[{index}].function.arguments must be a JSON object, got {type(arguments)}"
                    )
                function["arguments"] = arguments
            call["function"] = function
        calls.append(call)
    return calls


def apply_conversation_key_map(messages: list[Any], key_map: dict[str, str]) -> list[dict]:
    """Rewrite non-OpenAI message dicts into the ``{role, content}`` shape.

    A single flat ``key_map`` covers two distinct renames:
      * **Field-name rename** — applied to every key of every message dict
        (e.g. ``"from" -> "role"``, ``"value" -> "content"``).
      * **Role-value rename** — applied **only** to the value of the field
        that ends up named ``"role"`` after the field rename (e.g.
        ``"human" -> "user"``, ``"gpt" -> "assistant"``). Limiting the value
        rename to the ``role`` field keeps message bodies that happen to
        contain the same words (``"... from a human ..."``) untouched.

    Non-dict elements pass through unchanged so a caller that already mixed in
    canonical messages stays valid.
    """
    out: list[dict] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        new: dict = {}
        for k, v in m.items():
            new_k = key_map.get(k, k) if isinstance(k, str) else k
            if new_k == "role" and isinstance(v, str):
                new_v = key_map.get(v, v)
            else:
                new_v = v
            # Arrow can fill either the alias or the native field with null.
            if new_v is None and new_k in ("learn", "loss", "step_loss_mask") and new_k in new:
                continue
            new[new_k] = new_v
        out.append(new)
    return out


def _canonicalize_messages(raw_messages: list[dict], *, require_response: bool) -> list[CanonicalMessage]:
    messages: list[CanonicalMessage] = []
    tool_names_by_id = {}
    for raw in raw_messages:
        for tool_call in raw.get("tool_calls") or []:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if tool_call.get("id") and isinstance(function, dict) and function.get("name"):
                tool_names_by_id[tool_call["id"]] = function["name"]

    for raw in raw_messages:
        role = raw.get("role")
        if role is None:
            raise ValueError(f"SFT message missing role: {raw}")
        if "content" not in raw and not (role == "assistant" and raw.get("tool_calls")):
            raise ValueError(f"SFT message missing content: {raw}")
        content = raw.get("content")
        if content is None and role == "assistant" and raw.get("tool_calls"):
            content = ""
        if role == "tool_call":
            # Multimodal build_messages wraps string content in text parts.
            if isinstance(content, list):
                if any(not isinstance(part, dict) or part.get("type") != "text" for part in content):
                    raise ValueError("SFT tool_call content must contain only JSON text.")
                content = "".join(part["text"] for part in content)
            call = json.loads(content) if isinstance(content, str) else content
            if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
                raise ValueError("SFT tool_call content must be a JSON object with a nonempty name.")
            tool_call = {
                "type": "function",
                "function": {"name": call["name"], "arguments": call.get("arguments", {})},
            }
            call_id = call.get("id", raw.get("tool_call_id", raw.get("id")))
            if call_id is not None:
                tool_call["id"] = call_id
                tool_names_by_id[call_id] = call["name"]
            raw = {**raw, "tool_call_id": None, "tool_calls": [tool_call]}
            role, content = "assistant", ""
        if role == "tool_response":
            role = "tool"
        learn = _resolve_learn_flag(raw, role)
        tool_calls = _normalize_tool_calls(raw.get("tool_calls"))
        # Do not merge away reasoning or other metadata on a separate call.
        if (
            raw["role"] == "tool_call"
            and messages
            and messages[-1].role == "assistant"
            and messages[-1].learn == learn
            and all(raw.get(key) is None for key in ("reasoning_content", "name", "tools", "response_format"))
        ):
            assert tool_calls is not None
            previous = messages[-1]
            previous.tool_calls = [*(previous.tool_calls or []), *tool_calls]
            continue
        tool_call_id = raw.get("tool_call_id")
        messages.append(
            CanonicalMessage(
                role=role,
                content=content,
                learn=learn,
                tool_calls=tool_calls,
                tool_call_id=tool_call_id,
                name=raw.get("name") or tool_names_by_id.get(tool_call_id),
                reasoning_content=raw.get("reasoning_content"),
                tools=raw.get("tools"),
                response_format=raw.get("response_format"),
            )
        )
    if require_response and not any(message.learn for message in messages):
        raise ValueError("SFT training row has no assistant/function_call response tokens.")
    return messages


def build_canonical_sample_from_row(
    row: dict[str, Any],
    *,
    row_index: int,
    prompt_key: str,
    label_key: str | None,
    multimodal_keys: dict[str, str] | None,
    metadata_key: str,
    tool_key: str | None,
    system_prompt: str | None,
    require_response: bool,
    source_name: str,
    task_type: str = "causal_lm",
    conversation_key_map: dict[str, str] | None = None,
    assistant_media_tags_as_text: bool = False,
) -> CanonicalSample:
    """Convert one prompt/label or chat row using the SFT dataset's message
    semantics."""
    prompt = row.get(prompt_key)
    if prompt is None:
        raise ValueError(f"SFT row missing prompt key {prompt_key!r}: available keys={list(row.keys())}")

    if label_key is None:
        if not isinstance(prompt, list):
            raise TypeError(
                f"--label-key is not set, so SFT expects --input-key {prompt_key!r} "
                f"to contain an OpenAI messages list; got {type(prompt)}"
            )
        if conversation_key_map:
            # Rewrite e.g. sharegpt {"from","value","human","gpt"} -> OpenAI
            # {"role","content","user","assistant"} before downstream code
            # (build_messages, _canonicalize_messages) hits the hard-coded
            # OpenAI-format requirements. Shallow-copy the row so we don't
            # mutate the reader's cache.
            prompt = apply_conversation_key_map(prompt, conversation_key_map)
            row = {**row, prompt_key: prompt}
        if row.get("message_loss_mask") is not None:
            message_mask = row["message_loss_mask"]
            if not isinstance(message_mask, list) or len(message_mask) != len(prompt):
                raise ValueError("message_loss_mask must have exactly one entry per input message")
            if any(not isinstance(value, (bool, Integral)) or value not in (0, 1) for value in message_mask):
                raise ValueError("message_loss_mask entries must be 0 or 1")
            prompt = [{**message, "learn": bool(value)} for message, value in zip(prompt, message_mask, strict=True)]
            row = {**row, prompt_key: prompt}
        # OpenAI tool-call messages may have null content. Normalize before
        # build_messages walks multimodal parts; canonicalization happens later.
        prompt = [
            {**message, "content": ""}
            if message.get("role") == "assistant" and message.get("content") is None and message.get("tool_calls")
            else message
            for message in prompt
        ]
        row = {**row, prompt_key: prompt}
        if assistant_media_tags_as_text and _assistant_quotes_media_tags(row, prompt_key, multimodal_keys):
            multimodal_keys = None
        _validate_multimodal_contract(
            row,
            prompt,
            row_index=row_index,
            multimodal_keys=multimodal_keys,
            source_name=source_name,
        )
        raw_messages = build_messages(row, prompt_key, system_prompt, True, multimodal_keys)
    elif task_type == "seq_cls":
        if not isinstance(prompt, (str, list)):
            raise TypeError(
                f"--task-type seq_cls expects --input-key {prompt_key!r} to contain a prompt string "
                f"or OpenAI messages list; got {type(prompt)}"
            )
        if row.get(label_key) is None:
            raise ValueError(
                f"Sequence classification row idx={row_index} in {source_name!r} is missing label key "
                f"{label_key!r}: available keys={list(row.keys())}"
            )
        if isinstance(prompt, list) and conversation_key_map:
            prompt = apply_conversation_key_map(prompt, conversation_key_map)
            row = {**row, prompt_key: prompt}
        _validate_multimodal_contract(
            row,
            prompt,
            row_index=row_index,
            multimodal_keys=multimodal_keys,
            source_name=source_name,
        )
        raw_messages = build_messages(row, prompt_key, system_prompt, True, multimodal_keys)
    else:
        if not isinstance(prompt, str):
            raise TypeError(
                f"--label-key is set, so SFT expects --input-key {prompt_key!r} "
                f"to contain a prompt string; got {type(prompt)}"
            )
        if row.get(label_key) is None:
            raise ValueError(f"SFT row missing label key {label_key!r}: available keys={list(row.keys())}")
        _validate_multimodal_contract(
            row,
            prompt,
            row_index=row_index,
            multimodal_keys=multimodal_keys,
            source_name=source_name,
        )
        raw_messages = build_messages(row, prompt_key, system_prompt, True, multimodal_keys)
        raw_messages = list(raw_messages)
        raw_messages.append({"role": "assistant", "content": row[label_key], "learn": True})

    if not isinstance(raw_messages, list):
        raise TypeError(f"SFT prompt key {prompt_key!r} did not normalize to messages.")

    metadata = row.get(metadata_key) or {}
    if not isinstance(metadata, dict):
        metadata = {}
    metadata = dict(metadata)
    metadata.setdefault("source_dataset", source_name)
    metadata["row_index"] = row_index

    media = _validate_resolved_multimodal_contract(
        raw_messages,
        row=row,
        row_index=row_index,
        source_name=source_name,
    )

    return CanonicalSample(
        messages=_canonicalize_messages(raw_messages, require_response=require_response),
        metadata=metadata,
        tools=_normalize_tools(row.get(tool_key)) if tool_key else None,
        images=media.get("image") or None,
        videos=media.get("video") or None,
        audios=media.get("audio") or None,
    )


def _build_reader(path: str | list[str] | tuple[str, ...], **reader_kwargs: Any):
    if isinstance(path, str) and Path(path).suffix.lower() in {".yaml", ".yml"}:
        from relax.engine.sft.dataset.mixture import WeightedMixtureStreamingReader

        return WeightedMixtureStreamingReader.from_yaml(path, **reader_kwargs)
    paths, row_slice = resolve_path_plan(path)
    if len(paths) == 1 and row_slice is None:
        return StreamingReader(paths[0], **reader_kwargs)
    return CompositeStreamingReader(paths, row_slice, **reader_kwargs)


def apply_oversize_strategy(
    *,
    tokens: torch.Tensor,
    loss_mask: torch.Tensor,
    capacity: int | None,
    strategy: str,
    custom_fn: Callable[..., tuple[torch.Tensor, torch.Tensor] | None] | None,
    idx: int,
    has_multimodal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Apply the selected oversize policy to one token sequence and its
    mask."""
    n = int(tokens.shape[0])
    cap = capacity
    if cap is None or n <= cap:
        return tokens, loss_mask
    if strategy == "skip":
        logger.warning(
            f"SFTStreamingDataset[oversize=skip]: sample idx={idx} expanded length {n} "
            f"exceeds per-GPU capacity {cap}; skipping."
        )
        return None
    if strategy == "keep":
        logger.warning(
            f"SFTStreamingDataset[oversize=keep]: sample idx={idx} expanded length {n} "
            f"exceeds per-GPU capacity {cap}; keeping unchanged (may OOM or be dropped "
            f"by the dynamic batcher downstream)."
        )
        return tokens, loss_mask
    if strategy in ("truncate_left", "truncate_right"):
        if has_multimodal:
            logger.warning(
                f"SFTStreamingDataset[oversize={strategy}]: sample idx={idx} expanded length {n} "
                f"exceeds per-GPU capacity {cap} and is multimodal; truncating tokens in-place "
                f"WILL misalign multimodal_train_inputs."
            )
        if strategy == "truncate_left":
            tokens_t = tokens[-cap:].contiguous()
            mask_t = loss_mask[-cap:].contiguous()
        else:
            tokens_t = tokens[:cap].contiguous()
            mask_t = loss_mask[:cap].contiguous()
        logger.warning(
            f"SFTStreamingDataset[oversize={strategy}]: sample idx={idx} expanded length {n} "
            f"exceeds per-GPU capacity {cap}; truncated to {int(tokens_t.shape[0])} tokens."
        )
        return tokens_t, mask_t
    if strategy == "custom":
        assert custom_fn is not None
        result = custom_fn(tokens=tokens, loss_mask=loss_mask, capacity=cap, idx=idx)
        if result is None:
            logger.warning(
                f"SFTStreamingDataset[oversize=custom]: sample idx={idx} expanded length {n} "
                f"exceeds per-GPU capacity {cap}; custom function returned None; skipping."
            )
            return None
        tokens_t, mask_t = result
        logger.warning(
            f"SFTStreamingDataset[oversize=custom]: sample idx={idx} expanded length {n} "
            f"exceeds per-GPU capacity {cap}; custom function returned {int(tokens_t.shape[0])} tokens."
        )
        return tokens_t, mask_t
    raise ValueError(f"unknown oversize strategy: {strategy!r}")


_worker_dataset: "SFTStreamingDataset | None" = None


def _init_prefetch_worker(snapshot: Any) -> None:
    global _worker_dataset
    # Only the producer writes this anonymous buffer, before spawning the pool.
    try:
        _worker_dataset = pickle.loads(snapshot)
    except Exception as exc:
        # A locally importable tokenizer may be unavailable in the spawned interpreter.
        logger.warning("Cannot restore SFT worker state (%s), using producer threads", type(exc).__name__)
        _worker_dataset = None


def _prefetch_row(idx: int, path: str, offset: int) -> ProcessedSample | NotImplementedType | None:
    if _worker_dataset is None:
        return NotImplemented  # Retry in the producer. None is reserved for skipped rows.
    row = read_jsonl_at(_worker_dataset, path, offset)
    rendered = _worker_dataset._render_row(idx, row)
    return _worker_dataset._process_rendered(rendered)


class SFTStreamingDataset:
    """Lazy SFT dataset with epoch-aware shuffle and optional prefetch."""

    def __init__(
        self,
        path: str | list[str] | tuple[str, ...],
        *,
        tokenizer=None,
        processor_pool=None,
        capacity: int | None = None,
        prompt_key: str = "input",
        label_key: str | None = None,
        multimodal_keys: dict[str, str] | None = None,
        conversation_key_map: dict[str, str] | None = None,
        metadata_key: str = "metadata",
        tool_key: str | None = None,
        system_prompt: str | None = None,
        source_name: str = "prompt_data",
        require_response: bool = True,
        seed: int = 42,
        prefetch_max_cached: int = 256,
        prefetch_chunk_size: int = 32,
        prefetch_num_workers: int = 4,
        pad_token_ids: Iterable[int] | None = None,
        oversize_strategy: str = "keep",
        oversize_custom_fn: Callable[..., tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        invalid_multimodal_strategy: str = "error",
        apply_chat_template_kwargs: dict | None = None,
        task_type: str = "causal_lm",
        num_labels: int | None = None,
        problem_type: str = "single_label_classification",
        classification_sentinel_token_id: int | None = None,
        loss_last_turn_only: bool = False,
        loss_ignore_empty_think: bool = False,
        loss_mask_reasoning: bool = False,
        training_mode: str = "sft",
        cpt_template: str = "raw",
        line_offsets_cache: dict | None = None,
        image_preprocess_on_rank: bool = False,
        metric_groups: dict[str, Any] | None = None,
    ) -> None:
        if training_mode not in {"sft", "cpt"}:
            raise ValueError(f"Unknown SFT training mode: {training_mode!r}")
        self.training_mode = training_mode
        if cpt_template not in {"raw", "qwen3_5", "multimodal"}:
            raise ValueError(f"Unknown CPT template: {cpt_template!r}")
        if cpt_template != "raw" and training_mode != "cpt":
            raise ValueError("A CPT template requires training_mode=cpt")
        self.cpt_template = cpt_template
        if training_mode == "cpt":
            if task_type != "causal_lm":
                raise ValueError("CPT requires task_type=causal_lm")
            if any(
                (
                    label_key,
                    multimodal_keys if cpt_template != "multimodal" else None,
                    conversation_key_map if cpt_template != "multimodal" else None,
                    tool_key,
                    system_prompt,
                    apply_chat_template_kwargs if cpt_template != "multimodal" else None,
                    loss_last_turn_only,
                    loss_ignore_empty_think,
                    loss_mask_reasoning,
                )
            ):
                raise ValueError("CPT does not support chat, label, multimodal, or selective-loss options")
            if oversize_strategy == "custom":
                raise ValueError("CPT does not support custom oversize callbacks that can change loss masks")
            if capacity is not None and capacity < 2:
                raise ValueError("CPT capacity must be >= 2")
        self.path = path
        self.tokenizer = tokenizer
        self._sft_adapter = getattr(tokenizer, "__dict__", {}).get("relax_sft_adapter")
        self.processor_pool = processor_pool
        self.capacity = capacity
        self.prompt_key = prompt_key
        self.label_key = label_key
        self.multimodal_keys = multimodal_keys
        self.conversation_key_map = conversation_key_map
        self.metadata_key = metadata_key
        self.tool_key = tool_key
        self.system_prompt = system_prompt
        self.source_name = source_name
        self.require_response = require_response and training_mode != "cpt"
        self._minimax_image_wrappers = (
            minimax_image_token_wrappers(tokenizer) if "image" in (multimodal_keys or {}) else {}
        )
        self._pad_token_ids = frozenset(pad_token_ids or ()).union(self._minimax_image_wrappers)
        # Forwarded into tokenizer.apply_chat_template() via render_with_loss_mask
        # / render_to_text. Lets callers (and per-sample metadata) override the
        # tokenizer's bound chat_template — needed for models whose native
        # template is inference-only and drops training-critical content
        # (e.g. DeepSeek-R1 distill templates strip <think>...</think>).
        self.apply_chat_template_kwargs = apply_chat_template_kwargs
        self.task_type = task_type
        self._metric_group_encoder = (
            build_metadata_group_encoder(metric_groups, metadata_key=metadata_key)
            if task_type == "causal_lm"
            else None
        )
        self.num_labels = num_labels
        self.problem_type = problem_type
        if loss_mask_reasoning and task_type != "causal_lm":
            raise ValueError("Reasoning masking requires task_type=causal_lm")
        self.classification_sentinel_token_id = classification_sentinel_token_id
        if self.task_type == "seq_cls":
            valid_problem_types = {"single_label_classification", "multi_label_classification"}
            if self.problem_type not in valid_problem_types:
                raise ValueError(
                    f"SFTStreamingDataset seq_cls problem_type must be one of {sorted(valid_problem_types)}, "
                    f"got {self.problem_type!r}"
                )
            if self.label_key is None:
                raise ValueError("SFTStreamingDataset seq_cls mode requires label_key")
            if self.num_labels is None or self.num_labels < 2:
                raise ValueError("SFTStreamingDataset seq_cls mode requires num_labels >= 2")
            if self.classification_sentinel_token_id is None:
                raise ValueError("SFTStreamingDataset seq_cls mode requires a sentinel token id")
            if self.capacity is not None and self.capacity < 2:
                raise ValueError("SFTStreamingDataset seq_cls capacity must be >= 2")
        self.loss_last_turn_only = loss_last_turn_only
        self.loss_ignore_empty_think = loss_ignore_empty_think
        self.loss_mask_reasoning = loss_mask_reasoning
        self._image_transport = ImageReferenceTransport(image_preprocess_on_rank)

        valid_strategies = {"skip", "keep", "truncate_left", "truncate_right", "custom"}
        if oversize_strategy not in valid_strategies:
            raise ValueError(f"oversize_strategy must be one of {sorted(valid_strategies)}, got {oversize_strategy!r}")
        if oversize_strategy == "custom" and oversize_custom_fn is None:
            raise ValueError("oversize_strategy='custom' requires oversize_custom_fn to be provided")
        self._oversize_strategy = oversize_strategy
        self._oversize_custom_fn = oversize_custom_fn

        valid_invalid_multimodal_strategies = {"error", "skip"}
        if invalid_multimodal_strategy not in valid_invalid_multimodal_strategies:
            raise ValueError(
                "invalid_multimodal_strategy must be one of "
                f"{sorted(valid_invalid_multimodal_strategies)}, got {invalid_multimodal_strategy!r}"
            )
        self._invalid_multimodal_strategy = invalid_multimodal_strategy

        # Fail-fast latch. Background prefetch threads can't propagate
        # exceptions to the asyncio producer, so the first error is recorded
        # here and re-raised by the next ``get_batch*`` call.
        self._first_error: BaseException | None = None
        self._error_lock = threading.Lock()

        self.reader = _build_reader(path, line_offsets_cache=line_offsets_cache)
        self._raw_text_sources = getattr(self.reader, "raw_text_sources", frozenset())
        if self._raw_text_sources:
            if training_mode != "sft" or task_type != "causal_lm":
                raise ValueError("Mixed raw_text sources require causal LM SFT mode")
            if oversize_strategy == "custom" or (capacity is not None and capacity < 2):
                raise ValueError("Mixed raw_text sources need capacity >= 2 and a built-in oversize strategy")
        self.index_manager = IndexManager(len(self.reader), seed=seed)

        self._prefetch: PrefetchBuffer | None = None
        self._process_prefetch = False
        if prefetch_max_cached > 0:
            self._process_prefetch = self._bind_process_prefetch()
            # SFT initializes a processor pool even for text-only datasets.
            # Actual media samples are excluded by the batch renderer.
            batch_text = (
                training_mode == "sft"
                and task_type == "causal_lm"
                and self._sft_adapter is None
                and not multimodal_keys
                and not (loss_last_turn_only or loss_ignore_empty_think or loss_mask_reasoning)
                and supports_text_chat_batching(tokenizer, apply_chat_template_kwargs)
            )
            self._prefetch = PrefetchBuffer(
                process_fn=self._process_one_safe,
                chunk_size=prefetch_chunk_size,
                max_cached=prefetch_max_cached,
                num_workers=prefetch_num_workers,
                process_batch_fn=self._process_text_batch if batch_text else None,
            )
            logger.info(
                f"SFTStreamingDataset: prefetch enabled "
                f"(max_cached={prefetch_max_cached}, chunk_size={prefetch_chunk_size}, "
                f"num_workers={prefetch_num_workers}, process_rows={self._process_prefetch})"
            )

        logger.info(
            f"SFTStreamingDataset path={path} total_size={len(self.reader)} "
            f"capacity={self.capacity} prompt_key={self.prompt_key!r} label_key={self.label_key!r} "
            f"task_type={self.task_type!r}"
        )

    def _bind_process_prefetch(self) -> bool:
        """Keep sampling and refill in the producer. Dispatch only individual indexed rows."""
        from relax.utils.data.processor_pool import ProcessorPool

        callback = self._oversize_custom_fn
        if callback is not None and not (
            isinstance(callback, partial) and callback.func is keep_within_sequence_limit
        ):
            return False
        if not (
            type(self) is SFTStreamingDataset
            and self.tokenizer is not None
            and self.training_mode == "sft"
            and self.task_type == "causal_lm"
            and self._image_transport.enabled
            and set(self.multimodal_keys or {}) == {"image"}
            and self._sft_adapter is None
            and self._metric_group_encoder is None
            and type(self.reader) in (StreamingReader, CompositeStreamingReader)
            and len(self.reader)
            and self.reader.jsonl_location(0) is not None
            and type(self.processor_pool) is ProcessorPool
        ):
            return False

        # Preserve the producer tokenizer (including template overrides). Share the
        # serialized state at spawn, without reader indexes, Ray refs or locks.
        worker = copy(self)
        worker.reader = worker.processor_pool = worker.index_manager = worker._error_lock = None
        try:
            state = pickle.dumps(worker, protocol=pickle.HIGHEST_PROTOCOL)
            snapshot = RawArray("B", len(state))
            memoryview(snapshot).cast("B")[:] = state
        except Exception as exc:
            logger.debug("Cannot share SFT worker state (%s), using producer threads", type(exc).__name__)
            return False
        return self.processor_pool.try_bind_worker(partial(_init_prefetch_worker, snapshot))

    def __len__(self) -> int:
        return len(self.reader)

    @property
    def prefetch_enabled(self) -> bool:
        return self._prefetch is not None

    def restrict_training_size(self, size: int) -> None:
        """Restrict shuffled training indices to the leading ``size`` rows."""
        if not 0 < size <= len(self.reader):
            raise ValueError(f"training size must be in [1, {len(self.reader)}], got {size}")
        self.restrict_training_indices(range(size))

    def restrict_training_indices(self, indices: Iterable[int], *, dataset_seed_offset: int = 0) -> None:
        """Restrict epoch shuffling to the provided physical row IDs."""
        if self.index_manager.current_epoch >= 0 or self.index_manager.position != 0:
            raise RuntimeError("training indices must be restricted before the dataset is shuffled or consumed")
        index_pool = tuple(indices)
        if not index_pool:
            raise ValueError("training indices must not be empty")
        if len(set(index_pool)) != len(index_pool):
            raise ValueError("training indices must be unique")
        if any(not isinstance(index, int) or index < 0 or index >= len(self.reader) for index in index_pool):
            raise ValueError(f"training indices must be integers in [0, {len(self.reader)})")
        self.index_manager = IndexManager(
            len(index_pool),
            seed=self.index_manager.seed,
            index_pool=index_pool,
            dataset_seed_offset=dataset_seed_offset,
        )

    def shuffle(self, epoch_id: int, position: int = 0) -> None:
        self.index_manager.shuffle(epoch_id)
        if position:
            self.index_manager.position = min(position, self.index_manager.total_size)
        if self._prefetch is not None and self.index_manager.indices is not None:
            remaining = self.index_manager.indices[self.index_manager.position :]
            self._prefetch.set_index_order(list(remaining))
            logger.info(
                f"SFTStreamingDataset: prefetch primed for epoch={epoch_id} "
                f"position={self.index_manager.position} remaining={len(remaining)}"
            )

    def get_batch(self, n: int) -> tuple[list[ProcessedSample], bool]:
        if self._prefetch is not None:
            return self._get_batch_prefetch(n)
        return self._get_batch_inline(n)

    async def get_batch_async(self, n: int, *, stop_at_epoch: bool = False) -> tuple[list[ProcessedSample], bool]:
        if stop_at_epoch:
            # Limit raw reads, including skipped documents. The next call advances the epoch lazily.
            manager = self.index_manager
            available = manager.total_size - manager.position or manager.total_size
            if self._prefetch is not None:
                return await self._get_batch_prefetch_async(n, available)
            return await self._get_batch_async_gather(n, available)
        if self._prefetch is not None:
            return await self._get_batch_prefetch_async(n)
        return await self._get_batch_async_gather(n)

    def get_batch_in_order(self, start: int, n: int) -> list[ProcessedSample]:
        self._raise_if_failed()
        out: list[ProcessedSample] = []
        for offset in range(n):
            idx = start + offset
            if idx >= len(self.reader):
                break
            sample = self._process_one(idx)
            if sample is not None:
                out.append(sample)
        return out

    def get_batch_by_indices(
        self, indices: Iterable[int], *, collect_metric_groups: bool = True
    ) -> list[ProcessedSample]:
        """Render physical row IDs in the provided deterministic order."""
        self._raise_if_failed()
        out: list[ProcessedSample] = []
        for idx in indices:
            if idx < 0 or idx >= len(self.reader):
                raise IndexError(f"index {idx} out of range [0, {len(self.reader)})")
            sample = (
                self._process_one(idx)
                if collect_metric_groups
                else self._process_rendered(self._render_one(idx, collect_metric_groups=False))
            )
            if sample is not None:
                out.append(sample)
        return out

    def _record_first_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._first_error is None:
                self._first_error = exc

    def _raise_if_failed(self) -> None:
        with self._error_lock:
            err = self._first_error
        if err is not None:
            raise err

    def stop(self) -> None:
        if self._prefetch is not None:
            self._prefetch.stop()

    def is_raw_text(self, idx: int) -> bool:
        return bool(self._raw_text_sources) and self.reader.dataset_id(idx) in self._raw_text_sources

    def _prepare_qwen4_images(self, row: dict[str, Any]) -> dict[str, Any]:
        """Normalize image columns before checking the multimodal contract."""
        prompt = row.get(self.prompt_key)
        image_key = (self.multimodal_keys or {}).get("image")
        if image_key and row.get(image_key) is not None:
            images = _as_list(row[image_key])
            if images is not row[image_key]:
                row = {**row, image_key: images}
            # Only a flat question/answer has an unambiguous turn for unmarked images.
            if images and self.label_key and isinstance(prompt, str) and "<image>" not in prompt:
                row = {**row, self.prompt_key: "<image>\n" * len(images) + prompt}
        return row

    def get_canonical_sample(self, idx: int, *, row: dict[str, Any] | None = None) -> CanonicalSample:
        if row is None:
            row = self.reader[idx]
        if self.is_raw_text(idx):
            return build_cpt_sample(row, prompt_key="text", source_name=self.source_name, row_index=idx)
        if self.training_mode == "cpt" and self.cpt_template != "multimodal":
            return build_cpt_sample(row, prompt_key=self.prompt_key, source_name=self.source_name, row_index=idx)
        if self.training_mode == "sft" and self.task_type == "causal_lm" and qwen4_chat_encoder(self.tokenizer):
            row = self._prepare_qwen4_images(row)
        return build_canonical_sample_from_row(
            row,
            row_index=idx,
            prompt_key=self.prompt_key,
            label_key=self.label_key,
            multimodal_keys=self.multimodal_keys,
            conversation_key_map=self.conversation_key_map,
            metadata_key=self.metadata_key,
            tool_key=self.tool_key,
            system_prompt=self.system_prompt,
            require_response=self.require_response,
            source_name=self.source_name,
            task_type=self.task_type,
            assistant_media_tags_as_text=(
                self.training_mode == "sft"
                and self.task_type == "causal_lm"
                and Envs.RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT
            ),
        )

    def get_classification_label(self, idx: int, *, row: dict[str, Any] | None = None) -> torch.Tensor | None:
        if self.task_type != "seq_cls":
            return None
        assert self.label_key is not None and self.num_labels is not None
        if row is None:
            row = self.reader[idx]
        if self.label_key not in row or row[self.label_key] is None:
            raise ValueError(
                f"Sequence classification row idx={idx} in {self.source_name!r} is missing label key "
                f"{self.label_key!r}"
            )
        value = row[self.label_key]
        if self.problem_type == "single_label_classification":
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(
                    f"Sequence classification row idx={idx} in {self.source_name!r} requires an integer label; "
                    f"got {type(value).__name__}"
                )
            label = int(value)
            if not 0 <= label < self.num_labels:
                raise ValueError(
                    f"Sequence classification row idx={idx} in {self.source_name!r} has label {label}; "
                    f"expected 0 <= label < {self.num_labels}"
                )
            return torch.tensor(label, dtype=torch.long)

        if hasattr(value, "tolist"):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            raise TypeError(
                f"Multi-label classification row idx={idx} in {self.source_name!r} requires a class-index list; "
                f"got {type(value).__name__}"
            )
        labels: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise TypeError(
                    f"Multi-label classification row idx={idx} in {self.source_name!r} contains a non-integer "
                    f"class index {item!r}"
                )
            label = int(item)
            if not 0 <= label < self.num_labels:
                raise ValueError(
                    f"Multi-label classification row idx={idx} in {self.source_name!r} has class index {label}; "
                    f"expected 0 <= index < {self.num_labels}"
                )
            labels.append(label)
        if len(set(labels)) != len(labels):
            raise ValueError(
                f"Multi-label classification row idx={idx} in {self.source_name!r} contains duplicate indices: "
                f"{labels}"
            )
        multi_hot = torch.zeros(self.num_labels, dtype=torch.float32)
        if labels:
            multi_hot[labels] = 1.0
        return multi_hot

    def _get_batch_prefetch(self, n: int) -> tuple[list[ProcessedSample], bool]:
        self._raise_if_failed()
        samples: list[ProcessedSample] = []
        crossed_epoch = False
        max_attempts = max(n * 10, 32)
        attempts = 0
        while len(samples) < n and attempts < max_attempts:
            indices, epoch_crossed = self.index_manager.get_next_indices(1)
            attempts += 1
            idx = indices[0]
            if epoch_crossed:
                crossed_epoch = True
                remaining = [idx, *self.index_manager.indices[self.index_manager.position :]]
                assert self._prefetch is not None
                self._prefetch.set_index_order(remaining)
                logger.info(
                    f"SFTStreamingDataset: epoch boundary crossed, prefetch re-primed "
                    f"(epoch={self.index_manager.current_epoch}, remaining={len(remaining)})"
                )
            assert self._prefetch is not None
            sample = self._prefetch.get(idx)
            if sample is None:
                # PrefetchBuffer swallows worker-thread exceptions; surface
                # any latched failure now instead of silently returning a
                # short batch (which deadlocks the TQ consumer).
                self._raise_if_failed()
            else:
                samples.append(sample)
        self._raise_if_failed()
        if len(samples) < n:
            logger.warning(
                f"SFTStreamingDataset.get_batch: returned {len(samples)}/{n} samples after {attempts} attempts."
            )
        return samples, crossed_epoch

    async def _get_batch_prefetch_async(
        self, n: int, raw_limit: int | None = None
    ) -> tuple[list[ProcessedSample], bool]:
        self._raise_if_failed()
        samples: list[ProcessedSample] = []
        crossed_epoch = False
        max_attempts = max(n * 10, 32)
        attempts = 0
        if raw_limit is not None:
            max_attempts = raw_limit
        prefetch_wait_timeout_s = 300.0
        prefetch_wait_poll_s = 0.02
        assert self._prefetch is not None
        while len(samples) < n and attempts < max_attempts:
            indices, epoch_crossed = self.index_manager.get_next_indices(1)
            attempts += 1
            idx = indices[0]
            if epoch_crossed:
                crossed_epoch = True
                remaining = [idx, *self.index_manager.indices[self.index_manager.position :]]
                self._prefetch.set_index_order(remaining)
                logger.info(
                    f"SFTStreamingDataset: epoch boundary crossed, prefetch re-primed "
                    f"(epoch={self.index_manager.current_epoch}, remaining={len(remaining)})"
                )
            found, sample = self._prefetch.get_cached(idx)
            wait_started = time.monotonic()
            while not found:
                self._raise_if_failed()
                if not self._prefetch.is_alive:
                    found, sample = self._prefetch.get_cached(idx, record_miss=False)
                    if found:
                        break
                    raise RuntimeError(
                        f"SFTStreamingDataset: prefetch worker exited before sample idx={idx} was cached "
                        f"(cache_size={self._prefetch.cache_size})"
                    )
                if time.monotonic() - wait_started >= prefetch_wait_timeout_s:
                    raise TimeoutError(
                        f"SFTStreamingDataset: timed out waiting for prefetched sample idx={idx} "
                        f"after {prefetch_wait_timeout_s:.1f}s "
                        f"(cache_size={self._prefetch.cache_size}, prefetch_alive={self._prefetch.is_alive})"
                    )
                await asyncio.sleep(prefetch_wait_poll_s)
                found, sample = self._prefetch.get_cached(idx, record_miss=False)
            if sample is None:
                # Cached None means the background worker processed this index
                # and decided it should be skipped. Surface any latched error;
                # otherwise keep refilling the batch.
                self._raise_if_failed()
            else:
                samples.append(sample)
        self._raise_if_failed()
        if len(samples) < n:
            logger.warning(
                f"SFTStreamingDataset.get_batch_async (prefetch): returned {len(samples)}/{n} samples "
                f"after {attempts} attempts."
            )
        stats = take_preprocess_stats()
        if stats["calls"]:
            logger.info(
                f"SFT prefetch: {int(stats['calls'])} pool calls, {stats['pool_s']:.1f}s cumulative "
                "(including queueing and IPC across concurrent calls since the last report)"
            )
        return samples, crossed_epoch

    def _get_batch_inline(self, n: int) -> tuple[list[ProcessedSample], bool]:
        self._raise_if_failed()
        samples: list[ProcessedSample] = []
        crossed_epoch = False
        max_attempts = max(n * 10, 32)
        attempts = 0
        while len(samples) < n and attempts < max_attempts:
            need = n - len(samples)
            indices, epoch_crossed = self.index_manager.get_next_indices(need)
            crossed_epoch = crossed_epoch or epoch_crossed
            for idx in indices:
                attempts += 1
                sample = self._process_one(idx)
                if sample is not None:
                    samples.append(sample)
        if len(samples) < n:
            logger.warning(
                f"SFTStreamingDataset.get_batch (inline): returned {len(samples)}/{n} samples "
                f"after {attempts} attempts."
            )
        return samples, crossed_epoch

    async def _get_batch_async_gather(
        self, n: int, raw_limit: int | None = None
    ) -> tuple[list[ProcessedSample], bool]:
        self._raise_if_failed()
        out: list[ProcessedSample] = []
        crossed_epoch = False
        max_attempts = raw_limit if raw_limit is not None else max(n * 10, 32)
        attempts = 0
        while len(out) < n and attempts < max_attempts:
            rendered: list[_RenderedSample] = []
            need = min(n - len(out), max_attempts - attempts)
            indices, ec = self.index_manager.get_next_indices(need)
            crossed_epoch = crossed_epoch or ec
            for idx in indices:
                attempts += 1
                pre = self._render_one(idx)
                if pre is not None:
                    rendered.append(pre)
            if not rendered:
                continue
            coros = [self._finalize_async(r) for r in rendered]
            finalized = await asyncio.gather(*coros)
            out.extend(r for r in finalized if r is not None)
        if len(out) < n:
            logger.warning(
                f"SFTStreamingDataset.get_batch_async: returned {len(out)}/{n} samples after {attempts} attempts."
            )
        return out, crossed_epoch

    def _process_one_safe(self, idx: int) -> ProcessedSample | None:
        """Wrapper passed to ``PrefetchBuffer`` worker threads.

        The buffer's internal ``try/except`` would otherwise drop the exception
        on the floor and store ``None`` in its cache, leaving the producer to
        push short batches that deadlock the TQ consumer. We capture the first
        exception into a latch that the next ``get_batch*`` call re-raises from
        the asyncio context.
        """
        try:
            if self._process_prefetch and (location := self.reader.jsonl_location(idx)) is not None:
                sample = run_in_processor_pool(self.processor_pool, _prefetch_row, idx, *location)
                if sample is not NotImplemented:
                    if sample is not None:
                        # Avoid holding two extra shared-memory file descriptors per row until TQ put.
                        sample.tokens = sample.tokens.clone()
                        sample.loss_mask = sample.loss_mask.clone()
                    return sample
                self._process_prefetch = False
            return self._process_one(idx)
        except Exception as exc:
            logger.exception(f"SFTStreamingDataset: failed to process sample idx={idx}")
            self._record_first_error(exc)
            return None

    def _process_one(self, idx: int) -> ProcessedSample | None:
        return self._process_rendered(self._render_one(idx))

    def _process_text_batch(self, indices: list[int]) -> list[ProcessedSample | None]:
        """Leave batch errors to the prefetch scheduler and its scalar
        retries."""
        loaded = []
        results = [None] * len(indices)
        for position, idx in enumerate(indices):
            if self.is_raw_text(idx):
                results[position] = self._process_one(idx)
                continue
            row = self.reader[idx]
            sample = self._canonical_sample_or_skip(idx, row)
            if sample is not None:
                loaded.append((position, idx, row, sample))
        if not loaded:
            return results
        encoded = render_text_chat_batch(
            [sample for _, _, _, sample in loaded],
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
        )
        for (position, idx, row, sample), encoding in zip(loaded, encoded, strict=True):
            results[position] = self._process_rendered(self._render_sample(idx, row, sample, encoding=encoding))
        return results

    def _process_rendered(self, rendered: "_RenderedSample | None") -> ProcessedSample | None:
        if rendered is None:
            return None
        try:
            prompt_ids, mm_inputs = preprocess_multimodal(
                rendered.sample,
                **({"in_worker": True} if self is _worker_dataset else {}),
                processor_pool=self.processor_pool,
                rendered_text=rendered.rendered_text or "",
                **({"processor_kwargs": rendered.processor_kwargs} if rendered.processor_kwargs else {}),
            )
        except Exception as exc:
            if not self._skip_multimodal_processing_error(rendered, exc):
                raise
            return None
        return self._build_processed(rendered, prompt_ids, mm_inputs)

    def _render_one(self, idx: int, *, collect_metric_groups: bool = True) -> "_RenderedSample | None":
        if self.tokenizer is None:
            raise RuntimeError("SFTStreamingDataset: tokenizer is required for _render_one")
        return self._render_row(idx, self.reader[idx], collect_metric_groups=collect_metric_groups)

    def _render_row(
        self, idx: int, row: dict[str, Any], *, collect_metric_groups: bool = True
    ) -> "_RenderedSample | None":
        sample = self._canonical_sample_or_skip(idx, row)
        if sample is None:
            return None
        if collect_metric_groups:
            return self._render_sample(idx, row, sample)
        return self._render_sample(idx, row, sample, collect_metric_groups=False)

    def _canonical_sample_or_skip(self, idx: int, row: dict[str, Any]) -> CanonicalSample | None:
        try:
            return self.get_canonical_sample(idx, row=row)
        except SFTMultimodalContractError as exc:
            if self._invalid_multimodal_strategy == "error":
                raise
            logger.warning(f"SFTStreamingDataset[invalid-multimodal=skip]: {exc} Skipping.")
            return None

    def _render_sample(
        self,
        idx: int,
        row: dict[str, Any],
        sample: CanonicalSample,
        *,
        encoding: tuple[torch.Tensor, torch.Tensor] | None = None,
        collect_metric_groups: bool = True,
    ) -> "_RenderedSample | None":
        cpt_rendered_text = None
        postprocessor = None
        sft_processor_text = None
        raw_text = self.is_raw_text(idx)
        if raw_text:
            short_ids, short_mask = render_cpt(sample, tokenizer=self.tokenizer, template="raw")
        elif encoding is not None:
            short_ids, short_mask = encoding
        elif self.training_mode == "cpt" and self.cpt_template == "multimodal":
            # Generation-only prefixes must never become CPT targets.
            effective_kwargs = {
                **(self.apply_chat_template_kwargs or {}),
                **(sample.metadata.get("apply_chat_template_kwargs") or {}),
            }
            if effective_kwargs.get("add_generation_prompt") or effective_kwargs.get("add_non_thinking_prefix"):
                raise ValueError("Multimodal CPT cannot append generation prompts")
            # Use exactly the processor's rendered text, including user turns.
            text, postprocessor = render_text_with_postprocessor(
                sample, tokenizer=self.tokenizer, apply_chat_template_kwargs=self.apply_chat_template_kwargs
            )
            cpt_rendered_text = text
            short_ids = torch.tensor(self.tokenizer.encode(text, add_special_tokens=False), dtype=torch.long)
            short_mask = mask_cpt_media_tokens(short_ids, self.tokenizer, self._pad_token_ids)
        elif self.training_mode == "cpt":
            short_ids, short_mask = render_cpt(sample, tokenizer=self.tokenizer, template=self.cpt_template)
        elif self._sft_adapter is not None:
            short_ids, short_mask, sft_processor_text = self._sft_adapter.render(
                sample,
                tokenizer=self.tokenizer,
                idx=idx,
                apply_chat_template_kwargs=self.apply_chat_template_kwargs,
                last_turn_only=self.loss_last_turn_only,
                ignore_empty_think=self.loss_ignore_empty_think,
                mask_reasoning=self.loss_mask_reasoning,
            )
        else:
            short_ids, short_mask, postprocessor = render_for_training(
                sample,
                tokenizer=self.tokenizer,
                apply_chat_template_kwargs=self.apply_chat_template_kwargs,
                last_turn_only=self.loss_last_turn_only,
                ignore_empty_think=self.loss_ignore_empty_think,
                mask_reasoning=self.loss_mask_reasoning,
            )
        n = int(short_ids.shape[0])
        effective_n = n + 1 if self.task_type == "seq_cls" else n
        if postprocessor is not None:
            effective_n -= postprocessor.removed_tokens
        if self.capacity is not None and effective_n > self.capacity and self._oversize_strategy == "skip":
            logger.warning(
                f"SFTStreamingDataset[oversize=skip]: sample idx={idx} length {effective_n} "
                f"exceeds per-GPU capacity {self.capacity}; skipping."
            )
            return None
        rendered_text = None
        processor_kwargs = None
        if has_multimodal_content(sample):
            if sft_processor_text is not None:
                rendered_text = sft_processor_text
            elif self.training_mode != "cpt" and (encoder_cls := qwen4_chat_encoder(self.tokenizer)) is not None:
                if any(m.role == "tool" and m.tool_call_id is not None for m in sample.messages):
                    # Native encoding reorders correlated tool results into call order.
                    messages = encoder_cls(self.tokenizer).normalize_messages(qwen4_chat_messages(sample))
                    media = collect_message_multimodal_data(messages)
                    sample = replace(sample, images=media["image"], videos=media["video"], audios=media["audio"])
                # The reference processor expands media pads in token space.
                # Re-tokenizing rendered text promotes literal control strings.
                processor_kwargs = {
                    "input_ids": short_ids.tolist(),
                    "return_mm_token_type_ids": False,
                    "return_tensors": "pt",
                }
            elif is_kimi_k3_tokenizer(self.tokenizer):
                # Image dimensions are only known inside the processor worker.
                # K3 must encode its original segments after those prompts are
                # available; a rendered string would lose literal-token safety.
                processor_kwargs = {
                    KIMI_K3_SFT_REQUEST: make_kimi_k3_sft_request(
                        sample,
                        self.apply_chat_template_kwargs,
                        last_turn_only=self.loss_last_turn_only,
                        ignore_empty_think=self.loss_ignore_empty_think,
                    )
                }
            else:
                rendered_text = cpt_rendered_text or render_to_text(
                    sample,
                    tokenizer=self.tokenizer,
                    apply_chat_template_kwargs=self.apply_chat_template_kwargs,
                    last_turn_only=self.loss_last_turn_only,
                )
                if self.training_mode == "sft":
                    sample = align_glm_sft_media(
                        sample,
                        tokenizer=self.tokenizer,
                        apply_chat_template_kwargs=self.apply_chat_template_kwargs,
                        last_turn_only=self.loss_last_turn_only,
                        rendered_text=rendered_text,
                    )
                if _gemma4_media_token_wrappers(self.tokenizer, self._pad_token_ids):
                    # Packed image groups are rebuilt from input IDs on the
                    # actor. Per-row [1, T] token types cannot be concatenated
                    # as encoder inputs across different-length samples.
                    processor_kwargs = {
                        "return_mm_token_type_ids": False,
                        "return_tensors": "pt",
                        "add_special_tokens": False,
                    }
                elif muse_glimmer_media_token_wrappers(self.tokenizer, self._pad_token_ids):
                    # Muse Glimmer's chat template already emits BOS; suppress duplicate
                    # special tokens when expanding <|patch|> inside the processor.
                    processor_kwargs = {
                        "return_tensors": "pt",
                        "add_special_tokens": False,
                    }
        image_refs, image_fallback = self._image_transport.capture(sample.images, idx, self.source_name)
        if (
            image_refs
            and self.training_mode == "sft"
            and self._sft_adapter is None
            and not sample.videos
            and not sample.audios
            and (rendered_text is not None or "input_ids" in (processor_kwargs or {}))
            and all(ref.startswith("wdm-bundle://") for ref in image_refs)
        ):
            # A rank cannot refill a batch. Validate decoding before enqueueing when rows can be skipped.
            sample = replace(sample, images=image_refs)
            processor_kwargs = {
                **(processor_kwargs or {}),
                SFT_BUNDLE_IMAGE_STRATEGY: self._invalid_multimodal_strategy,
            }
        return _RenderedSample(
            idx=idx,
            sample=sample,
            short_ids=short_ids,
            short_mask=short_mask,
            rendered_text=rendered_text,
            total_length=effective_n,
            postprocessor=postprocessor,
            classification_label=self.get_classification_label(idx, row=row),
            processor_kwargs=processor_kwargs,
            image_refs=image_refs,
            image_fallback=image_fallback,
            metric_groups=(
                self._metric_group_encoder(row)
                if collect_metric_groups and self._metric_group_encoder is not None
                else None
            ),
        )

    async def _finalize_async(self, rendered: "_RenderedSample") -> ProcessedSample | None:
        try:
            prompt_ids, mm_inputs = await preprocess_multimodal_async(
                rendered.sample,
                processor_pool=self.processor_pool,
                rendered_text=rendered.rendered_text or "",
                **({"processor_kwargs": rendered.processor_kwargs} if rendered.processor_kwargs else {}),
            )
        except Exception as exc:
            if not self._skip_multimodal_processing_error(rendered, exc):
                raise
            return None
        return self._build_processed(rendered, prompt_ids, mm_inputs)

    def _skip_multimodal_processing_error(self, rendered: "_RenderedSample", exc: Exception) -> bool:
        if self._invalid_multimodal_strategy == "error":
            return False
        logger.warning(
            f"SFTStreamingDataset[invalid-multimodal=skip]: sample idx={rendered.idx} in "
            f"{self.source_name!r} failed media loading or preprocessing: "
            f"{type(exc).__name__}: {exc}. Skipping."
        )
        return True

    @cached_property
    def _glm_completion_stop(self) -> SFTCompletionStop:
        stop = SFTCompletionStop.from_tokenizer(self.tokenizer)
        if not stop.accepts and getattr(self.tokenizer, "name_or_path", None):
            logger.warning("GLM SFT cannot verify completion stop supervision without a configured EOS token")
        return stop

    def _chat_template_truncated(self, rendered: "_RenderedSample", template_kwargs: dict) -> bool:
        limit = template_kwargs.get("max_length")
        truncation = template_kwargs.get("truncation", False)
        if truncation is None:
            # HF's chat template defaults to False. An explicit None activates legacy
            # longest-first truncation when a max_length is passed without padding.
            truncation = limit is not None and template_kwargs.get("padding", False) is False
        if not truncation or truncation == "do_not_truncate":
            return False
        if limit is None:
            limit = getattr(self.tokenizer, "model_max_length", None)
        if limit is not None and rendered.short_ids.numel() < limit:
            return False

        # A capped prefix may end at a user EOS or in the middle of the reply.
        # Re-render only when it can have been truncated, including exact-fit rows.
        sample = rendered.sample
        per_sample = sample.metadata.get("apply_chat_template_kwargs") or {}
        untruncated = replace(
            sample,
            metadata={**sample.metadata, "apply_chat_template_kwargs": {**per_sample, "truncation": False}},
        )
        full_ids, _, _ = render_for_training(
            untruncated,
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
            last_turn_only=self.loss_last_turn_only,
            ignore_empty_think=self.loss_ignore_empty_think,
            mask_reasoning=self.loss_mask_reasoning,
        )
        return full_ids.numel() > rendered.short_ids.numel()

    def _build_processed(
        self,
        rendered: "_RenderedSample",
        prompt_ids: Any | None,
        mm_inputs: dict[str, Any] | None,
    ) -> ProcessedSample | None:
        raw_text = self.is_raw_text(rendered.idx)
        precomputed_mask = None
        if mm_inputs is not None and KIMI_K3_SFT_LOSS_MASK in mm_inputs:
            mm_inputs = dict(mm_inputs)
            precomputed_mask = mm_inputs.pop(KIMI_K3_SFT_LOSS_MASK)
            mm_inputs = mm_inputs or None
        tokens = rendered.short_ids if prompt_ids is None else _to_long_tensor(prompt_ids)
        multimodal_cpt = (
            self.training_mode == "cpt" and self.cpt_template == "multimodal" and self.task_type != "seq_cls"
        )
        if self.task_type == "seq_cls":
            loss_mask = torch.zeros_like(tokens)
        elif multimodal_cpt:
            # Defer supervision until template-only separators have been removed.
            loss_mask = torch.zeros_like(tokens) if rendered.postprocessor is not None else None
        elif prompt_ids is None:
            loss_mask = rendered.short_mask
        elif self._sft_adapter is not None and self._sft_adapter.has_image_offsets(mm_inputs):
            loss_mask = self._sft_adapter.expand_loss_mask(rendered.short_ids, rendered.short_mask, tokens, mm_inputs)
        elif precomputed_mask is not None:
            loss_mask = _to_long_tensor(precomputed_mask)
            if loss_mask.shape != tokens.shape:
                raise ValueError("Kimi K3 processor loss mask must match the expanded token sequence.")
        else:
            loss_mask = _expand_loss_mask_via_alignment(
                short_ids=rendered.short_ids,
                short_mask=rendered.short_mask,
                expanded_ids=tokens,
                pad_token_ids=self._pad_token_ids,
                media_token_wrappers=self._minimax_image_wrappers
                or _gemma4_media_token_wrappers(self.tokenizer, self._pad_token_ids)
                or muse_glimmer_media_token_wrappers(self.tokenizer, self._pad_token_ids),
                require_media_wrappers=bool(self._minimax_image_wrappers),
            )
        if not raw_text and self.require_response and self.task_type == "causal_lm" and not raw_text_concat_enabled():
            template_kwargs = _merge_per_sample_kwargs(
                rendered.sample, self.apply_chat_template_kwargs, self.tokenizer
            )
            template = template_kwargs.get("chat_template") or getattr(self.tokenizer, "chat_template", None)
            if (
                is_glm_chat_template(template)
                and not template_kwargs.get("add_generation_prompt")
                and not template_kwargs.get("continue_final_message")
                and not self._chat_template_truncated(rendered, template_kwargs)
            ):
                tokens, loss_mask = self._glm_completion_stop.ensure_supervised(
                    rendered.sample, tokens, loss_mask, self.tokenizer
                )
        if rendered.postprocessor is not None:
            tokens, loss_mask, mm_inputs = rendered.postprocessor.finalize(
                tokens, loss_mask, mm_inputs, self.tokenizer
            )
        if multimodal_cpt:
            # Processors can insert timestamps or delimiters. Mask the final
            # sequence directly, without SFT span alignment.
            loss_mask = mask_cpt_media_tokens(tokens, self.tokenizer, self._pad_token_ids)
        untruncated_tokens = tokens
        prompt_capacity = self.capacity
        if self.task_type == "seq_cls":
            if tokens.numel() == 0:
                raise ValueError(
                    f"Sequence classification row idx={rendered.idx} in {self.source_name!r} produced no prompt tokens"
                )
            prompt_capacity = None if self.capacity is None else self.capacity - 1
            if prompt_capacity is not None and prompt_capacity < 1:
                raise ValueError(
                    f"Sequence classification capacity must leave room for one prompt token and one sentinel; "
                    f"got capacity={self.capacity}"
                )
        result = self._apply_oversize_strategy(
            tokens=tokens,
            loss_mask=loss_mask,
            idx=rendered.idx,
            has_multimodal=mm_inputs is not None,
            capacity_override=prompt_capacity,
        )
        if result is None:
            return None
        tokens, loss_mask = result
        # Causal alignment drops position zero, even if truncation left a target there.
        if (
            not raw_text
            and self.require_response
            and self.task_type == "causal_lm"
            and qwen4_chat_encoder(self.tokenizer) is not None
            and not raw_text_concat_enabled()
            and not loss_mask[1:].any()
        ):
            raise ValueError(f"Qwen4 SFT row {rendered.idx} has no supervised assistant tokens")
        if not raw_text and self._sft_adapter is not None and tokens is not untruncated_tokens:
            self._sft_adapter.validate_truncation(untruncated_tokens, tokens, mm_inputs)
        if self.task_type == "seq_cls":
            sentinel = torch.tensor(
                [self.classification_sentinel_token_id],
                dtype=tokens.dtype,
                device=tokens.device,
            )
            tokens = torch.cat([tokens, sentinel])
            loss_mask = torch.ones(1, dtype=torch.long, device=tokens.device)
        if tokens is not untruncated_tokens and mm_inputs is not None and is_kimi_k3_tokenizer(self.tokenizer):
            image_token_id = self.tokenizer.convert_tokens_to_ids("<|media_pad|>")
            before = int(torch.count_nonzero(untruncated_tokens == image_token_id))
            after = int(torch.count_nonzero(tokens == image_token_id))
            if before != after:
                raise ValueError(
                    f"Kimi K3 SFT sample idx={rendered.idx}: truncation changed the image token count "
                    f"from {before} to {after}, but its image features were retained. "
                    "Increase capacity or use oversize_strategy='skip' to keep image tokens and features aligned."
                )
        n = int(tokens.shape[0])
        if (raw_text or self.training_mode == "cpt") and n < 2:
            raise ValueError(f"CPT row idx={rendered.idx} has fewer than two tokens after truncation")
        mm_inputs, image_refs_descriptor = self._image_transport.split(mm_inputs, rendered, self.source_name)
        return ProcessedSample(
            tokens=tokens,
            loss_mask=loss_mask,
            total_length=n,
            classification_label=rendered.classification_label,
            multimodal_train_inputs=mm_inputs,
            source_idx=rendered.idx,
            dataset_id=self.reader.dataset_id(rendered.idx) if hasattr(self.reader, "dataset_id") else None,
            metric_groups=rendered.metric_groups,
            image_refs_descriptor=image_refs_descriptor,
        )

    def _apply_oversize_strategy(
        self,
        *,
        tokens: torch.Tensor,
        loss_mask: torch.Tensor,
        idx: int,
        has_multimodal: bool,
        capacity_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        capacity = self.capacity if capacity_override is None else capacity_override
        if (
            has_multimodal
            and self.training_mode == "cpt"
            and self._oversize_strategy in ("truncate_left", "truncate_right")
            and capacity is not None
            and tokens.shape[0] > capacity
        ):
            raise ValueError("Truncating multimodal CPT would misalign media inputs; use oversize=skip")
        if (
            self.training_mode == "cpt"
            and self.cpt_template == "qwen3_5"
            and self._oversize_strategy in ("truncate_left", "truncate_right")
            and capacity is not None
            and tokens.shape[0] > capacity
        ):
            tokens_t, mask_t = truncate_qwen3_5_cpt(
                tokens, loss_mask, tokenizer=self.tokenizer, capacity=capacity, strategy=self._oversize_strategy
            )
            logger.warning(
                f"SFTStreamingDataset[oversize={self._oversize_strategy}]: sample idx={idx} "
                f"expanded length {int(tokens.shape[0])} exceeds per-GPU capacity {capacity}; "
                f"truncated to {int(tokens_t.shape[0])} tokens."
            )
            return tokens_t, mask_t
        return apply_oversize_strategy(
            tokens=tokens,
            loss_mask=loss_mask,
            capacity=capacity,
            strategy=self._oversize_strategy,
            custom_fn=self._oversize_custom_fn,
            idx=idx,
            has_multimodal=has_multimodal,
        )


@dataclass
class _RenderedSample:
    idx: int
    sample: CanonicalSample
    short_ids: torch.Tensor
    short_mask: torch.Tensor
    rendered_text: str | None
    total_length: int
    classification_label: torch.Tensor | None
    postprocessor: TemplatePostprocessor | None = None
    processor_kwargs: dict[str, Any] | None = None
    image_refs: list[str] | None = None
    # Inline payload could not be expressed as file references and the
    # pixel_payload fallback is enabled: this sample ships its pixels.
    image_fallback: bool = False
    metric_groups: torch.Tensor | None = None


def _to_long_tensor(ids: Any) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        t = ids
    else:
        t = torch.as_tensor(ids)
    if t.dim() == 2 and t.shape[0] == 1:
        t = t.squeeze(0)
    if t.dim() != 1:
        raise ValueError(f"Expected 1D ids tensor, got shape {tuple(t.shape)}")
    return t.long()


def _gemma4_media_token_wrappers(tokenizer: Any, pad_token_ids: frozenset[int]) -> dict[int, tuple[int, int]]:
    template = getattr(tokenizer, "chat_template", "") or ""
    if "<|turn>" not in template or not hasattr(tokenizer, "convert_tokens_to_ids"):
        return {}
    image_id = tokenizer.convert_tokens_to_ids("<|image|>")
    start_id = tokenizer.convert_tokens_to_ids("<|image>")
    end_id = tokenizer.convert_tokens_to_ids("<image|>")
    if image_id not in pad_token_ids or any(
        token_id is None or token_id == getattr(tokenizer, "unk_token_id", None) for token_id in (start_id, end_id)
    ):
        return {}
    return {image_id: (start_id, end_id)}


def _expand_loss_mask_via_alignment(
    *,
    short_ids: torch.Tensor,
    short_mask: torch.Tensor,
    expanded_ids: torch.Tensor,
    pad_token_ids: frozenset[int],
    media_token_wrappers: dict[int, tuple[int, int] | tuple[int, int, bool]] | None = None,
    require_media_wrappers: bool = False,
) -> torch.Tensor:
    if short_ids.dim() != 1 or short_mask.dim() != 1 or expanded_ids.dim() != 1:
        raise ValueError("Inputs must be 1D tensors")
    if short_ids.shape[0] != short_mask.shape[0]:
        raise ValueError(f"short_ids/short_mask length mismatch: {short_ids.shape[0]} vs {short_mask.shape[0]}")

    s = short_ids.tolist()
    m = short_mask.tolist()
    e = expanded_ids.tolist()
    n_short, n_long = len(s), len(e)
    out = [0] * n_long

    i = j = 0
    while i < n_short and j < n_long:
        s_tok = s[i]
        e_tok = e[j]
        wrapper = (media_token_wrappers or {}).get(s_tok)
        if wrapper is not None and e_tok == wrapper[0]:
            allow_interleaved = len(wrapper) >= 3 and bool(wrapper[2])
            j += 1
            if allow_interleaved:
                saw_media_tok = False
                while j < n_long and e[j] != wrapper[1]:
                    if e[j] == s_tok:
                        saw_media_tok = True
                    j += 1
                if not saw_media_tok or j >= n_long or e[j] != wrapper[1]:
                    raise ValueError("SFT media alignment requires a nonempty media run and matching end token")
            else:
                run_start = j
                while j < n_long and e[j] == s_tok:
                    j += 1
                if j == run_start or j >= n_long or e[j] != wrapper[1]:
                    raise ValueError("SFT media alignment requires a nonempty image run and matching end token")
            j += 1
            i += 1
            continue
        if wrapper is not None and require_media_wrappers:
            raise ValueError("SFT media alignment requires an image start token")
        if s_tok == e_tok and s_tok not in pad_token_ids:
            out[j] = m[i]
            i += 1
            j += 1
            continue
        if s_tok in pad_token_ids and e_tok == s_tok:
            mask_val = m[i]
            while j < n_long and e[j] == s_tok:
                out[j] = mask_val
                j += 1
            i += 1
            continue
        raise ValueError(
            f"SFT alignment failed: short[{i}]={s_tok} vs expanded[{j}]={e_tok} "
            f"(pad_token_ids={sorted(pad_token_ids)}). "
            f"Chat-template tokenizer and processor disagree on a non-multimodal token."
        )

    if i != n_short or j != n_long:
        raise ValueError(
            f"SFT alignment ended early: short {i}/{n_short}, expanded {j}/{n_long}. "
            f"Trailing tokens on one side cannot be matched."
        )
    return torch.tensor(out, dtype=torch.long)


def pack_samples_for_tq(
    samples: list[ProcessedSample],
    force_multimodal_field: bool = False,
    sample_weights: list[float] | None = None,
    *,
    force_image_refs_field: bool = False,
) -> dict | None:
    if not samples:
        return None
    tokens = [s.tokens for s in samples]
    loss_masks = [s.loss_mask for s in samples]
    total_lengths = [s.total_length for s in samples]
    has_mm = force_multimodal_field or any(s.multimodal_train_inputs is not None for s in samples)
    is_classification = any(s.classification_label is not None for s in samples)
    has_pre_shifted_labels = any(s.pre_shifted_labels is not None for s in samples)
    if is_classification and not all(s.classification_label is not None for s in samples):
        raise ValueError("classification labels must be present for every sample in a batch")
    if has_pre_shifted_labels and not all(s.pre_shifted_labels is not None for s in samples):
        raise ValueError("pre-shifted labels must be present for every sample in a batch")
    if is_classification and has_pre_shifted_labels:
        raise ValueError("pre-shifted labels cannot be combined with classification labels")
    if has_pre_shifted_labels:
        for sample in samples:
            assert sample.pre_shifted_labels is not None
            if sample.pre_shifted_labels.shape != sample.tokens.shape or sample.loss_mask.shape != sample.tokens.shape:
                raise ValueError("pre-shifted labels, tokens, and loss mask must have identical shapes")
            if not torch.equal(sample.loss_mask.bool(), sample.pre_shifted_labels.ne(-100)):
                raise ValueError("pre-shifted loss mask must equal labels != -100")
    batch = {
        "tokens": tokens,
        "loss_masks": loss_masks,
        "total_lengths": total_lengths,
        # Megatron data.py uses response_length == total_length to select
        # the SFT loss-mask alignment path; loss_masks carry the actual
        # assistant/function_call token positions.
        "response_lengths": [1] * len(samples) if is_classification else total_lengths,
    }
    if any(s.dataset_id is not None for s in samples):
        if not all(s.dataset_id is not None for s in samples):
            raise ValueError("dataset ids must be present for every sample in a mixture batch")
        batch["dataset_ids"] = [s.dataset_id for s in samples]
    if any(s.metric_groups is not None for s in samples):
        if not all(s.metric_groups is not None for s in samples):
            raise ValueError("metadata group payloads must be present for every sample when enabled")
        batch[METADATA_GROUP_FIELD] = [s.metric_groups for s in samples]
    if is_classification:
        batch["classification_labels"] = [s.classification_label.tolist() for s in samples]
    if has_pre_shifted_labels:
        batch["pre_shifted_labels"] = [s.pre_shifted_labels for s in samples]
    if sample_weights is not None:
        if len(sample_weights) != len(samples):
            raise ValueError(f"sample_weights length must match samples: {len(sample_weights)} != {len(samples)}")
        batch["sample_weights"] = sample_weights
    if has_mm:
        batch["multimodal_train_inputs"] = [s.multimodal_train_inputs for s in samples]
    if force_image_refs_field or any(s.image_refs_descriptor is not None for s in samples):
        batch[SFT_IMAGE_REFS_FIELD] = [s.image_refs_descriptor for s in samples]
    batch_size = len(samples)
    for key, value in batch.items():
        if len(value) != batch_size:
            raise ValueError(f"SFT batch field {key!r} has {len(value)} rows; expected {batch_size}")
    return batch


def pack_planned_samples_for_tq(
    plan: ConsumptionPlan,
    rows: Mapping[int, ProcessedSample],
    *,
    limit: int,
    cp: int,
    ratio: int,
    mbs: int,
    sample_weights: Mapping[int, float] | None = None,
    force_multimodal_field: bool = False,
    force_image_refs_field: bool = False,
) -> tuple[list[list[int]], dict, list[dict]]:
    """Prepare one sealed update from buffered SFT rows indexed by domain ordinal.

    Data and metadata follow flattened rank order. Keep these ordinals distinct
    from any storage-specific keys allocated when publishing the partition.
    """
    lengths = {i: rows[i].total_length for i in plan.lengths}
    assignments, metadata = sealed_assignments(plan, lengths, limit=limit, cp=cp, ratio=ratio, mbs=mbs)
    ids = [i for rank in assignments for i in rank]
    payload = pack_samples_for_tq(
        [rows[i] for i in ids],
        force_multimodal_field=force_multimodal_field,
        force_image_refs_field=force_image_refs_field,
        sample_weights=[sample_weights[i] for i in ids] if sample_weights is not None else None,
    )
    if payload is None:
        raise ValueError("Cannot publish an empty SFT update")
    custom_meta = [dict(total_lengths=lengths[i], sealed_id=i, sealed_count=len(ids), **metadata[i]) for i in ids]
    return assignments, payload, custom_meta


__all__ = [
    "ProcessedSample",
    "SFTStreamingDataset",
    "pack_samples_for_tq",
    "pack_planned_samples_for_tq",
]
