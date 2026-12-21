# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native DeepSeek-V4.1 SFT and generation inputs from a trusted local
checkpoint."""

from __future__ import annotations

import io
import os
import runpy
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from relax.utils.chat_template import merge_chat_template_kwargs


if TYPE_CHECKING:
    import torch

    from relax.engine.sft.dataset.sample import CanonicalSample


def load_tokenizer(name_or_path: str, config: dict, **kwargs: Any) -> Any:
    from transformers import AutoTokenizer

    from .configuration import register_hf_config

    register_hf_config()
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
    if kwargs.get("trust_remote_code") and (Path(name_or_path) / "encoding/encoding.py").is_file():
        tokenizer.relax_generation_encoder = partial(_encode_generation_prompt, os.path.abspath(name_or_path))
    if config.get("model_type") == "deepseek_v41" and config.get("vision_config") and kwargs.get("trust_remote_code"):
        tokenizer.relax_sft_adapter = DeepSeekV41SFTAdapter(
            os.path.abspath(name_or_path), int(config["image_token_id"])
        )
    return tokenizer


def load_processor(name_or_path: str, config: dict, **kwargs: Any) -> DeepSeekV41Processor | None:
    if config.get("model_type") != "deepseek_v41" or not config.get("vision_config"):
        return None
    if not kwargs.get("trust_remote_code"):
        raise ValueError("The DeepSeek-V4.1 processor uses checkpoint code; set trust_remote_code=True")
    from relax.utils.data.processing_utils import load_tokenizer

    return DeepSeekV41Processor(load_tokenizer(name_or_path, **kwargs), config)


_reference_lock = Lock()


@lru_cache(maxsize=8)
def _reference(model_dir: str, source: str) -> SimpleNamespace:
    path = Path(model_dir) / source
    if not path.is_file():
        raise FileNotFoundError(f"DeepSeek-V4.1 multimodal checkpoint is missing {path}")
    # run_path temporarily registers a module; simultaneous cold starts must not replace it.
    with _reference_lock:
        return SimpleNamespace(**runpy.run_path(str(path), run_name=f"_relax_deepseek_v41_{path.stem}"))


class _AnnotatedPrompt(str):
    """Keep control spans pickleable across processor workers.

    The checkpoint's class lives in run_path.
    """

    special_spans: tuple[tuple[int, int], ...]


def _reasoning_effort(options: dict) -> str | int | None:
    effort = options.get("reasoning_effort")
    if isinstance(effort, str):
        # The Jinja template accepts OpenAI aliases in addition to the checkpoint's low/high/max.
        return {"none": "high", "minimal": "low", "medium": "high", "xhigh": "high"}.get(effort, effort)
    return effort


def _encode_generation_prompt(
    model_dir: str, tokenizer: Any, messages: list[dict], *, tools: list[dict] | None = None, **options: Any
) -> tuple[str, list[int], list[int]] | None:
    enc = _reference(model_dir, "encoding/encoding.py")
    if not hasattr(enc, "tokenize_prompt"):
        return None  # 1017 uses the Hugging Face template.

    from relax.engine.sft.dataset.deepseek_chat_template_patch import resolve_v41_thinking_mode

    # GenRM passes template options directly, without rollout's per-sample merge.
    options = merge_chat_template_kwargs({}, options, tokenizer=tokenizer, tools=tools)
    mode = resolve_v41_thinking_mode(options)
    if mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid DeepSeek-V4.1 thinking_mode: {mode!r}")
    normalized = [dict(message) for message in messages]
    if tools:
        if not normalized or normalized[0]["role"] != "system":
            normalized.insert(0, {"role": "system", "content": ""})
        if not normalized[0].get("tools"):
            normalized[0]["tools"] = tools

    image_count = 0
    for msg in normalized:
        if msg.get("tools"):
            msg["tools"] = [
                tool if "function" in tool else {"type": "function", "function": tool} for tool in msg["tools"]
            ]
        if msg["role"] == "assistant" and msg.get("reasoning_content") is None and msg.get("thinking") is not None:
            msg["reasoning_content"] = msg["thinking"]
        content = msg.get("content")
        if isinstance(content, list):
            # Keep PIL images and encoded bytes out of the checkpoint's message copies.
            parts = []
            for part in content:
                if part.get("type") in ("image", "image_url"):
                    parts.append({"type": "image_url", "image_url": {"url": str(image_count)}})
                    image_count += 1
                else:
                    parts.append(part)
            msg["content"] = parts

    prompt, media = enc.encode_messages(
        normalized,
        thinking_mode=mode,
        drop_thinking=options.get("drop_thinking", not options.get("preserve_thinking", False)),
        reasoning_effort=_reasoning_effort(options),
        return_multi_modal_data=True,
    )
    ids = enc.tokenize_prompt(prompt, tokenizer)
    return str(prompt), ids, [int(image["url"]) for image in media["images"]]


def render_conversation(
    model_dir: str,
    messages: list[dict],
    tools: list[dict] | None,
    options: dict,
    *,
    ignore_empty_think: bool = False,
    mask_reasoning: bool = False,
) -> tuple[str, list[tuple[int, int]], list[int]]:
    """Use the reference's message boundaries and return supervised spans and
    image order."""
    from relax.engine.sft.dataset.deepseek_chat_template_patch import (
        resolve_v41_thinking_mode,
        split_embedded_thinking,
    )

    enc = _reference(model_dir, "encoding/encoding.py")
    mode = resolve_v41_thinking_mode(options)
    effort = _reasoning_effort(options)
    drop = options.get("drop_thinking", not options.get("preserve_thinking", True)) and not tools
    normalized = []
    image_count = 0
    for message in messages:
        msg = dict(message)
        if msg["role"] == "function_call":
            msg["role"] = "assistant"
        content = msg.get("content") or ""
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] in ("image", "image_url"):
                    if msg["role"] not in ("user", "tool"):
                        raise ValueError(f"DeepSeek-V4.1 cannot insert images in a {msg['role']} message")
                    # Let the official encoder reorder parallel tool results, without copying media bytes.
                    parts.append({"type": "image_url", "image_url": {"url": str(image_count)}})
                    image_count += 1
                elif part["type"] == "text":
                    parts.append(part)
                else:
                    raise ValueError(f"Unsupported DeepSeek-V4.1 content type: {part['type']}")
            if msg["role"] == "user":
                # merge_tool_messages reads structured user turns from content_blocks.
                msg["content_blocks"] = parts
                content = ""
            elif msg["role"] == "tool":
                content = parts
            else:
                content = "".join(part["text"] for part in parts)
        if msg["role"] == "assistant" and msg.get("reasoning_content") is None:
            reasoning, content = split_embedded_thinking(content)
            if reasoning is not None:
                msg["reasoning_content"] = reasoning
        if mode == "chat" and msg.get("reasoning_content"):
            raise ValueError("DeepSeek-V4.1 SFT with assistant reasoning requires thinking_mode='thinking'")
        msg["content"] = content
        enc._validate_no_image_sp_tokens(msg)
        normalized.append(msg)
    if tools:
        if not normalized or normalized[0]["role"] != "system":
            normalized.insert(0, {"role": "system", "content": ""})
        normalized[0]["tools"] = tools
    merged = enc.sort_tool_results_by_call_order(enc.merge_tool_messages(normalized))
    processed, media = enc.process_image_messages(merged)
    drop = drop and not any(msg.get("tools") for msg in processed)
    if mode == "thinking" and drop:
        processed = enc._drop_thinking_messages(processed)
    last_user_with_dropped_history = enc.find_last_user_index(processed) if mask_reasoning and drop else -1
    annotated = hasattr(enc, "tokenize_prompt")
    text_parts = [enc._special(enc.bos_token) if annotated else enc.bos_token]
    offset = len(enc.bos_token)
    spans = []
    for i, msg in enumerate(processed):
        part = enc.render_message(i, processed, thinking_mode=mode, drop_thinking=drop, reasoning_effort=effort)
        if msg["role"] == "assistant" and msg.get("learn"):
            start = offset
            if (
                mask_reasoning
                and mode == "thinking"
                and i > last_user_with_dropped_history
                and (i == 0 or processed[i - 1].get("task") is None)
            ):
                # The opener belongs to the previous turn. The encoder keeps the reasoning and closer in this turn.
                prefix = (
                    enc.thinking_template.format(reasoning_content=msg.get("reasoning_content") or "")
                    + enc.thinking_end_token
                )
                start += part.index(prefix) + len(prefix)
            elif (
                ignore_empty_think
                and not msg.get("reasoning_content")
                and part.startswith(enc.thinking_end_token)
                and (not annotated or (0, len(enc.thinking_end_token)) in part.special_spans)
            ):
                start += len(enc.thinking_end_token)
            spans.append((start, offset + len(part)))
        offset += len(part)
        text_parts.append(part)
    order = [int(item["url"]) for item in media]
    if sorted(order) != list(range(image_count)):
        raise ValueError("DeepSeek-V4.1 renderer lost or duplicated an image")
    if annotated:
        prompt = enc._join_prompts(text_parts)
        text = _AnnotatedPrompt(prompt)
        text.special_spans = prompt.special_spans
        return text, spans, order
    return "".join(text_parts), spans, order


def _tokenize_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    if not isinstance(text, _AnnotatedPrompt):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return encoded["input_ids"], encoded["offset_mapping"]

    # 1214's tokenize_prompt only returns IDs. Keep the same literal BPE runs and recover their
    # character offsets so that a special-token spelling in message text stays ordinary text.
    enc = _reference(tokenizer.relax_sft_adapter.model_dir, "encoding/encoding.py")
    backend = tokenizer.backend_tokenizer
    plain, special_ids = enc._literal_tokenizer(
        backend, backend.get_vocab_size(with_added_tokens=False), len(backend.get_added_tokens_decoder())
    )
    ids, offsets = [], []
    cursor = 0
    for start, end in (*text.special_spans, (len(text), len(text))):
        if cursor < start:
            literal = plain.encode(text[cursor:start], add_special_tokens=False)
            ids.extend(literal.ids)
            offsets.extend((cursor + a, cursor + b) for a, b in literal.offsets)
        if start < end:
            ids.append(special_ids[text[start:end]])
            offsets.append((start, end))
        cursor = end
    return ids, offsets


def compact_ids_and_mask(tokenizer: Any, text: str, spans: list[tuple[int, int]]) -> tuple[Any, Any]:
    """Tokenize the complete prompt once; BPE segmentation can depend on
    adjacent text."""
    import torch

    ids, offsets = _tokenize_with_offsets(tokenizer, text)
    starts = [left for left, _ in spans]
    mask = []
    for left, right in offsets:
        idx = bisect_right(starts, left) - 1
        mask.append(int(idx >= 0 and left < right <= spans[idx][1]))
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


@dataclass(frozen=True)
class DeepSeekV41SFTAdapter:
    model_dir: str
    image_token_id: int

    def render(
        self,
        sample: CanonicalSample,
        *,
        tokenizer: Any,
        idx: int,
        apply_chat_template_kwargs: dict | None,
        last_turn_only: bool,
        ignore_empty_think: bool,
        mask_reasoning: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, str | None]:
        from relax.engine.sft.dataset.raw_text import raw_text_concat_enabled

        text = None
        if raw_text_concat_enabled():
            from relax.engine.sft.dataset.chat_template import render_with_loss_mask

            short_ids, short_mask = render_with_loss_mask(
                sample,
                tokenizer=tokenizer,
                apply_chat_template_kwargs=apply_chat_template_kwargs,
                last_turn_only=last_turn_only,
                ignore_empty_think=ignore_empty_think,
                mask_reasoning=mask_reasoning,
            )
        else:
            # The native encoder uses the checkpoint's format even when a Jinja override is supplied.
            sample_kwargs = sample.metadata.get("apply_chat_template_kwargs") or {}
            options = merge_chat_template_kwargs(
                apply_chat_template_kwargs,
                {**sample_kwargs, "chat_template": None},
                tokenizer=tokenizer,
                tools=sample.tools,
            )
            last_user = max((i for i, msg in enumerate(sample.messages) if msg.role == "user"), default=-1)
            messages = [
                {**vars(msg), "learn": msg.learn and (not last_turn_only or i > last_user)}
                for i, msg in enumerate(sample.messages)
            ]
            text, spans, order = render_conversation(
                self.model_dir,
                messages,
                sample.tools,
                options,
                ignore_empty_think=ignore_empty_think,
                mask_reasoning=mask_reasoning,
            )
            short_ids, short_mask = compact_ids_and_mask(tokenizer, text, spans)
            images = sample.images or []
            if len(order) != len(images):
                raise ValueError(
                    f"DeepSeek-V4.1 sample {idx} has {len(order)} image references for {len(images)} images"
                )
            sample.images = [images[i] for i in order] or None
        image_slots = int(short_ids.eq(self.image_token_id).sum())
        if image_slots != len(sample.images or []):
            raise ValueError(
                f"DeepSeek-V4.1 sample {idx} has {image_slots} image slots for {len(sample.images or [])} images"
            )
        return short_ids, short_mask, text

    @staticmethod
    def has_image_offsets(mm_inputs: dict | None) -> bool:
        return mm_inputs is not None and "image_spans" in mm_inputs

    @staticmethod
    def expand_loss_mask(
        short_ids: torch.Tensor, short_mask: torch.Tensor, tokens: torch.Tensor, mm_inputs: dict
    ) -> torch.Tensor:
        return expand_sft_mask(short_ids, short_mask, tokens, mm_inputs["image_spans"])

    def validate_truncation(self, before: torch.Tensor, after: torch.Tensor, mm_inputs: dict | None) -> None:
        if self.has_image_offsets(mm_inputs) and before is not after and not before.equal(after):
            raise ValueError("DeepSeek-V4.1 SFT truncation would invalidate image offsets; use oversize skip")


class DeepSeekV41Processor:
    relax_image_mode_before_ipc = "RGB"
    relax_uses_native_image_size = True

    def __init__(self, tokenizer: Any, config: dict) -> None:
        self.tokenizer = tokenizer
        self.image_token_id = int(config["image_token_id"])
        vision = config["vision_config"]
        self.image_processor = SimpleNamespace(
            patch_size=vision["patch_size"],
            vision_patch_size=vision["patch_size"],
            vision_downsample_ratio=vision["downsample_ratio"],
            vision_min_pixels=vision["min_pixels"],
            vision_max_n_token=vision["max_image_tokens"],
            vision_max_wh_ratio=vision.get("max_wh_ratio"),
        )

    def _encode(self, text: str) -> list[int]:
        if isinstance(text, _AnnotatedPrompt):
            enc = _reference(self.tokenizer.relax_sft_adapter.model_dir, "encoding/encoding.py")
            return enc.tokenize_prompt(enc._Prompt(str(text), text.special_spans), self.tokenizer)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prompt_token_count(self, text: str, images: list) -> int:
        ref = _reference(self.tokenizer.relax_sft_adapter.model_dir, "inference/image_processor.py")
        tokens = self._encode(text)
        if tokens.count(self.image_token_id) != len(images):
            raise ValueError("DeepSeek-V4.1 rendered image slots and media count disagree")
        length = len(tokens) - len(images)
        for image in images:
            h, w, _, _ = ref.plan_image_grid(*image.size, self.image_processor)
            length += ref.num_image_tokens(h, w)
        return length

    def __call__(
        self,
        text: str | None = None,
        images: list | None = None,
        *,
        input_ids: list[int] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        import torch

        if kwargs.get("videos") or kwargs.get("audio") or kwargs.get("audios"):
            raise ValueError("DeepSeek-V4.1 preprocessing accepts images and text only")
        ref = _reference(self.tokenizer.relax_sft_adapter.model_dir, "inference/image_processor.py")
        image_list = [] if images is None else images
        if input_ids is None:
            if text is None:
                raise ValueError("DeepSeek-V4.1 requires text or input_ids")
            input_ids = self._encode(text)
        compact = input_ids
        slots = [i for i, token in enumerate(compact) if token == self.image_token_id]
        if len(slots) != len(image_list):
            raise ValueError(f"DeepSeek-V4.1 prompt contains {len(slots)} image slots for {len(image_list)} images")
        pixels, grids, spans = [], [], []
        expanded = []
        cursor = 0
        for pos, image in zip(slots, image_list, strict=True):
            # The shared worker supplies decoded PIL images. PNG preserves their RGB pixels.
            with io.BytesIO() as buffer:
                rgb = image if image.mode == "RGB" else image.convert("RGB")
                rgb.save(buffer, format="PNG", compress_level=0)
                patches, h, w, llm_h, llm_w = ref.load_image({"data": buffer.getvalue()}, self.image_processor)
            count = ref.num_image_tokens(llm_h, llm_w)
            expanded.extend(compact[cursor:pos])
            spans.append((len(expanded), count))
            expanded.extend([self.image_token_id] * count)
            pixels.append(patches)
            grids.append((h, w))
            cursor = pos + 1
        expanded.extend(compact[cursor:])
        result = {"input_ids": torch.tensor([expanded], dtype=torch.long)}
        if pixels:
            result.update(
                pixel_values=torch.cat(pixels),
                image_grid_hws=torch.tensor(grids, dtype=torch.long),
                image_spans=torch.tensor(spans, dtype=torch.long),
            )
        return result


def expand_sft_mask(compact: Any, mask: Any, expanded: Any, spans: Any) -> Any:
    """Check sample-local image replacements and keep all image positions out
    of SFT loss."""
    import torch

    collapsed = expanded.tolist()
    counts = [1] * compact.numel()
    for start, length in reversed(spans.tolist()):
        if length < 1 or start < 0 or start + length > len(collapsed):
            raise ValueError(f"Invalid DeepSeek-V4.1 image span {(start, length)}")
        if any(token != collapsed[start] for token in collapsed[start : start + length]):
            raise ValueError("DeepSeek-V4.1 image span contains a text token")
        collapsed[start : start + length] = [collapsed[start]]
    if collapsed != compact.tolist():
        raise ValueError("DeepSeek-V4.1 compact and expanded token sequences disagree")
    extra = 0
    for start, length in spans.tolist():
        pos = start - extra
        if mask[pos]:
            raise ValueError("DeepSeek-V4.1 image occurs inside assistant supervision")
        counts[pos] = length
        extra += length - 1
    return torch.repeat_interleave(mask, torch.tensor(counts), output_size=expanded.numel())
