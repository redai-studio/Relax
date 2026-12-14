# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Adapt native GLM-5.3 templates for SFT rendering and media alignment."""

import re
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample
from relax.utils.chat_template import merge_chat_template_kwargs


_NATIVE_GATE = "{%- if (not clear_thinking or loop.index0 > ns.last_user_index) and reasoning_content is defined -%}"
_PLAIN_GATE = "{%- if enable_thinking is false -%}{{- '</think>' -}}" + _NATIVE_GATE.replace("if ", "elif ", 1)
_NATIVE_CUE = "<|assistant|>{{- '<think>' -}}"
_MODE_CUE = "<|assistant|>{{- '</think>' if enable_thinking is false else '<think>' -}}"
_DYNAMIC_HEADER = re.compile(r"""['"]<\|['"]\s*~[^~]*(?:\.role|\[\s*['"]role['"]\s*\])\s*~\s*['"]\|>""")
_MEDIA_EMIT = re.compile(r"{{- emit_(?:image|video|audio)\(\) -}}")
_MEDIA_MARKER = re.compile(r"\x00relax-glm-media:(\d+)\x00")
_MEDIA_FIELDS = {"image": "images", "video": "videos", "audio": "audios"}


def is_glm_chat_template(template: object) -> bool:
    return isinstance(template, str) and (
        ("<|assistant|>" in template and "<|user|>" in template) or bool(_DYNAMIC_HEADER.search(template))
    )


@lru_cache(maxsize=32)
def patch_glm53_thinking_template(template: str) -> str | None:
    """Share the same non-thinking cue between SFT and generation prompts."""
    if "effective_reasoning_effort" not in template or "<|user|>" not in template:
        return None
    if _NATIVE_GATE in template and _NATIVE_CUE in template:
        return template.replace(_NATIVE_GATE, _PLAIN_GATE).replace(_NATIVE_CUE, _MODE_CUE)
    if _PLAIN_GATE in template and _MODE_CUE in template:
        return template
    return None


def validate_glm53_enable_thinking(kwargs: Mapping[str, Any]) -> None:
    if "enable_thinking" in kwargs and not isinstance(kwargs["enable_thinking"], bool):
        raise ValueError("GLM-5.3-Flash enable_thinking must be true or false")


def try_patch_glm53_chat_template(
    sample: CanonicalSample,
    template: str | None,
    kwargs: Mapping[str, Any],
) -> TemplatePatchResult | None:
    if not isinstance(template, str) or (patched := patch_glm53_thinking_template(template)) is None:
        return None

    # The mixed dataset uses the legacy key. Only import its boolean switch,
    # leaving recipe-level reasoning_effort and other options alone.
    per_sample = sample.metadata.get("apply_chat_template_kwargs") or {}
    legacy = sample.metadata.get("chat_template_kwargs")
    if isinstance(legacy, Mapping) and "enable_thinking" in legacy:
        kwargs = {**kwargs, "enable_thinking": legacy["enable_thinking"]}
    # The patched template introduces this switch even when the checkpoint Jinja does not declare it.
    resolved = merge_chat_template_kwargs(kwargs, per_sample, thinking_key="enable_thinking")
    validate_glm53_enable_thinking(resolved)

    return TemplatePatchResult(template=patched, kwargs=resolved, patch_name="glm53_thinking")


@lru_cache(maxsize=32)
def _mark_media_emissions(template: str) -> str:
    return _MEDIA_EMIT.sub(r"\g<0>{{- item.relax_media_marker | default('') -}}", template)


def has_reorderable_tool_media(sample: CanonicalSample) -> bool:
    # Reordering cannot change the input of a media type represented only once.
    return (
        max(len(sample.images or []), len(sample.videos or []), len(sample.audios or [])) >= 2
        and sum(message.role == "tool" and message.tool_call_id is not None for message in sample.messages) >= 2
    )


def align_glm_tool_media(
    sample: CanonicalSample,
    messages: list[dict[str, Any]],
    *,
    tokenizer: Any,
    template_kwargs: dict[str, Any],
    rendered_text: str,
) -> CanonicalSample:
    """Follow the template's rendering order for tool media."""
    template = template_kwargs.get("chat_template") or getattr(tokenizer, "chat_template", None)
    if not has_reorderable_tool_media(sample) or not is_glm_chat_template(template):
        return sample
    marked_template = _mark_media_emissions(template)
    if marked_template == template:
        return sample

    tagged_messages = []
    sources: list[tuple[str, Any]] = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            tagged_content = []
            for part in content:
                if isinstance(part, dict) and (kind := part.get("type")) in _MEDIA_FIELDS and kind in part:
                    part = {**part, "relax_media_marker": f"\x00relax-glm-media:{len(sources)}\x00"}
                    sources.append((kind, part[kind]))
                tagged_content.append(part)
            message = {**message, "content": tagged_content}
        tagged_messages.append(message)

    probe = tokenizer.apply_chat_template(
        tagged_messages,
        **{**template_kwargs, "tools": sample.tools, "tokenize": False, "chat_template": marked_template},
    )
    order = [int(match[1]) for match in _MEDIA_MARKER.finditer(probe)]
    if _MEDIA_MARKER.sub("", probe) != rendered_text or sorted(order) != list(range(len(sources))):
        raise ValueError(
            f"Cannot align media with rendered GLM tool results for SFT row {sample.metadata['row_index']}"
        )

    aligned: dict[str, list[Any]] = {field: [] for field in _MEDIA_FIELDS.values()}
    for index in order:
        kind, source = sources[index]
        aligned[_MEDIA_FIELDS[kind]].append(source)
    if any(len(items) != len(getattr(sample, field) or []) for field, items in aligned.items()):
        raise ValueError(f"Rendered GLM media count differs from SFT row {sample.metadata['row_index']}")
    return replace(sample, **aligned)
