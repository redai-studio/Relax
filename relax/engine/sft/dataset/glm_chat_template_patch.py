# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Adapt GLM-5.3-Flash's native template for explicit non-thinking requests."""

import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample


_NATIVE_GATE = "{%- if (not clear_thinking or loop.index0 > ns.last_user_index) and reasoning_content is defined -%}"
_PLAIN_GATE = "{%- if enable_thinking is false -%}{{- '</think>' -}}" + _NATIVE_GATE.replace("if ", "elif ", 1)
_NATIVE_CUE = "<|assistant|>{{- '<think>' -}}"
_MODE_CUE = "<|assistant|>{{- '</think>' if enable_thinking is false else '<think>' -}}"
_DYNAMIC_HEADER = re.compile(r"""['"]<\|['"]\s*~[^~]*(?:\.role|\[\s*['"]role['"]\s*\])\s*~\s*['"]\|>""")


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

    resolved = dict(kwargs)
    # The mixed dataset uses the legacy key. Only import its boolean switch,
    # leaving recipe-level reasoning_effort and other options alone.
    per_sample = sample.metadata.get("apply_chat_template_kwargs") or {}
    legacy = sample.metadata.get("chat_template_kwargs")
    if "enable_thinking" not in per_sample and isinstance(legacy, Mapping) and "enable_thinking" in legacy:
        resolved["enable_thinking"] = legacy["enable_thinking"]
    validate_glm53_enable_thinking(resolved)

    return TemplatePatchResult(template=patched, kwargs=resolved, patch_name="glm53_thinking")
