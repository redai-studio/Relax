# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Merge per-request chat template options using the selected renderer's
thinking switches."""

import inspect
from collections.abc import Mapping
from functools import lru_cache
from typing import Any


THINKING_KEYS = ("thinking_mode", "thinking", "enable_thinking")
_MODE_PAIRS = (("thinking", "chat"), ("enabled", "disabled"))
_OFF_EFFORTS = ("none", "no_think", "off")
_ON_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")


def native_generation_prompt(
    tokenizer: Any, messages: list[dict], **options: Any
) -> tuple[str, list[int], list[int]] | None:
    """Return display text, exact prompt IDs and image order when the
    checkpoint supports them."""
    encoder = getattr(tokenizer, "__dict__", {}).get("relax_generation_encoder")
    if encoder is None or options.get("chat_template") is not None:
        return None
    return encoder(tokenizer, messages, **options)


def encode_generation_ids(tokenizer: Any, messages: list[dict], **options: Any) -> list[int]:
    """Encode a judge prompt for /generate, including models with native
    control-token boundaries."""
    native = native_generation_prompt(tokenizer, messages, **options)
    if native is not None:
        return native[1]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **options)
    if isinstance(ids, list):
        return ids
    return list(ids["input_ids"]) if hasattr(ids, "__getitem__") and "input_ids" in ids else list(ids)


@lru_cache(maxsize=64)
def _template_switches(template: str) -> tuple[tuple[str, ...], tuple[str, str] | None]:
    from jinja2 import TemplateError, meta, nodes
    from transformers.utils.chat_template_utils import _compile_jinja_template

    try:
        ast = _compile_jinja_template(template).environment.parse(template)
        variables = meta.find_undeclared_variables(ast)
    except TemplateError:
        # Some native encoders expose a display template or use custom
        # Jinja extensions. The renderer owns validation in that case.
        return (), None
    keys = tuple(key for key in THINKING_KEYS if key in variables)
    # Enum spellings belong to the template. Inspect its comparisons with
    # thinking_mode, excluding comments, message text and unrelated literals.
    if "thinking_mode" in keys:
        for comparison in ast.find_all(nodes.Compare):
            if any(name.name == "thinking_mode" for name in comparison.find_all(nodes.Name)):
                literals = [node.value for node in comparison.find_all(nodes.Const)]
                for pair in _MODE_PAIRS:
                    if any(value in literals for value in pair):
                        return keys, pair
    return keys, None


@lru_cache(maxsize=64)
def _python_switches(method: Any) -> tuple[str, ...]:
    if method is None:
        return ()
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return ()
    return tuple(key for key in THINKING_KEYS if key in parameters)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    for on, off in _MODE_PAIRS:
        if value in (on, off):
            return value == on
    return None


def merge_chat_template_kwargs(
    defaults: Mapping[str, Any] | None,
    overrides: Mapping[str, Any] | None,
    *,
    tokenizer: Any = None,
    tools: list | None = None,
    thinking_key: str | None = None,
) -> dict[str, Any]:
    """Use switches from the most specific source, preserving native precedence
    within that source."""
    defaults = defaults or {}
    overrides = overrides or {}
    merged = {**defaults, **overrides}
    if not any(key in merged for key in THINKING_KEYS):
        return merged

    switches = {key: overrides[key] for key in THINKING_KEYS if overrides.get(key) is not None}
    if switches and "reasoning_effort" not in overrides and "reasoning_effort" in defaults:
        # Native encoders can reject e.g. thinking=False together with high
        # effort. Keep compatible intensity and validate same-source options natively.
        intents = {_as_bool(value) for value in switches.values()}
        effort = defaults["reasoning_effort"]
        if (intents == {False} and effort in _ON_EFFORTS) or (intents == {True} and effort in _OFF_EFFORTS):
            merged.pop("reasoning_effort")
    if not switches:
        switches = {key: defaults[key] for key in THINKING_KEYS if defaults.get(key) is not None}
    for key in THINKING_KEYS:
        merged.pop(key, None)
    if not switches:
        return merged

    native = (thinking_key,) if thinking_key else ()
    mode_pair = None
    if not native and tokenizer is not None:
        template = merged.get("chat_template")
        get_template = getattr(tokenizer, "get_chat_template", None)
        if get_template is not None:
            try:
                template = get_template(chat_template=template, tools=tools)
            except ValueError:
                # Python-native tokenizers can have no configured Jinja template.
                if template is not None:
                    raise
        elif template is None:
            template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, str):
            native, mode_pair = _template_switches(template)
        if not native:
            native = _python_switches(getattr(type(tokenizer), "apply_chat_template", None))

    if not native:
        return {**merged, **switches}
    supplied = {key: switches[key] for key in native if key in switches}
    if supplied:
        # Known binary modes can use different spellings in different
        # templates. Leave native third modes (e.g. adaptive) untouched.
        enabled = _as_bool(supplied.get("thinking_mode"))
        if enabled is not None and mode_pair:
            supplied["thinking_mode"] = mode_pair[0] if enabled else mode_pair[1]
        return {**merged, **supplied}

    # All supplied aliases are foreign to this renderer. Only translate
    # when they express one intent; there is no native precedence to apply.
    intents = {_as_bool(value) for value in switches.values()}
    if None in intents or len(intents) != 1:
        raise ValueError(f"Cannot translate thinking switches for this chat template: {switches}")
    enabled = intents.pop()
    for key in native:
        if key != "thinking_mode":
            return {**merged, key: enabled}
    if mode_pair is None:
        mode_pair = next((pair for pair in _MODE_PAIRS if defaults.get("thinking_mode") in pair), None)
    if mode_pair is None:
        raise ValueError("Cannot infer this template's thinking_mode values; supply its native thinking_mode")
    return {**merged, "thinking_mode": mode_pair[0] if enabled else mode_pair[1]}
