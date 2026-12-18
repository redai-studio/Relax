# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Hy4 base omits role delimiters, which lets BPE merges straddle the loss
boundary."""

from collections.abc import Mapping
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import HAS_GENERATION_MARKER, TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample


HY4_LEARN = "_relax_hy4_learn"


def try_patch_hy4_chat_template(
    sample: CanonicalSample, template: str | None, kwargs: Mapping[str, Any]
) -> TemplatePatchResult | None:
    roles = "set no_user_assistant_token = true"
    if (
        not template
        or (roles not in template and "set no_user_assistant_token = false" not in template)
        or "set no_think_token = true" not in template
        or "<｜hy_Assistant{}｜>" not in template
        or HAS_GENERATION_MARKER(template)
    ):
        return None
    header = "{{- assistant_token }}"
    end = "{%- set prev_ns.is_tool = false %}"
    before, marker, tail = template.replace(roles, "set no_user_assistant_token = false").partition(header)
    reply, close, rest = tail.partition(end)
    if not marker or not close or "{{- content + eos_token }}" not in reply:
        raise ValueError("Unrecognized Hy4 base response boundary")
    if any(m.role not in ("user", "system", "assistant") for m in sample.messages):
        raise ValueError("Hy4 base SFT currently supports system, user and assistant text turns")
    patched = (
        "{%- set hy4_turn = namespace(i=0) -%}" + before + marker + "{%- set hy4_reply -%}" + reply + "{%- endset -%}"
        "{%- if _relax_hy4_learn[hy4_turn.i] -%}{%- generation -%}{{ hy4_reply }}{%- endgeneration -%}"
        "{%- else -%}{{ hy4_reply }}{%- endif -%}{%- set hy4_turn.i = hy4_turn.i + 1 -%}" + close + rest
    )
    learn = [m.learn for m in sample.messages if m.role == "assistant"]
    return TemplatePatchResult(
        patched, {**kwargs, "is_training": True, "raw_last_assistant": False, HY4_LEARN: learn}, "hy4_base"
    )
