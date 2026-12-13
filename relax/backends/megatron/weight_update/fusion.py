# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Checkpoint inputs that must share one native loader invocation."""

from collections.abc import Iterable


# Name fragments that SGLang fuses pairwise inside a single load_weights() call,
# so both halves must land in the same sync chunk:
#   - MLA HF-style : q_a_proj + kv_a_proj_with_mqa -> fused_qkv_a_proj_with_mqa
#   - MLA DSv4-native: wq_a + wkv -> wqkv_a (deepseek_v4.py `fuse_wqa_wkv`)
#   - DSv4 compressor: wkv + wgate (deepseek_v4.py COMPRESSOR_PART)
# Each of those asserts its pending-pair cache is empty when the call ends.
#
# Matching replaces the fragment with a sentinel, so the REST of the name -- the
# `.weight` vs `.weight_scale_inv` tail included -- becomes the pairing key. That
# matters: quantize_params_fp8 emits weight and scale adjacently, so keying on a
# stripped suffix alone would pair wq_a.weight with wq_a.weight_scale_inv instead
# of with its wkv counterpart.
#
# Native checkpoints spell the attention module "attn"; SGLang also accepts
# its HF spelling "self_attn". Other WKV projections can be standalone.
_FUSED_PAIR_FRAGMENTS = (
    (".q_a_proj.", ".kv_a_proj_with_mqa."),
    (".attn.wq_a.", ".attn.wkv."),
    (".self_attn.wq_a.", ".self_attn.wkv."),
    (".compressor.wkv.", ".compressor.wgate."),
)
_PAIR_SENTINEL = "\x00"


def _fused_pair_key(name: str) -> str | None:
    """Key both halves by their module, projection family and tensor suffix."""
    for index, pair in enumerate(_FUSED_PAIR_FRAGMENTS):
        for fragment in pair:
            if fragment in name:
                return name.replace(fragment, f"{_PAIR_SENTINEL}{index}{_PAIR_SENTINEL}", 1)
    return None


def fusion_groups(
    names: Iterable[str], extra_fused_groups: tuple[tuple[str, ...], ...] = ()
) -> tuple[tuple[str, ...], ...]:
    """Resolve complete loader dependencies against the native FULL directory.

    A singleton built-in match can be an unfused model (for example MLA without
    Q LoRA). Explicit model declarations require every declared member.
    """
    pending: dict[str, list[str]] = {}
    required: dict[str, int] = {}
    members: dict[str, set[str]] = {}
    for name in names:
        key = _fused_pair_key(name)
        count = 2
        matches = [
            (len(fragment), index, fragment)
            for index, group in enumerate(extra_fused_groups)
            for fragment in group
            if fragment in name
        ]
        if matches:
            _, index, fragment = max(matches)
            key = name.replace(fragment, f"{_PAIR_SENTINEL}declared:{index}{_PAIR_SENTINEL}", 1)
            count = len(extra_fused_groups[index])
            seen = members.setdefault(key, set())
            if fragment in seen:
                raise ValueError(f"Duplicate member of a declared fused weight group: {name}")
            seen.add(fragment)
        if key is not None:
            pending.setdefault(key, []).append(name)
            required[key] = count
    result = []
    for key, group in pending.items():
        if len(group) != required[key]:
            if key in members:
                raise ValueError(f"Incomplete declared fused weight group: {group}")
            continue
        result.append(tuple(sorted(group)))
    return tuple(sorted(result))
