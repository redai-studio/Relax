# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Checkpoint inputs that must share one native SGLang load_weights() call."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable


# Name fragments that SGLang fuses pairwise inside a single load_weights() call:
#   - MLA HF-style : q_a_proj + kv_a_proj_with_mqa -> fused_qkv_a_proj_with_mqa
#   - MLA DSv4     : wq_a + wkv -> wqkv_a
#   - DSv4 comp    : wkv + wgate
_FUSED_PAIR_FRAGMENTS = (
    (".q_a_proj.", ".kv_a_proj_with_mqa."),
    (".attn.wq_a.", ".attn.wkv."),
    (".self_attn.wq_a.", ".self_attn.wkv."),
    (".compressor.wkv.", ".compressor.wgate."),
)
_PAIR_SENTINEL = "\x00"


def _fused_pair_key(name: str) -> str | None:
    """Key both halves by their module, projection family, and tensor
    suffix."""
    for index, pair in enumerate(_FUSED_PAIR_FRAGMENTS):
        for fragment in pair:
            if fragment in name:
                return name.replace(fragment, f"{_PAIR_SENTINEL}{index}{_PAIR_SENTINEL}", 1)
    return None


def match_fused_group(
    name: str, extra_fused_groups: tuple[tuple[str, ...], ...] = ()
) -> tuple[str | None, int, str | None]:
    """Return ``(group_key, required_parts, declared_fragment)`` for a fused
    weight name."""
    matches = [
        (len(fragment), index, fragment)
        for index, group in enumerate(extra_fused_groups)
        for fragment in group
        if fragment in name
    ]
    if matches:
        _, index, fragment = max(matches)
        return (
            name.replace(fragment, f"{_PAIR_SENTINEL}declared:{index}{_PAIR_SENTINEL}", 1),
            len(extra_fused_groups[index]),
            fragment,
        )
    key = _fused_pair_key(name)
    return (key, 2, None) if key is not None else (None, 1, None)


def fusion_groups(
    names: Iterable[str], extra_fused_groups: tuple[tuple[str, ...], ...] = ()
) -> tuple[tuple[str, ...], ...]:
    """Resolve complete loader dependency groups against the native FULL
    directory."""
    pending: dict[str, list[str]] = {}
    required: dict[str, int] = {}
    members: dict[str, set[str]] = {}
    for name in names:
        key, count, fragment = match_fused_group(name, extra_fused_groups)
        if fragment is not None and key is not None:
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
