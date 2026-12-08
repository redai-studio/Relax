# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Extract a complete score object from GenRM text."""

from __future__ import annotations

import json
import re


_FINAL_MARKERS = ("</think>", "<|channel|>final<|message|>")
_REASONING_MARKERS = ("<think>", "<|channel|>analysis<|message|>")
_FINAL_MARKER = re.compile("|".join(map(re.escape, _FINAL_MARKERS)))
_MARKER = re.compile("|".join(map(re.escape, (*_FINAL_MARKERS, *_REASONING_MARKERS))))
_BOUNDARY = re.compile(_MARKER.pattern + r"|[{\[]")
_JSON_CONTAINER = re.compile(r'\{\s*["}]|\[\s*[\[{"\]0-9-]')
_JSON_OPENING = re.compile(r"[{\[]")
_HARMONY_MARKER = re.compile(r"<\|channel\|>(\s*)(analysis|final)(\s*)<\|message\|>")
_DIAGNOSTIC_CHARS = 65536
_DIAGNOSTIC_CONTAINERS = 32
_JSON_ERROR_CATEGORY = {
    "Expecting property name enclosed in double quotes": "property_name",
    "Expecting value": "missing_value",
    "Expecting ':' delimiter": "missing_colon",
    "Expecting ',' delimiter": "missing_comma",
    "Unterminated string starting at": "unterminated_string",
    "Invalid control character at": "invalid_control_character",
    "Invalid \\escape": "invalid_escape",
    "Invalid \\uXXXX escape": "invalid_unicode_escape",
}


def _reject_constant(value: str) -> None:
    raise ValueError("Non-JSON numeric constant")


_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def _skip_invalid_container(text: str, start: int) -> int:
    """Skip nested objects inside failed JSON and recover at the next channel
    marker."""
    depth = 0
    quoted = False
    escaped = False
    for pos in range(start, len(text)):
        char = text[pos]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 0:
                return pos + 1
        elif char == "<" and _MARKER.match(text, pos):
            return pos
    return len(text)


def extract_genrm_score_json(text: str | None) -> dict | None:
    """Return the last complete score object in the final answer, if one
    exists.

    Some transports remove channel markers. In that case use the last top-level
    score object, skipping unrelated JSON and prose. Once a final marker is
    present, a malformed final cannot reuse a score from reasoning.
    """
    if not isinstance(text, str):
        return None

    result = None
    offset = 0
    while match := _BOUNDARY.search(text, offset):
        boundary = match[0]
        if boundary in _FINAL_MARKERS or boundary in _REASONING_MARKERS:
            result = None
            offset = match.end()
            if boundary in _REASONING_MARKERS:
                # Reasoning can quote partial JSON. Only its channel boundary matters.
                final = _FINAL_MARKER.search(text, offset)
                if final is None:
                    return None
                offset = final.end()
            continue

        try:
            candidate, offset = _DECODER.raw_decode(text, match.start())
        except (ValueError, RecursionError):
            if _JSON_CONTAINER.match(text, match.start()):
                result = None
                offset = _skip_invalid_container(text, match.start())
            else:
                offset = match.end()
            continue
        if isinstance(candidate, dict) and "score" in candidate:
            result = candidate

    return result


def summarize_genrm_json_failure(text: str | None) -> dict:
    """Report counts and JSON decoder positions without copying response
    content.

    Inspect after the last recognized final marker, or the whole bounded sample
    if there is no final marker. A visible object in this diagnostic does not
    override the parser's channel checks.
    """
    text = text if isinstance(text, str) else ""
    sample = text[:_DIAGNOSTIC_CHARS]
    counts = dict(analysis_exact=0, analysis_spaced=0, final_exact=0, final_spaced=0)
    think_close = sample.rfind("</think>")
    final_end = think_close + len("</think>") if think_close >= 0 else 0
    for marker in _HARMONY_MARKER.finditer(sample):
        left, channel, right = marker.groups()
        variant = "spaced" if left or right else "exact"
        counts[f"{channel}_{variant}"] += 1
        if channel == "final":
            final_end = max(final_end, marker.end())

    offset = final_end
    errors = []
    has_top_level_score = False
    for _ in range(_DIAGNOSTIC_CONTAINERS):
        opening = _JSON_OPENING.search(sample, offset)
        if opening is None:
            break
        start = opening.start()
        try:
            candidate, offset = _DECODER.raw_decode(sample, start)
        except (ValueError, RecursionError) as error:
            if len(errors) < 4:
                if isinstance(error, json.JSONDecodeError):
                    category = _JSON_ERROR_CATEGORY.get(error.msg, "invalid_json")
                    errors.append((category, error.pos))
                else:
                    errors.append(("nesting_limit" if isinstance(error, RecursionError) else "invalid_value", start))
            offset = _skip_invalid_container(sample, start) if _JSON_CONTAINER.match(sample, start) else start + 1
        else:
            has_top_level_score |= isinstance(candidate, dict) and "score" in candidate

    return {
        **counts,
        "think_open": sample.count("<think>"),
        "think_close": sample.count("</think>"),
        "json_scope": "after_final" if final_end else "whole_sample",
        "has_top_level_score": has_top_level_score,
        "json_errors": errors,
        "scan_limited": len(text) > len(sample) or _JSON_OPENING.search(sample, offset) is not None,
    }
