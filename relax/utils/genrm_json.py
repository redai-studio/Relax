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
