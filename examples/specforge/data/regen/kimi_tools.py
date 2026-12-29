# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Parse a complete K3 XTML tools channel, using structural token IDs only."""

from __future__ import annotations

import json
import re
from typing import Any

from examples.specforge.data.io import fingerprint


def parse_tool_calls(tokenizer: Any, ids: list[int], tools: list[dict], turn_id: str) -> list[dict]:
    start, end, sep = (tokenizer.convert_tokens_to_ids(f"<|{name}|>") for name in ("open", "close", "sep"))
    allowed = {tool["function"]["name"] for tool in tools}
    pos = 0

    def take(marker: int) -> str:
        nonlocal pos
        stop = ids.index(marker, pos)
        part = ids[pos:stop]
        if any(token in part for token in (start, end, sep)):
            raise ValueError("Unexpected control token")
        pos = stop + 1
        return tokenizer.decode(part)

    def tag(marker: int, pattern: str) -> tuple[str, ...]:
        if take(marker):
            raise ValueError("Unexpected text outside an argument")
        match = re.fullmatch(pattern, take(sep))
        if not match:
            raise ValueError("Invalid XTML tag")
        return tuple(value.replace("&quot;", '"').replace("&amp;", "&") for value in match.groups())

    tag(start, "tools")
    calls = []
    while pos < len(ids) and ids[pos] == start:
        name, index = tag(start, r'call tool="([^"]+)" index="([0-9]+)"')
        if name not in allowed or index != str(len(calls) + 1):
            raise ValueError("Unknown tool or invalid call order")
        arguments = {}
        while pos < len(ids) and ids[pos] == start:
            key, kind = tag(start, r'argument key="([^"]+)" type="(string|number|boolean|null|object|array)"')
            raw = take(end)
            if take(sep) != "argument" or key in arguments:
                raise ValueError("Invalid or duplicate argument")
            value = raw if kind == "string" else json.loads(raw)
            types = {
                str: "string",
                bool: "boolean",
                int: "number",
                float: "number",
                type(None): "null",
                dict: "object",
                list: "array",
            }
            if types[type(value)] != kind:
                raise ValueError("Argument type mismatch")
            arguments[key] = value
        tag(end, "call")
        calls.append(
            {
                "type": "function",
                "id": "call_" + fingerprint([turn_id, index])[:24],
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False)},
            }
        )
    tag(end, "tools")
    if not calls or pos != len(ids):
        raise ValueError("Empty or trailing tools channel")
    return calls
