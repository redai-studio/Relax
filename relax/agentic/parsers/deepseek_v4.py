# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Normalize complete DeepSeek V4 DSML blocks for the SGLang tool parser."""

import json
import re
from collections.abc import Iterator
from typing import Any

from relax.agentic.session.state import _canonical_tool_arguments


_OPEN = "<｜DSML｜tool_calls>"
_CLOSE = "</｜DSML｜tool_calls>"
_DSML_TAG = re.compile(r"</?｜DSML｜")
_PREFIX = r"(?:｜DSML｜\s*)?"
_INVOKE = re.compile(
    rf'<{_PREFIX}(?P<tag>invoke|tool_[\w.-]+)(?:\s+name="(?P<name>[^"]+)")?\s*'
    rf"(?:/>|>(?P<body>.*?)</{_PREFIX}(?P=tag)>)\s*",
    re.DOTALL,
)
_PARAMETER = re.compile(
    rf'<{_PREFIX}parameter\s+name="(?P<name>[^"]+)"(?:\s+string="(?P<string>true|false)")?\s*>'
    rf"(?P<value>.*?)</{_PREFIX}parameter>\s*",
    re.DOTALL,
)
_JSON_TYPES = {
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _tags(pattern: re.Pattern[str], body: str) -> Iterator[re.Match[str]]:
    # Searching for matches would silently skip malformed calls or arguments.
    pos = 0
    while pos < len(body):
        match = pattern.match(body, pos)
        if match is None:
            raise ValueError(f"Invalid DSML tag at offset {pos}")
        yield match
        pos = match.end()


def _unique_arguments(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate DSML argument or JSON key")
    return values


def _parameter_value(param: re.Match[str], schema: dict[str, Any]) -> Any:
    value = param["value"]
    if re.search(r"</?(?:｜DSML｜|(?:parameter|invoke|tool_[\w.-]+)(?=[\s/>]))", value):
        raise ValueError("Nested DSML parameter or call")
    if param["string"] == "true":
        return value
    if param["string"] == "false":
        return json.loads(value, object_pairs_hook=_unique_arguments)

    # Infer missing markers only for an unambiguous type. A string like 001 must stay intact.
    prop = schema.get("properties", {}).get(param["name"])
    kind = prop.get("type") if isinstance(prop, dict) else None
    if kind == "string":
        return value
    if not isinstance(kind, str) or kind not in _JSON_TYPES:
        raise ValueError("Missing DSML string marker without an unambiguous parameter type")
    parsed = json.loads(value, object_pairs_hook=_unique_arguments)
    if type(parsed) not in _JSON_TYPES[kind]:
        raise ValueError("DSML parameter does not match its inferred type")
    return parsed


def _arguments(body: str, schema: dict[str, Any]) -> str:
    if body.startswith("{"):
        arguments = json.loads(body, object_pairs_hook=_unique_arguments)
    else:
        pairs = [(param["name"], _parameter_value(param, schema)) for param in _tags(_PARAMETER, body)]
        arguments = _unique_arguments(pairs)
    if set(schema.get("required", [])) - arguments.keys():
        raise ValueError("Missing required DSML arguments")
    # An escaped closing tag inside a JSON string must not terminate the normalized invoke.
    return _canonical_tool_arguments(arguments, field="DSML arguments").replace("<", r"\u003c")


def normalize_deepseek_tool_calls(text: str, tools: list[dict[str, Any]]) -> str:
    """Repair only unambiguous calls.

    Reject the entire batch if any call is invalid.
    """
    if _OPEN not in text:
        return text
    schemas = {tool["function"]["name"]: tool["function"].get("parameters") or {} for tool in tools}
    prefix, *blocks = text.split(_OPEN)
    calls = []
    for index, block in enumerate(blocks):
        body, end, suffix = block.partition(_CLOSE)
        body = body.strip()
        if not end or not body:
            raise ValueError("Empty, nested or incomplete DSML block")
        if index < len(blocks) - 1 and suffix.strip():
            raise ValueError("Unexpected content between DSML blocks")
        for invoke in _tags(_INVOKE, body):
            tag, name = invoke["tag"], invoke["name"]
            if tag not in ("invoke", "tool_call"):
                if name is not None:
                    raise ValueError("Ambiguous DSML tool name")
                name = tag.removeprefix("tool_")
            if name not in schemas:
                raise ValueError("DSML tool was not advertised")
            arguments = _arguments((invoke["body"] or "").strip(), schemas[name])
            calls.append(f'<｜DSML｜invoke name="{name}">{arguments}</｜DSML｜invoke>')
    if _DSML_TAG.search(prefix) or _DSML_TAG.search(suffix):
        raise ValueError("Unexpected DSML tag outside tool calls")
    return prefix + _OPEN + "".join(calls) + _CLOSE + suffix
