# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Normalize complete DeepSeek V4 DSML blocks for the SGLang tool parser."""

import json
import re
from collections.abc import Iterator
from typing import Any


_START = re.compile(r"<｜DSML｜\s*(tool_calls|invoke)")
_BLOCK = re.compile(r"<｜DSML｜\s*tool_calls\s*>(.*?)</｜DSML｜\s*tool_calls\s*>\s*", re.DOTALL)
_DSML_TAG = re.compile(r"</?｜DSML｜")
_BARE_TAG = re.compile(r"</?(?:parameter|invoke|tool_[\w.-]+)(?=[\s/>]|$)")
_PREFIX = r"(?P<dsml>｜DSML｜\s*)?"
_INVOKE = re.compile(rf'<{_PREFIX}(?P<tag>invoke|tool_[\w.-]+)(?:\s+name="(?P<name>[^"]+)")?\s*/?>')
_PARAMETER = re.compile(
    rf'<{_PREFIX}(?P<tag>parameter)\s+name="(?P<name>[^"]+)"(?:\s+string="(?P<string>true|false)")?\s*>'
)
_JSON_TYPES = {
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _tags(pattern: re.Pattern[str], body: str) -> Iterator[tuple[re.Match[str], str]]:
    # Searching for matches would silently skip malformed calls or arguments.
    pos = 0
    while pos < len(body):
        match = pattern.match(body, pos)
        if match is None:
            raise ValueError(f"Invalid DSML tag at offset {pos}")
        pos = match.end()
        if match[0].endswith("/>"):
            yield match, ""
        else:
            # Bare closers can be literal code in a standard DSML argument. Only
            # try a mismatched delimiter if the matching one is absent.
            tag = re.escape(match["tag"])
            prefixes = (r"｜DSML｜\s*", "") if match["dsml"] else ("", r"｜DSML｜\s*")
            for prefix in prefixes:
                end = re.compile(rf"</{prefix}{tag}>").search(body, pos)
                if end:
                    break
            else:
                raise ValueError(f"Unclosed DSML tag at offset {match.start()}")
            yield match, body[pos : end.start()]
            pos = end.end()
        while pos < len(body) and body[pos].isspace():
            pos += 1


def _unique_arguments(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate DSML argument or JSON key")
    return values


def _parameter_value(param: re.Match[str], value: str, schema: dict[str, Any]) -> Any:
    if _DSML_TAG.search(value):
        raise ValueError("Nested DSML parameter or call")
    if param["string"] == "false":
        return json.loads(value, object_pairs_hook=_unique_arguments)
    if param["dsml"] and param["string"] == "true":
        # A bare closer followed by an unmatched parameter opener can join
        # two mixed-format arguments. Leave literal XML and code intact.
        left, closer, right = value.partition("</parameter>")
        if closer and "<parameter" not in left and "</parameter>" not in right and _PARAMETER.match(right.lstrip()):
            raise ValueError("Ambiguous DSML parameter boundary")
    elif _BARE_TAG.search(value):
        raise ValueError("Nested DSML parameter or call")
    if param["string"] == "true":
        return value

    # Infer missing markers only for an unambiguous type. A string like 001 must stay intact.
    properties = schema.get("properties")
    prop = properties.get(param["name"]) if isinstance(properties, dict) else None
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
        pairs = [(param["name"], _parameter_value(param, value, schema)) for param, value in _tags(_PARAMETER, body)]
        arguments = _unique_arguments(pairs)
    if set(schema.get("required") or []) - arguments.keys():
        raise ValueError("Missing required DSML arguments")
    # Validate before dispatch. Session canonicalizes the parsed arguments for replay.
    encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
    encoded.encode("utf-8")
    return encoded.replace("<", r"\u003c")


def _blocks(payload: str) -> Iterator[str]:
    pos = 0
    while pos < len(payload):
        block = _BLOCK.match(payload, pos)
        if not block or not (body := block[1].strip()):
            raise ValueError("Incomplete DSML block or unexpected trailing output")
        yield body
        pos = block.end()


def normalize_tool_calls(text: str, tools: list[dict[str, Any]], parser_name: str) -> tuple[str, int | None]:
    """Return parser input and the number of calls that must survive
    parsing."""
    if parser_name != "deepseekv4" or not (start := _START.search(text)):
        return text, None
    prefix = text[: start.start()]
    if _DSML_TAG.search(prefix) or _BARE_TAG.search(prefix):
        raise ValueError("Unexpected tool tag before DSML calls")
    # SGLang accepts bare invokes and silently skips incomplete calls. Consume
    # the entire batch, including anything after the last complete block.
    payload = text[start.start() :].rstrip().removesuffix("<｜end▁of▁sentence｜>").rstrip()
    bare = start[1] == "invoke"
    blocks = (payload,) if bare else _blocks(payload)
    schemas = {tool["function"]["name"]: tool["function"].get("parameters") or {} for tool in tools}
    calls = []
    for block in blocks:
        for invoke, body in _tags(_INVOKE, block):
            tag, name = invoke["tag"], invoke["name"]
            if bare and (not invoke["dsml"] or tag != "invoke"):
                raise ValueError("Unexpected tag outside DSML block")
            if tag not in ("invoke", "tool_call"):
                if name is not None:
                    raise ValueError("Ambiguous DSML tool name")
                name = tag.removeprefix("tool_")
            if name not in schemas:
                raise ValueError("DSML tool was not advertised")
            arguments = _arguments(body.strip(), schemas[name])
            calls.append(f'<｜DSML｜invoke name="{name}">{arguments}</｜DSML｜invoke>')
    return prefix + "<｜DSML｜tool_calls>" + "".join(calls) + "</｜DSML｜tool_calls>", len(calls)
