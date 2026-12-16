# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Normalize complete DeepSeek V4 DSML blocks for the SGLang tool parser."""

import json
import re
from collections.abc import Iterator
from typing import Any


_START = re.compile(r"<｜DSML｜\s*(tool_calls|invoke)")
_BLOCK = re.compile(r"<｜DSML｜\s*tool_calls\s*>(.*?)</｜DSML｜\s*tool_calls\s*>\s*", re.DOTALL)
_DSML_TAG = re.compile(r"</?｜DSML｜")
_BARE_TAG = re.compile(r"</?(parameter|invoke|tool_[\w.-]+)(?=[\s/>]|$)")
_PREFIX = r"(?:(?P<dsml>｜DSML｜)\s*)?"
_CALL_TAG = rf"{_PREFIX}(?P<tag>invoke|tool_[\w.-]+)"
_INVOKE = re.compile(rf'<{_CALL_TAG}(?:\s+name="(?P<name>[^"]+)")?\s*(?P<empty>/)?>\s*')
_INVOKE_END = re.compile(rf"\s*</{_CALL_TAG}>\s*")
_PARAMETER_HEADER = r'parameter\s+name="(?P<name>[^"]+)"(?:\s+string="(?P<string>true|false)")?\s*>'
_PARAMETER = re.compile(rf"<{_PREFIX}{_PARAMETER_HEADER}(?P<value>.*?)</(?(dsml)｜DSML｜\s*)parameter>\s*", re.DOTALL)
_LITERAL_PARAMETER = re.compile(rf"<{_PARAMETER_HEADER}|</parameter>")
_JSON_TYPES = {
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _unique_arguments(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate DSML argument or JSON key")
    return values


_JSON = json.JSONDecoder(object_pairs_hook=_unique_arguments)


def _check_literal_parameters(value: str) -> None:
    # Complete bare XML can be literal text. An unclosed parameter may
    # belong to the next argument or call if a delimiter was dropped.
    depth = 0
    for tag in _LITERAL_PARAMETER.finditer(value):
        if tag["name"] is not None:
            depth += 1
        elif depth:
            depth -= 1
        elif (end := _INVOKE_END.match(value, tag.end())) and _INVOKE.match(value, end.end()):
            raise ValueError("Ambiguous DSML call boundary")
    if depth:
        raise ValueError("Ambiguous DSML parameter boundary")


def _parameter_value(param: re.Match[str], schema: dict[str, Any]) -> Any:
    value = param["value"]
    if _DSML_TAG.search(value):
        raise ValueError("Nested DSML parameter or call")
    if param["string"] == "false":
        return _JSON.decode(value)
    if param["dsml"] and param["string"] == "true":
        _check_literal_parameters(value)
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
    parsed = _JSON.decode(value)
    if type(parsed) not in _JSON_TYPES[kind]:
        raise ValueError("DSML parameter does not match its inferred type")
    return parsed


def _arguments(block: str, invoke: re.Match[str], schema: dict[str, Any]) -> tuple[str, int]:
    # Consume the arguments first. Searching ahead for a matching invoke
    # closer could silently merge two calls when their delimiters differ.
    pos = invoke.end()
    arguments = {}
    if not invoke["empty"]:
        if block.startswith("{", pos):
            arguments, pos = _JSON.raw_decode(block, pos)
        else:
            while param := _PARAMETER.match(block, pos):
                if param["name"] in arguments:
                    raise ValueError("Duplicate DSML parameter")
                arguments[param["name"]] = _parameter_value(param, schema)
                pos = param.end()
        end = _INVOKE_END.match(block, pos)
        if not end or end["tag"] != invoke["tag"] or end["dsml"] != invoke["dsml"]:
            raise ValueError(f"Invalid or incomplete DSML call at offset {pos}")
        pos = end.end()

    required = schema.get("required")
    if required is not None and (not isinstance(required, list) or not all(isinstance(k, str) for k in required)):
        raise ValueError("Invalid required fields in tool schema")
    if any(key not in arguments for key in required or ()):
        raise ValueError("Missing required DSML arguments")
    # Validate before dispatch. Session canonicalizes the parsed arguments for replay.
    encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
    encoded.encode("utf-8")
    return encoded.replace("<", r"\u003c"), pos


def _blocks(payload: str) -> Iterator[str]:
    pos = 0
    while pos < len(payload):
        block = _BLOCK.match(payload, pos)
        if not block or not (body := block[1].strip()):
            raise ValueError("Incomplete DSML block or unexpected trailing output")
        yield body
        pos = block.end()


def normalize_tool_calls(text: str, tools: list[dict[str, Any]], parser_name: str) -> tuple[str, int | None]:
    """Normalize complete calls with paired delimiters and return the expected
    call count."""
    if parser_name != "deepseekv4" or not (start := _START.search(text)):
        return text, None
    schemas = {tool["function"]["name"]: tool["function"].get("parameters") or {} for tool in tools}
    prefix = text[: start.start()]
    call_tags = {"invoke", "tool_call", "tool_calls", *(f"tool_{name}" for name in schemas)}
    if _DSML_TAG.search(prefix) or any(tag[1] in call_tags for tag in _BARE_TAG.finditer(prefix)):
        raise ValueError("Unexpected tool tag before DSML calls")
    # SGLang accepts bare invokes and silently skips incomplete calls. Consume
    # the entire batch, including anything after the last complete block.
    payload = text[start.start() :].rstrip().removesuffix("<｜end▁of▁sentence｜>").rstrip()
    bare = start[1] == "invoke"
    blocks = (payload,) if bare else _blocks(payload)
    calls = []
    for block in blocks:
        pos = 0
        while pos < len(block):
            invoke = _INVOKE.match(block, pos)
            if invoke is None:
                raise ValueError(f"Invalid DSML tag at offset {pos}")
            tag, name = invoke["tag"], invoke["name"]
            if bare and (not invoke["dsml"] or tag != "invoke"):
                raise ValueError("Unexpected tag outside DSML block")
            if tag not in ("invoke", "tool_call"):
                if name is not None:
                    raise ValueError("Ambiguous DSML tool name")
                name = tag.removeprefix("tool_")
            if name not in schemas:
                raise ValueError("DSML tool was not advertised")
            arguments, pos = _arguments(block, invoke, schemas[name])
            calls.append(f'<｜DSML｜invoke name="{name}">{arguments}</｜DSML｜invoke>')
    return prefix + "<｜DSML｜tool_calls>" + "".join(calls) + "</｜DSML｜tool_calls>", len(calls)
