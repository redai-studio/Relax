# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import subprocess
import sys
from typing import Any

import pytest

from relax.utils.model_assets import get_model_assets, load_model_assets


_INVOKE = '<｜DSML｜invoke name="search">{"query":"ok"}</｜DSML｜invoke>'
_BLOCK = f"<｜DSML｜tool_calls>{_INVOKE}</｜DSML｜tool_calls>"
_TRUNCATED = '<｜DSML｜invoke name="search">{"query":"unfinished'


def _normalize(text: str, **schema: Any) -> tuple[str, int | None]:
    adapter = load_model_assets(*get_model_assets("deepseek_v4").AGENTIC_TOOL_PARSER)
    parameters = {"type": "object", "required": ["query"], **schema}
    tools = [{"type": "function", "function": {"name": "search", "parameters": parameters}}]
    return adapter.normalize_tool_calls(text, tools, "deepseekv4")


def test_dsml_standard_arguments_preserve_literal_tags_and_whitespace() -> None:
    pytest.importorskip("sglang.srt.function_call.function_call_parser")
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    prefix = "Check <tool_output> and <parameter> formatting.\n"
    value = (
        '\n  </parameter><tool_output><parameter>ok</parameter></tool_output> text <invoke name="x"/>'
        '<parameter name="k" string="true">v</parameter><parameter name="other">2</parameter>  \n'
    )
    text, count = _normalize(
        f'{prefix}<｜DSML｜invoke name="search">{{"query":"</invoke>"}}</｜DSML｜invoke>'
        f'<｜DSML｜invoke name="search"><｜DSML｜parameter name="query" string="true">{value}'
        "</｜DSML｜parameter></｜DSML｜invoke>",
        required=None,
    )
    tool = Tool.model_validate({"type": "function", "function": {"name": "search"}})
    content, calls = FunctionCallParser([tool], "deepseekv4").parse_non_stream(text)
    assert content == prefix
    assert count == len(calls) == 2
    assert [json.loads(call.parameters)["query"] for call in calls] == ["</invoke>", value]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(_INVOKE + _TRUNCATED, id="bare-second-truncated"),
        pytest.param("<｜DSML｜ tool_calls>" + _INVOKE + _TRUNCATED, id="spaced-block"),
        pytest.param("<tool_calls>" + _INVOKE + _TRUNCATED, id="unprefixed-block"),
        pytest.param(_BLOCK + '<tool_search><parameter name="query">unfinished', id="trailing-shorthand"),
        pytest.param(_BLOCK + "<tool_calls><tool_search/></tool_calls>", id="trailing-block"),
        pytest.param('<invoke name="search"/>' + _BLOCK, id="leading-invoke"),
        pytest.param("<tool_search/>" + _BLOCK, id="leading-advertised-shorthand"),
        pytest.param(_INVOKE + '<｜DSML｜invoke name="search"/>', id="missing-required"),
        pytest.param(
            '<｜DSML｜invoke name="search"><｜DSML｜parameter name="query" string="true">a</parameter>'
            '<parameter name="query" string="true">b</｜DSML｜parameter></｜DSML｜invoke>',
            id="mixed-parameter-boundary",
        ),
        pytest.param(
            '<｜DSML｜invoke name="search"><｜DSML｜parameter name="query" string="true">a'
            '</invoke><invoke name="search"><parameter name="query" string="true">b'
            "</｜DSML｜parameter></｜DSML｜invoke>",
            id="missing-parameter-end-between-calls",
        ),
        pytest.param(
            '<｜DSML｜invoke name="search"><｜DSML｜parameter name="query" string="true">a</parameter>'
            '<parameter name="limit" string="false">3</parameter>'
            '<parameter name="query" string="true">b</｜DSML｜parameter></｜DSML｜invoke>',
            id="mixed-parameters-with-complete-middle",
        ),
        pytest.param(
            '<｜DSML｜invoke name="search"><｜DSML｜parameter name="query" string="true">'
            'see <parameter name="k">literal</parameter> a</parameter>'
            '<parameter name="query">b</｜DSML｜parameter></｜DSML｜invoke>',
            id="mixed-parameters-after-literal-xml",
        ),
        pytest.param('<｜DSML｜invoke name="search">{"query":"a"}</invoke>', id="mismatched-invoke"),
        pytest.param(
            _INVOKE + '<｜DSML｜invoke name="search">{"query":"a","query":"b"}</｜DSML｜invoke>', id="duplicate"
        ),
    ],
)
def test_dsml_rejects_entire_invalid_batch(text: str) -> None:
    with pytest.raises(ValueError):
        _normalize(text)


def test_dsml_does_not_guess_missing_type_with_null_properties() -> None:
    with pytest.raises(ValueError, match="type"):
        _normalize(
            '<｜DSML｜tool_calls><tool_search><parameter name="query">001</parameter></tool_search></｜DSML｜tool_calls>',
            properties=None,
        )


@pytest.mark.parametrize("required", [True, "query", [{}]])
def test_dsml_rejects_malformed_required_schema(required: Any) -> None:
    with pytest.raises(ValueError, match="schema"):
        _normalize(_BLOCK, required=required)


def test_dsml_adapter_loads_without_training_extensions() -> None:
    source = """
import sys
from relax.utils.model_assets import get_model_assets, load_model_assets

adapter = load_model_assets(*get_model_assets("deepseek_v4").AGENTIC_TOOL_PARSER)
assert adapter.normalize_tool_calls("<｜DSML｜tool_calls>", [], "other") == ("<｜DSML｜tool_calls>", None)
assert not {"relax.models", "megatron.core", "relax.agentic.session.state"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-B", "-c", source], check=True, timeout=30)
