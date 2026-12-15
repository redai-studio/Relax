# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tool call parsing for Agentic rollout."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function


if TYPE_CHECKING:
    from sglang.srt.function_call.core_types import ToolCallItem


logger = get_logger(__name__)

# Load only the normalizer needed by the configured SGLang parser.
_TOOL_CALL_NORMALIZERS = {
    "deepseekv4": "relax.agentic.parsers.deepseek_v4.normalize_deepseek_tool_calls",
}


def parse_tool_calls(
    text: str,
    *,
    parser_name: str,
    tools: list[dict[str, Any]],
    diagnostics: dict[str, Any] | None = None,
) -> tuple[str, list[ToolCallItem]]:
    """Normalize only the parser input, leaving the sampled tokens
    unchanged."""
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser

    parser = FunctionCallParser([Tool.model_validate(tool) for tool in tools], parser_name)
    normalizer_path = _TOOL_CALL_NORMALIZERS.get(parser_name)
    if normalizer_path:
        normalize = load_function(normalizer_path)
        try:
            text = normalize(text, tools)
        except (ValueError, RecursionError) as error:
            # Keep invalid actions scoreable without executing a partially parsed batch.
            if diagnostics is not None:
                diagnostics.update(tool_parse_error=str(error), tool_calls_executed=False)
            logger.warning("Preserving invalid %s tool output without execution: %s", parser_name, error)
            return text, []

    parsed_text, call_items = parser.parse_non_stream(text)
    return parsed_text if isinstance(parsed_text, str) else "", call_items
