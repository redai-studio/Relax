# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Use the checkpoint's DSML codec for both generation and completion
validation."""

import hashlib
import importlib.util
import json
from pathlib import Path

from examples.specforge.relax_adapter.rendering import prepare_capture_row


class DeepSeekV4Encoder:
    """Use the same encoder and reasoning mode for prompts and complete
    conversations."""

    def __init__(self, encoding_path: str, *, thinking_mode: str, reasoning_effort: str) -> None:
        path = Path(encoding_path)
        spec = importlib.util.spec_from_file_location("_specforge_dsv4_encoding", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load DSv4 encoder: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in ("encode_messages", "parse_message_from_completion_text"):
            if not callable(getattr(module, name, None)):
                raise ValueError(f"DSv4 encoder lacks required API {name}: {path}")
        self.module = module
        self.thinking_mode = thinking_mode
        self.reasoning_effort = reasoning_effort
        self.identity = {
            "renderer": "deepseek-v4-encoding",
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "thinking_mode": thinking_mode,
            "drop_thinking": False,
            "reasoning_effort": reasoning_effort,
        }

    def encode(self, row: dict) -> str:
        row = prepare_capture_row(row)
        messages = row["messages"]
        if not messages or messages[0]["role"] not in ("system", "user", "developer"):
            raise ValueError("A training conversation must start with system, user or developer")
        for message in messages:
            message["learn"] = message.get("learn", message["role"] == "assistant")
            if message.get("task") is not None or message.get("wo_eos"):
                raise ValueError("Task prompts and unfinished wo_eos assistant turns are not supported for capture")
            if message["role"] == "assistant":
                content = message["content"]
                if content.startswith("<think>") and "</think>" in content:
                    reasoning, answer = content[len("<think>") :].split("</think>", 1)
                    if message.get("reasoning_content") not in (None, reasoning):
                        raise ValueError("Conflicting inline and structured reasoning_content")
                    message["reasoning_content"], message["content"] = reasoning, answer
                if message.get("reasoning_content") and message["learn"] and self.thinking_mode == "chat":
                    raise ValueError("chat mode would discard supervised reasoning; use thinking mode")
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    parsed = json.loads(arguments)
                else:
                    parsed = arguments
                if not isinstance(parsed, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                # The reference calls json.loads; passing a dict changes DSML semantics.
                function["arguments"] = (
                    arguments if isinstance(arguments, str) else json.dumps(parsed, ensure_ascii=False)
                )
        tools = row.get("tools") or []
        if tools:
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": "", "learn": False})
            existing = messages[0].get("tools")
            if existing and existing != tools:
                raise ValueError("Conflicting top-level and system-message tools")
            messages[0]["tools"] = tools
        return self.module.encode_messages(
            messages,
            thinking_mode=self.thinking_mode,
            drop_thinking=False,
            add_default_bos_token=True,
            reasoning_effort=self.reasoning_effort,
        )
