# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Fixed-history generation events and canonical supervision."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from examples.specforge.data.io import fingerprint
from examples.specforge.relax_adapter.corpus import validate_canonical_row
from examples.specforge.relax_adapter.rendering import validate_supervision


if TYPE_CHECKING:
    from collections.abc import Iterator

    from examples.specforge.data.regen.config import GenerationConfig


def source_identity(row: dict) -> str:
    validate_canonical_row(row)
    if not row["id"].strip():
        raise ValueError("Source id must be nonempty; use prepare_data --id-key")
    return fingerprint([row["metadata"]["source_dataset"], row["id"]])


def split_reasoning(message: dict) -> None:
    """Normalize an inline reasoning block without mutating the source row."""
    content = message["content"]
    if isinstance(content, list):
        content = "".join(part["text"] for part in content)
    if content.startswith("<think>"):
        if "</think>" not in content:
            raise ValueError("Unclosed historical reasoning block")
        reasoning, content = content[len("<think>") :].split("</think>", 1)
        if message.get("reasoning_content") not in (None, reasoning):
            raise ValueError("Conflicting inline and structured historical reasoning")
        message["reasoning_content"] = reasoning
    message["content"] = content


def generation_events(row: dict, config: GenerationConfig, run_id: str) -> Iterator[tuple[str, dict, str | None]]:
    """Yield one independent target for every originally supervised
    assistant."""
    source_key = source_identity(row)
    validate_supervision(row["messages"])
    count = 0
    for index, target in enumerate(row["messages"]):
        if not target["learn"]:
            continue
        count += 1
        event_id = fingerprint([run_id, source_key, index, 0])
        event = copy.deepcopy(row)
        event["id"] = event_id
        event["messages"] = event["messages"][:index]
        event["metadata"]["specforge_regen"] = {
            "source_id": row["id"],
            "source_key": source_key,
            "target_message_index": index,
            "candidate_index": 0,
            "run_fingerprint": run_id,
            "policy": "fixed-history",
        }
        reason = None
        if target.get("tool_calls"):
            reason = "tool_call_target: only text responses are regenerated"
        elif not event["messages"] or event["messages"][-1]["role"] not in ("user", "tool"):
            reason = "unsupported_boundary: expected a user message or completed tool results"
        for message in event["messages"]:
            message["learn"] = False
            if message["role"] in ("assistant", "function_call"):
                split_reasoning(message)
                if config.drop_history_reasoning:
                    message.pop("reasoning_content", None)
        yield event_id, event, reason
    if not count:
        event_id = fingerprint([run_id, source_key, "no_target"])
        event = copy.deepcopy(row)
        event["metadata"]["specforge_regen"] = {"source_id": row["id"], "source_key": source_key}
        yield event_id, event, "no_target: source has no supervised assistant"
