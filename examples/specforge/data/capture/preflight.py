# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate rendered rows before allocating the capture engines."""

from __future__ import annotations

from typing import Any

from examples.specforge.relax_adapter.corpus import iter_rows
from examples.specforge.relax_adapter.rendering import RenderedSample, tokenize_rendered


def validate_preformatted(
    data_path: str, tokenizer: Any, *, limit: int | None = None, max_length: int | None = None
) -> dict:
    report = {"samples": 0, "tokens": 0, "supervised_tokens": 0, "max_tokens": 0, "renderer": "preformatted"}
    for index, row in iter_rows(data_path, limit):
        rendered = RenderedSample(row["text"], row["loss_spans"])
        ids, mask = tokenize_rendered(rendered, tokenizer)
        if len(ids) != row.get("tokens"):
            raise ValueError(f"Preformatted sample {index} token count disagrees with the tokenizer")
        if max_length is not None and len(ids) > max_length:
            raise ValueError(f"Preformatted sample {index} exceeds --max-length; no implicit truncation")
        if not any(left and right for left, right in zip(mask, mask[1:])):
            raise ValueError(f"Preformatted sample {index} has no consecutive supervised tokens")
        report["samples"] += 1
        report["tokens"] += len(ids)
        report["supervised_tokens"] += sum(mask)
        report["max_tokens"] = max(report["max_tokens"], len(ids))
    if not report["samples"]:
        raise ValueError("No preformatted samples")
    return report
