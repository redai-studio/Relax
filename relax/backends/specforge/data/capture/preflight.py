# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU preflight for structured capture data, with bounded memory and audit
output."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from relax.backends.specforge.data.corpus import iter_rows, validate_canonical_row
from relax.backends.specforge.data.rendering import RenderedSample, tokenize_rendered


def render_corpus(
    data_path: str,
    output_path: str,
    tokenizer: Any,
    renderer: Any,
    *,
    limit: int | None = None,
    max_length: int | None = None,
) -> dict:
    """Render before connecting to a model server, publishing only valid
    output."""
    source = Path(data_path)
    if not source.is_file() or source.suffix.lower() != ".jsonl":
        raise ValueError("Capture requires one canonical JSONL file from prepare_data")
    destination = Path(output_path)
    if destination.resolve() == source.resolve():
        raise ValueError("Rendered output must not overwrite the input corpus")
    destination.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "samples": 0,
        "skipped_no_supervision": 0,
        "tokens": 0,
        "supervised_tokens": 0,
        "max_tokens": 0,
        "renderer": renderer.identity,
        "tokenizer": str(getattr(tokenizer, "name_or_path", "")),
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, prefix=".render-", delete=False
        ) as output:
            temporary = Path(output.name)
            for index, raw in iter_rows(data_path, limit):
                try:
                    validate_canonical_row(raw)
                    row = raw
                    rendered = renderer.render(row)
                    ids, mask = tokenize_rendered(rendered, tokenizer)
                    if max_length is not None and len(ids) > max_length:
                        raise ValueError(f"{len(ids)} tokens exceed --max-length {max_length}; no implicit truncation")
                    if not any(left and right for left, right in zip(mask, mask[1:])):
                        report["skipped_no_supervision"] += 1
                        continue
                    output.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "text": rendered.text,
                                "loss_spans": rendered.loss_spans,
                                "tokens": len(ids),
                                "supervised_tokens": sum(mask),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    report["samples"] += 1
                    report["tokens"] += len(ids)
                    report["supervised_tokens"] += sum(mask)
                    report["max_tokens"] = max(report["max_tokens"], len(ids))
                except (ValueError, TypeError, KeyError, AssertionError) as error:
                    raise ValueError(f"Capture sample {raw.get('id', index)} (row {index}): {error}") from error
        if not report["samples"]:
            raise ValueError("No samples with two consecutive supervised tokens")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report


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
