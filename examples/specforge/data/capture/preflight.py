# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate rendered rows before allocating the capture engines."""

from __future__ import annotations

from typing import Any

from examples.specforge.relax_adapter.corpus import iter_rows
from examples.specforge.relax_adapter.rendering import RenderedSample, tokenize_rendered, tokens_with_loss_mask
from relax.utils.data.kimi_k3 import is_kimi_k3_tokenizer


def preformatted_tokens(
    index: int,
    row: dict,
    tokenizer: Any,
    max_length: int | None,
    *,
    vocab_size: int | None = None,
    encoded: tuple[list[int], list] | None = None,
) -> tuple[list[int], list[int]]:
    """Read exact IDs and supervision, without re-encoding K3's XTML
    segments."""
    sample = f"Preformatted sample {index}"
    token_row = "input_ids" in row or "loss_mask" in row
    if token_row:
        if "text" in row or "loss_spans" in row:
            raise ValueError(f"{sample} mixes input_ids/loss_mask with text/loss_spans")
        if not isinstance(row.get("id"), str):
            raise ValueError(f"{sample} requires a string id")
        ids, mask = row.get("input_ids"), row.get("loss_mask")
        if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < 2**31 for i in ids):
            raise ValueError(f"{sample} requires nonempty input_ids with nonnegative int32 token IDs")
        if vocab_size is not None and max(ids) >= vocab_size:
            raise ValueError(f"{sample} input_ids contain a token outside the target vocabulary")
        if not isinstance(mask, list) or any(type(value) is not int or value not in (0, 1) for value in mask):
            raise ValueError(f"{sample} requires a loss_mask of integer zeros and ones")
    else:
        if tokenizer is None or is_kimi_k3_tokenizer(tokenizer):
            raise ValueError(f"{sample} requires input_ids and loss_mask for Kimi-K3 capture")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("loss_spans"), list):
            raise ValueError(f"{sample} requires text and loss_spans")
        rendered = RenderedSample(row["text"], row["loss_spans"])
        ids, mask = (
            tokenize_rendered(rendered, tokenizer) if encoded is None else tokens_with_loss_mask(rendered, *encoded)
        )

    if len(ids) != len(mask):
        raise ValueError(f"{sample} loss_mask length must match input_ids")
    if type(row.get("tokens")) is not int or len(ids) != row["tokens"]:
        raise ValueError(f"{sample} declared tokens must equal the full token count ({len(ids)})")
    if max_length is not None and len(ids) > max_length:
        raise ValueError(f"{sample} exceeds --max-length; no implicit truncation")
    if token_row or "supervised_tokens" in row:
        if type(row.get("supervised_tokens")) is not int or row["supervised_tokens"] != sum(mask):
            raise ValueError(f"{sample} supervised_tokens must equal the sum of loss_mask")
    if not any(left and right for left, right in zip(mask, mask[1:])):
        raise ValueError(f"{sample} has no consecutive supervised tokens")
    return ids, mask


def validate_preformatted(
    data_path: str, tokenizer: Any, *, limit: int | None = None, max_length: int | None = None
) -> dict:
    report = {"samples": 0, "tokens": 0, "supervised_tokens": 0, "max_tokens": 0, "renderer": "preformatted"}
    vocab_size = getattr(tokenizer, "vocab_size", None) if is_kimi_k3_tokenizer(tokenizer) else None
    for index, row in iter_rows(data_path, limit):
        ids, mask = preformatted_tokens(index, row, tokenizer, max_length, vocab_size=vocab_size)
        report["samples"] += 1
        report["tokens"] += len(ids)
        report["supervised_tokens"] += sum(mask)
        report["max_tokens"] = max(report["max_tokens"], len(ids))
    if not report["samples"]:
        raise ValueError("No preformatted samples")
    return report
