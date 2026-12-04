# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SFT sample length policies independent of the microbatch packing budget."""

from __future__ import annotations

from typing import TYPE_CHECKING, NoReturn


if TYPE_CHECKING:
    from torch import Tensor


def raise_on_oversize(*, tokens: Tensor, loss_mask: Tensor, capacity: int, idx: int) -> NoReturn:
    """Stop training when a complete sample exceeds the configured token
    budget."""
    raise ValueError(
        f"SFT row {idx} has {len(tokens)} tokens after media expansion, exceeding the limit of {capacity}"
    )


def keep_within_sequence_limit(
    *, tokens: Tensor, loss_mask: Tensor, capacity: int, idx: int, seq_length: int | None
) -> tuple[Tensor, Tensor] | None:
    """Keep long samples intact up to the configured ``--seq-length``.

    The SFT producer binds the sequence length when loading this built-in hook.
    The dataset calls it after expanding multimodal tokens and only when the
    sample exceeds the packing budget. Returning the same tensors preserves
    image alignment and the assistant loss mask.
    """
    if seq_length is None or not 0 < capacity <= seq_length:
        raise ValueError("SFT packing capacity must be positive and no greater than --seq-length")
    return (tokens, loss_mask) if tokens.shape[0] <= seq_length else None
