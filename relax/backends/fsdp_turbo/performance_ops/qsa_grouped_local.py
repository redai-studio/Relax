# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Grouped QSA for the unpadded MBS1, CP1 SFT pipeline."""

import torch


def _validate_causal_mask(mask, length):
    if mask is None or mask.shape != (1, 1, length, length) or length == 0:
        raise ValueError("Grouped QSA CP1 requires the full causal mask")
    # Compare in tiles to avoid allocating another sequence-square mask.
    keys = torch.arange(length, device=mask.device)
    checks = []
    for start in range(0, length, 256):
        rows = keys[start : start + 256]
        tile = mask[0, 0, start : start + 256]
        allowed = tile if tile.dtype == torch.bool else tile >= 0
        checks.append((allowed == (keys[None, :] <= rows[:, None])).all())
    torch._assert_async(torch.stack(checks).all(), "Grouped QSA requires one unpadded causal sequence")


def qsa_grouped_local_forward(
    self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs
):
    from .context_parallel import _run_grouped_qsa

    batch, length, _ = hidden_states.shape
    if batch != 1:
        raise ValueError("Grouped QSA currently requires the validated MBS=1 pipeline")
    if past_key_values is not None:
        raise ValueError("Grouped QSA CP1 supports full-sequence training without KV cache")
    _validate_causal_mask(attention_mask, length)
    return _run_grouped_qsa(
        self, hidden_states, position_embeddings, (0, length), size=1, rank=0, ulysses_group=None, packed_layout=None
    )
