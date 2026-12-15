# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Grouped QSA for the unpadded MBS1, CP1 SFT pipeline."""

import torch


def qsa_grouped_local_forward(
    self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs
):
    from ..performance import validate_lightning_mask
    from .context_parallel import qsa_grouped_forward

    batch, length, _ = hidden_states.shape
    if batch != 1:
        raise ValueError("Grouped QSA currently requires the validated MBS=1 pipeline")
    if past_key_values is not None:
        raise ValueError("Grouped QSA CP1 supports full-sequence training without KV cache")
    if attention_mask is None or attention_mask.shape[-2:] != (length, length):
        raise ValueError("Grouped QSA CP1 requires the full causal mask")
    if self.indexer.qsa_triton_validate_prefix_mask:
        validate_lightning_mask(attention_mask, length, length)
    validity = torch.ones((batch, length), device=hidden_states.device, dtype=torch.bool)
    return qsa_grouped_forward(
        self, hidden_states, position_embeddings, validity, ulysses_group=None, cp_sequence_length=length
    )
