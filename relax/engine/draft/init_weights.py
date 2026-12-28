# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Seed draft embedding/head weights from the frozen target checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from relax.engine.draft.target_weights import load_target_embedding, load_target_lm_head_tensor
from relax.models.eagle3.model import Eagle3DraftModel


def seed_draft_model_from_target(
    draft_model: Eagle3DraftModel,
    target_checkpoint: str | Path,
    *,
    freeze_lm_head: bool = False,
) -> dict[str, Any]:
    """Copy the target embedding into the draft and freeze it.

    Matches the reference EAGLE-3 setup: the draft token embedding is shared
    with the target and frozen, while the draft LM head is either trained from
    scratch or seeded and frozen when ``freeze_lm_head`` is set.
    """

    embedding = load_target_embedding(target_checkpoint)
    embed_param = draft_model.embed_tokens.weight
    if embedding.shape != embed_param.shape:
        raise ValueError(
            f"Target embedding shape {tuple(embedding.shape)} does not match draft embedding "
            f"{tuple(embed_param.shape)}"
        )
    with torch.no_grad():
        embed_param.copy_(embedding.to(dtype=embed_param.dtype, device=embed_param.device))
    embed_param.requires_grad_(False)
    lm_head_frozen = False
    if freeze_lm_head:
        lm_head = load_target_lm_head_tensor(target_checkpoint)
        head_param = draft_model.lm_head.weight
        if lm_head.shape != head_param.shape:
            raise ValueError(
                f"Target lm_head shape {tuple(lm_head.shape)} does not match draft lm_head {tuple(head_param.shape)}"
            )
        with torch.no_grad():
            head_param.copy_(lm_head.to(dtype=head_param.dtype, device=head_param.device))
        head_param.requires_grad_(False)
        lm_head_frozen = True
    return {"embedding_frozen": True, "lm_head_frozen": lm_head_frozen}
