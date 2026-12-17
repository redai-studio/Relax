# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SFT leaf helpers used inside backends/megatron/{data,loss}.py.

Lives under ``relax.utils`` (rather than ``relax.engine.sft``) so the
Megatron backend modules can call into it without pulling the whole SFT
engine subtree — which itself imports the backend — into the import graph.
Only depends on ``torch`` / ``torch.nn.functional``.

SFT batches use the ``response_length == total_length`` convention (no
prompt/response split). Both helpers below dispatch on that condition.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F


_LAYER_PARAMETER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def sft_grad_debug_bucket(parameter_name: str) -> str:
    """Map a parameter name to a compact layer/module gradient bucket."""
    if any(tag in parameter_name for tag in ("embed_tokens", "word_embeddings", "embedding.")):
        return "embedding"
    if "lm_head" in parameter_name or "output_layer" in parameter_name:
        return "lm_head"
    match = _LAYER_PARAMETER_RE.search(parameter_name)
    if match is None:
        return "other"
    layer = int(match.group(1))
    suffix = parameter_name[match.end() :]
    if "indexer" in suffix:
        kind = "qsa_indexer"
    elif any(tag in suffix for tag in ("self_attn", "self_attention", ".attention.")):
        kind = "attention"
    elif "expert" in suffix:
        kind = "experts"
    elif "router" in suffix or suffix.startswith("mlp.gate."):
        kind = "router"
    elif any(tag in suffix for tag in ("gdn", "linear_attn", "linear_attention")):
        kind = "gdn"
    else:
        kind = "other"
    return f"layer_{layer:03d}.{kind}"


def align_loss_mask_for_sft(loss_mask: torch.Tensor) -> torch.Tensor:
    """Shift loss_mask left by 1 for next-token loss alignment."""
    return F.pad(loss_mask, (0, 1), value=0)[1:]


def compute_sft_response_chunk(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token slice for the SFT branch of ``get_responses``.

    SFT has ``prompt_length == 0`` (``response_length == total_length``). The
    RL slice ``logits[start-1:end-1]`` underflows when ``start==0`` (first
    sample) and is mis-aligned for later samples. Use next-token slice
    instead: ``logit[i]`` predicts ``token[i+1]``. The last position is a
    dummy label (masked out by ``align_loss_mask_for_sft``).
    """
    logits_chunk = logits[start:end]
    tokens_chunk = F.pad(tokens[1:], (0, 1), value=0)
    return logits_chunk, tokens_chunk


def summarize_sft_loss_masks(
    total_lengths: Sequence[int],
    loss_masks: Sequence[Any],
) -> tuple[int, int, int, int, int, list[int]]:
    """Summarize total, raw-mask, and shifted supervised token counts for SFT
    samples."""
    total_tokens = 0
    raw_mask_ones = 0
    mask_len_mismatch = 0
    per_sample_sup: list[int] = []
    for total_length, mask in zip(total_lengths, loss_masks):
        length_i = int(total_length)
        total_tokens += length_i
        mask_t = torch.as_tensor(mask, dtype=torch.float32)
        if mask_t.numel() != length_i:
            mask_len_mismatch += 1
        raw_mask_ones += int((mask_t > 0).sum().item())
        aligned = align_loss_mask_for_sft(mask_t)
        per_sample_sup.append(int((aligned[: max(length_i - 1, 0)] > 0).sum().item()))
    shift_sup_tokens = sum(per_sample_sup)
    zero_sup = sum(1 for count in per_sample_sup if count == 0)
    return total_tokens, shift_sup_tokens, raw_mask_ones, zero_sup, mask_len_mismatch, per_sample_sup


def format_sft_producer_audit_digest(step: int, samples: Sequence[Any]) -> str | None:
    """Build a compact per-step producer audit line when
    RELAX_GLM5_SFT_AUDIT=1."""
    from relax.utils.env import Envs

    if not Envs.RELAX_GLM5_SFT_AUDIT:
        return None
    if not samples or not (hasattr(samples[0], "loss_mask") and hasattr(samples[0], "total_length")):
        return None

    raw_source_ids = [getattr(s, "source_idx", None) for s in samples]
    if all(idx is not None for idx in raw_source_ids):
        source_ids = [int(idx) for idx in raw_source_ids]
        source_ids_sha256 = hashlib.sha256(json.dumps(source_ids).encode()).hexdigest()
        first_ids: list[Any] = source_ids[:4]
        last_ids: list[Any] = source_ids[-2:]
    else:
        source_ids_sha256 = "unavailable"
        first_ids = raw_source_ids[:4]
        last_ids = raw_source_ids[-2:]

    total_tokens, shift_sup_tokens, raw_mask_ones, zero_sup, mask_len_mismatch, per_sample_sup = (
        summarize_sft_loss_masks(
            [sample.total_length for sample in samples],
            [sample.loss_mask for sample in samples],
        )
    )
    return (
        f"SFT producer step {step} digest: n={len(samples)} total_tokens={total_tokens} "
        f"shift_sup_tokens={shift_sup_tokens} raw_mask_ones={raw_mask_ones} zero_sup={zero_sup} "
        f"mask_len_mismatch={mask_len_mismatch} sup_min_max=({min(per_sample_sup)},{max(per_sample_sup)}) "
        f"source_ids_sha256={source_ids_sha256} first_ids={first_ids} last_ids={last_ids}"
    )
