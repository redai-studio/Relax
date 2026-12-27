# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
import torch.distributed as dist

from .cp_utils import slice_log_prob_with_cp


def sampling_replay_response_indices(
    *,
    sample_index: int,
    total_lengths: list[int],
    response_lengths: list[int],
    local_seq_length: int,
    cp_size: int,
    cp_rank: int,
    allgather_cp: bool,
    cp_output_is_zigzag: bool,
    qkv_format: str,
    max_seq_len: int | None,
    padded_total_length: int | None,
) -> torch.Tensor:
    """CPU CSR row indices in exactly the order scored by get_responses."""
    total_length, response_length = total_lengths[sample_index], response_lengths[sample_index]
    indices = torch.arange(response_length, device="cpu")
    if cp_size == 1:
        return indices
    if allgather_cp and not cp_output_is_zigzag:
        # Contiguous CP shards are in predictor coordinates (target minus one).
        # THD packs samples into one sequence; BSHD shards each batch row independently.
        sample_start = sum(total_lengths[:sample_index]) if qkv_format == "thd" else 0
        response_start = sample_start + total_length - response_length - 1
        start = max(response_start, cp_rank * local_seq_length)
        end = min(response_start + response_length, (cp_rank + 1) * local_seq_length)
        return indices[start - response_start : max(0, end - response_start)]
    return slice_log_prob_with_cp(
        indices,
        total_length,
        response_length,
        qkv_format,
        max_seq_len,
        padded_total_length,
        dynamic_cp_size=cp_size,
        dynamic_cp_rank=cp_rank,
    )


def compact_sampling_replay_log_probs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ids: torch.Tensor,
    offsets: torch.Tensor,
    response_indices: torch.Tensor,
    *,
    vocab_start: int,
    vocab_size: int,
    tp_group: dist.ProcessGroup | None,
) -> torch.Tensor | None:
    """Score replay candidates, returning None for empty shards or wide supports."""
    lengths = offsets[response_indices + 1] - offsets[response_indices]
    width = int(lengths.max()) if lengths.numel() else 0
    # Prefer the dense mask if even the int64 gather indices would cost more.
    if not width or width * torch.long.itemsize >= logits.size(1):
        return None
    if not ids.is_signed():
        ids = ids.long()
    if (ids >= vocab_size).any():
        raise ValueError("rollout sampling support contains an ID outside the actor vocabulary")

    slots = torch.arange(width, device="cpu")
    positions = offsets[response_indices, None] + slots
    candidates = ids[positions.clamp_max(ids.numel() - 1)].masked_fill_(slots >= lengths[:, None], -1)
    candidates = candidates.to(logits.device, dtype=torch.long, non_blocking=True)
    # Debug dumps can contain duplicates. Match the set semantics of the dense mask.
    candidates = candidates.sort(dim=1).values
    candidates[:, :-1].masked_fill_(candidates[:, :-1] == candidates[:, 1:], -1)
    matches = candidates == targets[:, None]
    torch._assert_async(
        ((targets >= 0) & matches.any(dim=1)).all(),
        "sampled token is absent from rollout sampling support",
    )
    local = candidates - vocab_start
    owned = (local >= 0) & (local < logits.size(1))
    # Advanced indexing saves only indices for backward, unlike gather which retains FP32 logits.
    rows = torch.arange(logits.size(0), device=logits.device)[:, None]
    scores = logits[rows, local.clamp(0, logits.size(1) - 1)].masked_fill_(~owned, 0)
    if tp_group is not None and tp_group.size() > 1:
        # Each score has one owner. The replicated loss already supplies its local gradient.
        with torch.no_grad():
            dist.all_reduce(scores, op=dist.ReduceOp.SUM, group=tp_group)
    log_probs = scores.masked_fill_(candidates < 0, -torch.inf).log_softmax(dim=1)
    return log_probs.masked_fill(~matches, 0).sum(dim=1, keepdim=True)


def sampling_replay_keep_mask(
    ids: torch.Tensor,
    offsets: torch.Tensor,
    response_indices: torch.Tensor,
    targets: torch.Tensor,
    *,
    vocab_start: int,
    local_vocab_size: int,
    vocab_size: int,
) -> torch.Tensor:
    """Expand only selected CSR rows and this TP rank's vocabulary shard.

    CSR and row selection stay on CPU. Only sparse local coordinates and the
    temporary bool mask move to the logits device. Validate targets BEFORE the
    logprob primitive, which otherwise implicitly retains absent targets.
    """
    # All CP/TP ranks see the original CPU CSR. Reject invalid IDs before sharding
    # can silently discard a candidate or assign it to a padded output column.
    if (ids >= vocab_size).any():
        raise ValueError("rollout sampling support contains an ID outside the actor vocabulary")
    lengths = offsets[response_indices + 1] - offsets[response_indices]
    rows = torch.repeat_interleave(torch.arange(len(response_indices), device="cpu"), lengths)
    starts = offsets[response_indices] - lengths.cumsum(0) + lengths
    positions = torch.arange(rows.numel(), device="cpu") + torch.repeat_interleave(starts, lengths)
    selected_ids = ids[positions].long()
    local = (selected_ids >= vocab_start) & (selected_ids < vocab_start + local_vocab_size)
    keep = torch.zeros((len(response_indices), local_vocab_size), dtype=torch.bool, device=targets.device)
    keep[rows[local].to(targets.device), (selected_ids[local] - vocab_start).to(targets.device)] = True
    local_targets = targets - vocab_start
    target_on_shard = (local_targets >= 0) & (local_targets < local_vocab_size)
    kept = keep.gather(1, local_targets.clamp(0, local_vocab_size - 1).unsqueeze(1)).squeeze(1)
    # Async device assertion avoids a GPU -> CPU synchronization on the hot path.
    torch._assert_async(
        ((targets >= 0) & (targets < vocab_size) & (~target_on_shard | kept)).all(),
        "sampled token is absent from rollout sampling support",
    )
    return keep
