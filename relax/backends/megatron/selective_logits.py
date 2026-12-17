# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-owned selection plans for chunked SFT heads (not vocabulary pruning)."""

from argparse import Namespace
from copy import copy
from typing import Any

import torch
import torch.nn.functional as F

from relax.utils.sft_utils import align_sample_mask


def supports_selective_head_rows(output_layer: torch.nn.Module) -> bool:
    # Megatron's TE MXFP8 output head requires aligned GEMM dimensions.
    # Compaction can change a valid chunk into an unaligned one.
    try:
        from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear
    except ImportError:
        return True  # Older Megatron builds do not have this output head.
    return not isinstance(output_layer, TELMHeadColumnParallelLinear)


def _selected_rows(mask: torch.Tensor) -> tuple[int, torch.Tensor]:
    return mask.numel(), mask.reshape(-1).nonzero(as_tuple=True)[0]


def prepare_selective_logits(batch: dict, args: Namespace) -> None:
    """Attach per-microbatch indices before pinning/copying the CPU batch.

    The caller restricts this to CP=1 THD batches. Indices travel with the
    batch/packed metadata, including asynchronous copy stream lifetime. No CUDA
    nonzero, scalar reads, or cross-microbatch mutable state are used.
    """
    masks = batch["loss_masks"]
    full_mask = batch["full_loss_masks"]
    if full_mask.device.type != "cpu" or any(mask.device.type != "cpu" for mask in masks):
        raise ValueError("Selective logits plans must be prepared on CPU")
    if full_mask.ndim != 2 or full_mask.shape[0] != 1:
        raise ValueError("Selective logits plans require a single packed row")
    batch["selective_logit_rows"] = [_selected_rows(mask) for mask in masks]
    if args.enable_mtp_training:
        packed = batch["packed_seq_params"]
        packed.relax_sft_selective_mtp_rows = _mtp_rows(full_mask, packed, args.mtp_num_layers)
        packed.relax_sft_selective_full_rows = full_mask.shape[1]


def _mtp_rows(full_mask: torch.Tensor, packed: Any, depth: int) -> tuple[torch.Tensor, ...]:
    # Use MCore's packed roll so targets stay within each document.
    from megatron.core.transformer.multi_token_prediction import roll_tensor

    rows = []
    for _ in range(depth):
        [full_mask] = roll_tensor([full_mask], shifts=-1, dims=-1, cp_group=None, packed_seq_params=packed)
        rows.append(full_mask[0].nonzero(as_tuple=True)[0])
    return tuple(rows)


def prepare_selective_logits_from_cpu_masks(batch: dict, args: Namespace) -> None:
    """Plan CP1 rows from host masks retained during device packing."""
    masks = batch.get("selective_loss_masks_cpu")
    if masks is None:
        return

    pre_shifted = batch.get("unconcat_pre_shifted_labels") is not None
    samples = zip(masks, batch["total_lengths"], batch["response_lengths"], strict=True)
    aligned_masks = []
    for mask, total, response in samples:
        if mask.device.type != "cpu":
            raise ValueError("Selective logits masks must stay on CPU")
        aligned_masks.append(align_sample_mask(mask, total, response, pre_shifted))
    batch["selective_logit_rows"] = [_selected_rows(mask) for mask in aligned_masks]
    if not args.enable_mtp_training:
        return

    packed = batch["packed_seq_params"]
    offsets = packed.qsa_select_offsets_cpu
    padded_masks = []
    samples = zip(aligned_masks, batch["total_lengths"], batch["response_lengths"], strict=True)
    for i, (mask, total, response) in enumerate(samples):
        if total != response:
            mask = F.pad(mask, (total - response - 1, 1))
        width = total if args.allgather_cp else offsets[i + 1] - offsets[i]
        padded_masks.append(F.pad(mask, (0, width - total)))

    cpu_packed = copy(packed)
    cpu_packed.cu_seqlens_q = torch.tensor(packed.cu_seqlens_q_cpu, dtype=torch.int32)
    cpu_packed.cu_seqlens_q_padded = torch.tensor(offsets, dtype=torch.int32)
    full_mask = torch.cat(padded_masks)
    full_mask = F.pad(full_mask, (0, batch["tokens"].shape[1] - full_mask.numel()))[None]
    packed.relax_sft_selective_mtp_rows = _mtp_rows(full_mask, cpu_packed, args.mtp_num_layers)
    packed.relax_sft_selective_full_rows = full_mask.shape[1]


def prepare_selective_logits_contiguous(batch: dict, cp_size: int, cp_rank: int, *, masks_aligned: bool) -> None:
    """Select local predictor rows before allgather CP redistributes the
    loss."""
    masks = batch["loss_masks"] if masks_aligned else batch.get("selective_loss_masks_cpu")
    if masks is None:
        return
    width = batch["tokens"].shape[1]  # Global THD padding is already included.
    chunk_start = cp_rank * width
    main_rows = []
    seq_end = 0
    for mask, total, response in zip(masks, batch["total_lengths"], batch["response_lengths"], strict=True):
        if mask.device.type != "cpu" or mask.numel() != response:
            raise ValueError("Contiguous selective logits require one CPU mask entry per response token")
        seq_end += total
        # get_responses assigns target t to the rank owning predictor t - 1.
        # Intersect in response coordinates, including targets across a CP cut.
        predictor_start = seq_end - response - 1
        start = max(0, chunk_start - predictor_start)
        stop = min(response, chunk_start + width - predictor_start)
        if stop <= start:
            main_rows.append((0, torch.empty(0, dtype=torch.long)))
            continue

        # For full-document SFT the first target has no in-document predictor.
        # Keep its slot for redistribution, but never project the previous
        # document's last row. CPU prepacking has already shifted these masks.
        skip = int(total == response and start == 0)
        shift = int(total == response and masks_aligned)
        local = mask.reshape(-1)[start + skip - shift : stop - shift]
        indices = local.nonzero(as_tuple=True)[0]
        main_rows.append((stop - start, indices + skip if skip else indices))

    batch["selective_logit_rows"] = main_rows
    batch["selective_logit_rows_cp_size"] = cp_size


def prepare_selective_logits_zigzag(
    batch: dict, args: Namespace, cp_size: int, cp_rank: int, *, masks_aligned: bool
) -> None:
    """Plan CP-local head rows using CPU masks and the model's document
    boundaries."""
    from relax.utils.data import zigzag

    from .cp_utils import _slice_loss_mask_with_cp

    masks = batch["loss_masks"] if masks_aligned else batch.get("selective_loss_masks_cpu")
    if masks is None:
        return
    padded_lengths = batch.get("padded_total_lengths", [None] * len(masks))
    mtp_depth = args.mtp_num_layers if args.enable_mtp_training else 0
    if mtp_depth:
        packed = batch.get("vlm_packed_seq_params", batch["packed_seq_params"])
        offsets = packed.qsa_select_offsets_cpu

    samples = zip(masks, batch["total_lengths"], batch["response_lengths"], padded_lengths, strict=True)
    main_rows = []
    mtp_masks = [[] for _ in range(mtp_depth)]
    for i, (mask, total, response, padded) in enumerate(samples):
        if mask.device.type != "cpu":
            raise ValueError("Selective logits plans must be prepared on CPU")
        if not masks_aligned:
            mask = align_sample_mask(mask, total, response, pre_shifted=False)
        local_mask = _slice_loss_mask_with_cp(mask, total, response, "thd", None, padded, cp_size, cp_rank)
        main_rows.append(_selected_rows(local_mask))
        if not mtp_depth:
            continue

        width = offsets[i + 1] - offsets[i]
        segments = zigzag.ranges(width, cp_size, cp_rank)
        left_pad = 0 if total == response else total - response - 1
        full_mask = F.pad(mask, (left_pad, width - mask.numel() - left_pad + mtp_depth))
        for depth, local_masks in enumerate(mtp_masks, start=1):
            # Offset in document coordinates so a row can read its target from
            # a neighboring CP shard. Extra zeros prevent reads into the next document.
            local_masks.extend(full_mask[a + depth : b + depth] for a, b in segments)

    batch["selective_logit_rows"] = main_rows
    if not mtp_depth:
        return
    packed.relax_sft_selective_mtp_rows = tuple(torch.cat(parts).nonzero(as_tuple=True)[0] for parts in mtp_masks)
    packed.relax_sft_selective_full_rows = offsets[-1] // cp_size
    packed.relax_sft_selective_mtp_cp_size = cp_size
