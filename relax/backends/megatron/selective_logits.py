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


def _prediction_masks(batch: dict, packed_on_cpu: bool) -> list[torch.Tensor]:
    """Reuse the aligned CPU masks or align the host copies kept during device
    packing."""
    masks = batch["loss_masks"] if packed_on_cpu else batch["selective_loss_masks_cpu"]
    if any(mask.device.type != "cpu" for mask in masks):
        raise ValueError("Selective logits plans must be prepared on CPU")
    if packed_on_cpu:
        return masks

    pre_shifted = batch.get("unconcat_pre_shifted_labels") is not None
    samples = zip(masks, batch["total_lengths"], batch["response_lengths"], strict=True)
    return [align_sample_mask(mask, total, response, pre_shifted) for mask, total, response in samples]


def prepare_selective_logits(batch: dict, args: Namespace, *, packed_on_cpu: bool = True) -> None:
    """Plan CP1 rows.

    Only MTP needs a full packed mask on the host.
    """
    masks = _prediction_masks(batch, packed_on_cpu)
    if packed_on_cpu:
        full_mask = batch["full_loss_masks"]
        if full_mask.device.type != "cpu":
            raise ValueError("Selective logits plans must be prepared on CPU")
        if full_mask.ndim != 2 or full_mask.shape[0] != 1:
            raise ValueError("Selective logits plans require a single packed row")
    batch["selective_logit_rows"] = [_selected_rows(mask) for mask in masks]
    if not args.enable_mtp_training:
        return

    packed = batch["packed_seq_params"]
    cpu_packed = packed
    if not packed_on_cpu:
        full_mask, cpu_packed = _rebuild_mtp_mask(batch, masks, args)
    packed.relax_sft_selective_mtp_rows = _mtp_rows(full_mask, cpu_packed, args.mtp_num_layers)
    packed.relax_sft_selective_full_rows = full_mask.shape[1]


def _rebuild_mtp_mask(batch: dict, masks: list[torch.Tensor], args: Namespace) -> tuple[torch.Tensor, Any]:
    """Reproduce device packing on the host without reading back CUDA
    tensors."""
    packed = batch["packed_seq_params"]
    offsets = packed.qsa_select_offsets_cpu
    padded_masks = []
    samples = zip(masks, batch["total_lengths"], batch["response_lengths"], strict=True)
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
    return full_mask, cpu_packed


def _mtp_rows(full_mask: torch.Tensor, packed: Any, depth: int) -> tuple[torch.Tensor, ...]:
    # Use MCore's packed roll so targets stay within each document.
    from megatron.core.transformer.multi_token_prediction import roll_tensor

    rows = []
    for _ in range(depth):
        [full_mask] = roll_tensor([full_mask], shifts=-1, dims=-1, cp_group=None, packed_seq_params=packed)
        rows.append(full_mask[0].nonzero(as_tuple=True)[0])
    return tuple(rows)


def prepare_selective_logits_contiguous(batch: dict, cp_rank: int, response_masks: list[torch.Tensor]) -> None:
    """Select local predictors using unshifted CPU masks in response
    coordinates."""
    from .cp_utils import contiguous_response_slices

    width = batch["tokens"].shape[1]  # Global THD padding is already included.
    main_rows = []
    seq_end = 0
    for mask, total, response in zip(response_masks, batch["total_lengths"], batch["response_lengths"], strict=True):
        if mask.device.type != "cpu" or mask.numel() != response:
            raise ValueError("Contiguous selective logits require one CPU mask entry per response token")
        seq_end += total
        _, rows = contiguous_response_slices(seq_end, response, cp_rank, width)
        local = mask.reshape(-1)[rows]
        # Keep the first target's slot, but never predict it from the preceding document.
        if total == response and rows.start == 0:
            main_rows.append((local.numel(), local[1:].nonzero(as_tuple=True)[0] + 1))
        else:
            main_rows.append(_selected_rows(local))

    batch["selective_logit_rows"] = main_rows


def prepare_selective_logits_zigzag(
    batch: dict, args: Namespace, cp_size: int, cp_rank: int, *, packed_on_cpu: bool
) -> None:
    """Plan CP-local head rows using CPU masks and the model's document
    boundaries."""
    from relax.utils.data import zigzag

    from .cp_utils import _slice_loss_mask_with_cp

    masks = _prediction_masks(batch, packed_on_cpu)
    padded_lengths = batch.get("padded_total_lengths", [None] * len(masks))
    mtp_depth = args.mtp_num_layers if args.enable_mtp_training else 0
    if mtp_depth:
        packed = batch.get("vlm_packed_seq_params", batch["packed_seq_params"])
        offsets = packed.qsa_select_offsets_cpu

    samples = zip(masks, batch["total_lengths"], batch["response_lengths"], padded_lengths, strict=True)
    main_rows = []
    mtp_masks = [[] for _ in range(mtp_depth)]
    for i, (mask, total, response, padded) in enumerate(samples):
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
