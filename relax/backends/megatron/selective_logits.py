# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-owned selection plans for chunked SFT heads (not vocabulary pruning)."""

from argparse import Namespace
from collections.abc import Callable

import torch
import torch.nn.functional as F

from relax.utils.env import Envs
from relax.utils.sft_utils import align_sample_mask


def supports_selective_head_rows(output_layer: torch.nn.Module) -> bool:
    # Megatron's TE MXFP8 output head requires aligned GEMM dimensions.
    # Compaction can change a valid chunk into an unaligned one.
    try:
        from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear
    except ImportError:
        return True  # Older Megatron builds do not have this output head.
    return not isinstance(output_layer, TELMHeadColumnParallelLinear)


def plan_sft_rows(batch: dict, args: Namespace, cp_size: int, cp_rank: int, *, packed_on_cpu: bool) -> None:
    """Use the masks available on the host.

    Never read masks back from an accelerator.
    """
    # CPU packing already aligned the masks. Device packing retains the raw CPU copy.
    if not packed_on_cpu and batch.get("selective_loss_masks_cpu") is None:
        return
    if cp_size > 1:
        prepare_selective_logits_zigzag(batch, args, cp_size, cp_rank, masks_aligned=packed_on_cpu)
    elif packed_on_cpu:
        prepare_selective_logits(batch, args)
    else:
        prepare_selective_logits_from_cpu_masks(batch, args)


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
    batch["selective_logit_rows"] = [
        (mask.numel(), torch.nonzero(mask.reshape(-1) != 0, as_tuple=True)[0]) for mask in masks
    ]
    if not args.enable_mtp_training:
        return

    # Use exactly MCore's packed roll, on CPU with no process group. The model
    # supplies next-token labels and the unrolled full mask to process_mtp_loss.
    from megatron.core.transformer.multi_token_prediction import roll_tensor

    packed = batch["packed_seq_params"]
    rows = []
    for _ in range(args.mtp_num_layers):
        [full_mask] = roll_tensor([full_mask], shifts=-1, dims=-1, cp_group=None, packed_seq_params=packed)
        rows.append(torch.nonzero(full_mask[0] != 0, as_tuple=True)[0])
    packed.relax_sft_selective_mtp_rows = tuple(rows)
    packed.relax_sft_selective_full_rows = full_mask.shape[1]


def prepare_selective_logits_from_cpu_masks(batch: dict, args: Namespace) -> None:
    """Rebuild the packed CP1 mask from the CPU copies kept for pipeline
    training."""
    from copy import copy

    packed = batch["packed_seq_params"]
    cpu_packed = copy(packed)
    cpu_packed.cu_seqlens_q = torch.tensor(packed.cu_seqlens_q_cpu, dtype=torch.int32)
    offsets = packed.qsa_select_offsets_cpu
    cpu_packed.cu_seqlens_q_padded = torch.tensor(offsets, dtype=torch.int32)

    pre_shifted = batch.get("unconcat_pre_shifted_labels") is not None
    samples = zip(batch["selective_loss_masks_cpu"], batch["total_lengths"], batch["response_lengths"], strict=True)
    masks, padded_masks = [], []
    for i, (mask, total, response) in enumerate(samples):
        if mask.device.type != "cpu":
            raise ValueError("Selective logits masks must stay on CPU")
        mask = align_sample_mask(mask, total, response, pre_shifted)
        masks.append(mask)
        if total != response:
            mask = F.pad(mask, (total - response - 1, 1))
        # allgather CP1 concatenates logical lengths and extends the last
        # physical segment; regular THD may append a separate padding segment.
        width = total if args.allgather_cp else offsets[i + 1] - offsets[i]
        padded_masks.append(F.pad(mask, (0, width - total)))

    full_mask = torch.cat(padded_masks)
    full_mask = F.pad(full_mask, (0, batch["tokens"].shape[1] - full_mask.numel()))[None]
    cpu_batch = {"loss_masks": masks, "full_loss_masks": full_mask, "packed_seq_params": cpu_packed}
    prepare_selective_logits(cpu_batch, args)
    batch["selective_logit_rows"] = cpu_batch["selective_logit_rows"]
    if not args.enable_mtp_training:
        return
    packed.relax_sft_selective_mtp_rows = cpu_packed.relax_sft_selective_mtp_rows
    packed.relax_sft_selective_full_rows = cpu_packed.relax_sft_selective_full_rows


def prepare_selective_logits_zigzag(
    batch: dict, args: Namespace, cp_size: int, cp_rank: int, *, masks_aligned: bool
) -> None:
    """Plan CP-local head rows using CPU masks and the model's document
    boundaries."""
    from relax.utils.data import zigzag

    from .cp_utils import _slice_loss_mask_with_cp

    masks = batch["loss_masks"] if masks_aligned else batch["selective_loss_masks_cpu"]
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
        main_rows.append((local_mask.numel(), local_mask.nonzero(as_tuple=True)[0]))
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
    batch["selective_logit_rows_cp_size"] = cp_size
    if not mtp_depth:
        return
    packed.relax_sft_selective_mtp_rows = tuple(torch.cat(parts).nonzero(as_tuple=True)[0] for parts in mtp_masks)
    packed.relax_sft_selective_full_rows = offsets[-1] // cp_size
    packed.relax_sft_selective_mtp_cp_size = cp_size


def main_head_rows(batch: dict, lm_head_forward: Callable) -> list[tuple[int, torch.Tensor]] | None:
    """Use the batch plan only with the head and CP group it was prepared
    for."""
    from megatron.core import mpu

    plans = batch.get("selective_logit_rows")
    cp_size = batch.get("dynamic_cp_size") or mpu.get_context_parallel_world_size()
    if batch.get("selective_logit_rows_cp_size", 1) != cp_size:
        return None
    if not getattr(lm_head_forward, "_relax_supports_selective_rows", True):
        return None
    if plans and cp_size == 1 and Envs.RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS:
        # Multimodal expansion can change which rows the final mask supervises.
        coverage = []
        for mask, (full_rows, indices) in zip(batch["loss_masks"], plans, strict=True):
            flat = mask.reshape(-1)
            if flat.numel() != full_rows or flat.device != indices.device:
                raise ValueError("Selective SFT logits metadata does not match the loss mask")
            kept = torch.zeros_like(flat, dtype=torch.bool).index_fill_(0, indices, True)
            coverage.append(((flat == 0) | kept).all())
        torch._assert_async(torch.stack(coverage).all(), "Selective SFT logits omit supervised rows")
    return plans
