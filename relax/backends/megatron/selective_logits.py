# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-owned selection plans for chunked SFT heads (not vocabulary pruning)."""

from argparse import Namespace

import torch
import torch.nn.functional as F


CP_MULTIMODAL_LAYOUT_V1 = "postprocessed-document-zigzag-v1"


def supports_multimodal_zigzag_selection(batch: dict, args: Namespace, cp_size: int, *, masks_aligned: bool) -> bool:
    """Validate a provider-declared layout using producer-owned CPU metadata."""
    if getattr(args, "sft_selective_cp_mm_layout", None) != CP_MULTIMODAL_LAYOUT_V1:
        return False
    if getattr(args, "enable_mtp_training", False) or batch.get("unconcat_pre_shifted_labels") is not None:
        raise ValueError("Multimodal selective CP layout v1 requires MTP0 and ordinary next-token labels")
    packed = batch.get("vlm_packed_seq_params")
    if packed is None or not batch.get("cp_output_is_zigzag", False):
        raise ValueError("Multimodal selective CP layout requires document-aligned zigzag model outputs")
    offsets = getattr(packed, "qsa_select_offsets_cpu", None)
    boundaries = getattr(packed, "cu_seqlens_q_cpu", None)
    if not isinstance(offsets, (tuple, list)) or not isinstance(boundaries, (tuple, list)):
        raise ValueError("Multimodal selective CP layout requires host-owned physical document boundaries")
    if any(not isinstance(value, int) for value in (*offsets, *boundaries)):
        raise ValueError("Multimodal selective CP boundaries must be host integers")
    lengths, responses = batch["total_lengths"], batch["response_lengths"]
    padded = batch.get("padded_total_lengths")
    masks = batch.get("loss_masks" if masks_aligned else "selective_loss_masks_cpu")
    if (
        tuple(offsets) != tuple(boundaries)
        or len(offsets) != len(lengths) + 1
        or offsets[0] != 0
        or padded is None
        or masks is None
        or not len(lengths) == len(responses) == len(padded) == len(masks)
    ):
        raise ValueError("Multimodal selective CP metadata does not match its expanded documents")
    for index, (length, response, physical, mask) in enumerate(zip(lengths, responses, padded, masks, strict=True)):
        if (
            physical != offsets[index + 1] - offsets[index]
            or physical < length
            or physical % (2 * cp_size)
            or not 0 <= response <= length
            or not isinstance(mask, torch.Tensor)
            or mask.device.type != "cpu"
            or mask.ndim != 1
            or mask.numel() != response
        ):
            raise ValueError("Multimodal selective CP masks must match expanded response lengths and physical padding")
    return True


def supports_selective_head_rows(output_layer: torch.nn.Module) -> bool:
    # Megatron's TE MXFP8 output head requires aligned GEMM dimensions.
    # Compaction can change a valid chunk into an unaligned one.
    try:
        from megatron.core.extensions.transformer_engine import TELMHeadColumnParallelLinear
    except ImportError:
        return True  # Older Megatron builds do not have this output head.
    return not isinstance(output_layer, TELMHeadColumnParallelLinear)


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
    """Build the same plan for normal PP training without reading GPU
    tensors."""
    from copy import copy

    from relax.utils.sft_utils import align_loss_mask_for_sft

    packed = batch["packed_seq_params"]
    cpu_packed = copy(packed)
    cpu_packed.cu_seqlens_q = torch.tensor(packed.cu_seqlens_q_cpu, dtype=torch.int32)
    physical = packed.qsa_select_offsets_cpu
    cpu_packed.cu_seqlens_q_padded = torch.tensor(physical, dtype=torch.int32)
    masks, full_masks = [], []
    for i, (mask, total, response) in enumerate(
        zip(batch["selective_loss_masks_cpu"], batch["total_lengths"], batch["response_lengths"], strict=True)
    ):
        if mask.device.type != "cpu":
            raise ValueError("Selective logits masks must stay on CPU")
        if batch.get("unconcat_pre_shifted_labels") is None and total == response:
            mask = align_loss_mask_for_sft(mask)
        masks.append(mask)
        if total != response:
            mask = F.pad(mask, (total - response - 1, 1))
        # allgather CP1 concatenates logical lengths and extends the last
        # physical segment; regular THD may append a separate padding segment.
        width = total if args.allgather_cp else physical[i + 1] - physical[i]
        full_masks.append(F.pad(mask, (0, width - total)))
    full_mask = torch.cat(full_masks)
    full_mask = F.pad(full_mask, (0, batch["tokens"].shape[1] - full_mask.numel()))[None]
    cpu_batch = {"loss_masks": masks, "full_loss_masks": full_mask, "packed_seq_params": cpu_packed}
    prepare_selective_logits(cpu_batch, args)
    batch["selective_logit_rows"] = cpu_batch["selective_logit_rows"]
    if args.enable_mtp_training:
        packed.relax_sft_selective_mtp_rows = cpu_packed.relax_sft_selective_mtp_rows
        packed.relax_sft_selective_full_rows = cpu_packed.relax_sft_selective_full_rows


def prepare_selective_logits_zigzag(
    batch: dict, args: Namespace, cp_size: int, cp_rank: int, *, masks_aligned: bool
) -> None:
    """Plan CP-local head rows using the CPU masks and the model's document
    boundaries."""
    from relax.utils.sft_utils import align_loss_mask_for_sft

    from .cp_utils import _slice_loss_mask_with_cp

    packed = batch.get("vlm_packed_seq_params", batch["packed_seq_params"])
    offsets = packed.qsa_select_offsets_cpu
    masks = batch["loss_masks"] if masks_aligned else batch["selective_loss_masks_cpu"]
    padded_lengths = batch.get("padded_total_lengths", [None] * len(masks))
    mtp_depth = args.mtp_num_layers if args.enable_mtp_training else 0
    main_rows = []
    mtp_masks = [[] for _ in range(mtp_depth)]
    for i, (mask, total, response, padded) in enumerate(
        zip(masks, batch["total_lengths"], batch["response_lengths"], padded_lengths, strict=True)
    ):
        if mask.device.type != "cpu":
            raise ValueError("Selective logits plans must be prepared on CPU")
        if not masks_aligned and total == response:
            mask = align_loss_mask_for_sft(mask)
        local_mask = _slice_loss_mask_with_cp(mask, total, response, "thd", None, padded, cp_size, cp_rank)
        main_rows.append((local_mask.numel(), local_mask.nonzero(as_tuple=True)[0]))
        if not mtp_depth:
            continue

        width = offsets[i + 1] - offsets[i]
        front = cp_rank
        back = 2 * cp_size - cp_rank - 1
        chunk = width // (2 * cp_size)
        left_pad = 0 if total == response else total - response - 1
        full_mask = F.pad(mask, (left_pad, width - mask.numel() - left_pad + mtp_depth))
        for depth, local_masks in enumerate(mtp_masks, start=1):
            # Offset in document coordinates so a row can read its target from
            # a neighboring CP shard. Extra zeros prevent reads into the next document.
            local_masks.extend(
                (
                    full_mask[front * chunk + depth : (front + 1) * chunk + depth],
                    full_mask[back * chunk + depth : (back + 1) * chunk + depth],
                )
            )

    batch["selective_logit_rows"] = main_rows
    batch["selective_logit_rows_cp_size"] = cp_size
    if mtp_depth:
        packed.relax_sft_selective_mtp_rows = tuple(torch.cat(masks).nonzero(as_tuple=True)[0] for masks in mtp_masks)
        packed.relax_sft_selective_full_rows = offsets[-1] // cp_size
        packed.relax_sft_selective_mtp_cp_size = cp_size
