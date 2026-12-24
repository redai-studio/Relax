# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-only bin packing shared by local and wholepack scheduling."""

from argparse import Namespace
from math import lcm


def needs_unsplit_forward(args: Namespace, has_mm_inputs: bool = False) -> bool:
    """Whether the model packs its own VL inputs and splits them across CP
    ranks."""
    if getattr(args, "mimo_local_image_cp", False):
        return False
    # Whole-document CP needs a global row even with a separate vision packer.
    if getattr(args, "global_packed_thd_cp", False) and getattr(args, "uses_unsplit_forward", False):
        return True
    return not getattr(args, "multimodal_input_packer_path", None) and (
        has_mm_inputs or getattr(args, "is_vl_model", False) or getattr(args, "uses_unsplit_forward", False)
    )


def padded_token_budget(max_tokens: int, pad_size: int) -> int:
    if pad_size <= 0 or max_tokens < pad_size:
        raise ValueError(
            "CP padding must fit within max_tokens_per_gpu: "
            f"max_tokens_per_gpu={max_tokens}, local_pad_size={pad_size}"
        )
    return (max_tokens // pad_size) * pad_size


def vl_cp_document_alignment(args: Namespace, tp_size: int, cp_size: int) -> int:
    # The Qwen3.8 SFT recipes need a complete MXFP8 tile per local shard.
    local_rows = 32 if args.qwen38_sft_mok_packing else 2
    # Model-provided alignment applies to the full local shard.
    unsplit_alignment = getattr(args, "unsplit_token_alignment", 1)
    alignment = tp_size * cp_size * local_rows
    return lcm(alignment, cp_size * unsplit_alignment) if unsplit_alignment > 1 else alignment


def padded_document_length(length: int, alignment: int) -> int:
    return (length + alignment - 1) // alignment * alignment


def get_binpack_partitions(
    total_lengths: list[int], max_tokens_per_gpu: int, *, best_fit: bool = False
) -> list[list[int]]:
    """Worst-fit-decreasing bin packing, matching ms-swift's
    ``packing_strategy="binpack"``.

    ms-swift delegates packing to ``binpacking.to_constant_volume``, which sorts
    items by descending length and drops each into the *least loaded* bin it still
    fits in, opening a new bin only when none has room.

    Differs from the two existing helpers in ways that matter for cross-framework
    comparison: unlike :func:`relax.utils.data.seqlen_balancing.get_seqlen_balanced_partitions`
    (Karmarkar-Karp) every bin is guaranteed to respect ``max_tokens_per_gpu``,
    and unlike :func:`get_minimum_num_micro_batch_size` (plain first-fit, input
    order) it returns the assignment rather than just the count.

    ms-swift additionally packs over a rolling 1000-sample window; a Relax step
    carries at most ``global_batch_size // dp_size`` samples, so that window never
    closes and is not replicated here.

    For offline best-fit decreasing, pass best_fit=True to fill the tightest
    available bin first. Ties preserve bin creation order.

    Returns a list of bins, each a sorted list of indices into ``total_lengths``.
    """
    bin_sums: list[int] = []
    bins: list[list[int]] = []
    # Stable descending sort, matching binpacking's revargsort tie-breaking.
    for index in sorted(range(len(total_lengths)), key=lambda i: -total_lengths[i]):
        length = total_lengths[index]
        candidates = [b for b in range(len(bin_sums)) if bin_sums[b] + length <= max_tokens_per_gpu]
        if candidates:
            target = (max if best_fit else min)(candidates, key=bin_sums.__getitem__)
        else:
            bin_sums.append(0)
            bins.append([])
            target = len(bins) - 1
        bin_sums[target] += length
        bins[target].append(index)
    return [sorted(current_bin) for current_bin in bins]
