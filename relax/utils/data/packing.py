# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-only bin packing shared by local and wholepack scheduling."""

from argparse import Namespace


def uses_mok_mxfp8(args: Namespace) -> bool:
    recipe = getattr(args, "fp8_recipe", None)
    return (
        getattr(args, "moe_megakernel_backend", None) == "mok"
        and bool(getattr(args, "fp8", None))
        and getattr(recipe, "value", recipe) == "mxfp8"
    )


def vl_cp_document_alignment(args: Namespace, tp_size: int, cp_size: int) -> int:
    """MoK MXFP8 needs a full tile on each TP/CP shard."""
    return tp_size * cp_size * (32 if uses_mok_mxfp8(args) else 2)


def fixed_mok_local_rows(args: Namespace) -> int:
    config = getattr(args, "moe_megakernel_backend_config", None)
    capacity = config.get("fixed_num_local_tokens") if isinstance(config, dict) else None
    if not isinstance(capacity, int) or capacity < 512 or capacity % 256:
        raise ValueError(
            "MoK MXFP8 with variable microbatches or CP-packed THD requires fixed_num_local_tokens "
            "in --moe-megakernel-backend-config to be an integer >= 512 divisible by 256"
        )
    return capacity


def streaming_mok_layout(args: Namespace) -> dict[str, int | None]:
    """Describe this consumer's packed document layout in global tokens."""
    cp = getattr(args, "context_parallel_size", 1)
    if uses_mok_mxfp8(args) and getattr(args, "qkv_format", None) == "thd":
        tp = args.tensor_model_parallel_size
        return {
            "document_alignment": vl_cp_document_alignment(args, tp, cp) if cp > 1 else 1,
            "workspace_tokens": fixed_mok_local_rows(args)
            * cp
            * (tp if getattr(args, "sequence_parallel", False) else 1),
        }
    return {"document_alignment": 1, "workspace_tokens": None}


def padded_document_length(length: int, alignment: int) -> int:
    return (length + alignment - 1) // alignment * alignment


def vl_cp_padded_lengths(lengths: list[int], args: Namespace, tp_size: int, cp_size: int) -> list[int]:
    """Physical lengths of unsplit Bridge documents before CP partitioning."""
    alignment = vl_cp_document_alignment(args, tp_size, cp_size)
    return [padded_document_length(length, alignment) for length in lengths]


def get_binpack_partitions(total_lengths: list[int], max_tokens_per_gpu: int) -> list[list[int]]:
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

    Returns a list of bins, each a sorted list of indices into ``total_lengths``.
    """
    bin_sums: list[int] = []
    bins: list[list[int]] = []
    # Stable descending sort, matching binpacking's revargsort tie-breaking.
    for index in sorted(range(len(total_lengths)), key=lambda i: -total_lengths[i]):
        length = total_lengths[index]
        candidates = [b for b in range(len(bin_sums)) if bin_sums[b] + length <= max_tokens_per_gpu]
        if candidates:
            # Least-loaded fit. min() keeps the lowest index on ties, like argmin.
            target = min(candidates, key=lambda b: bin_sums[b])
        else:
            bin_sums.append(0)
            bins.append([])
            target = len(bins) - 1
        bin_sums[target] += length
        bins[target].append(index)
    return [sorted(current_bin) for current_bin in bins]
