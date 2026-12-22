# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import os
from argparse import Namespace
from collections.abc import Callable, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import mpu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training.global_vars import get_args
from torch.nn.utils.rnn import pad_sequence

from relax.engine.sft.runtime import is_embedding_sft_mode, is_preference_mode, is_sft_mode
from relax.utils import device as device_utils
from relax.utils import tracking_utils
from relax.utils.data import zigzag
from relax.utils.data.data import get_minimum_num_micro_batch_size
from relax.utils.data.packing import (
    get_binpack_partitions,
    padded_document_length,
    padded_token_budget,
    vl_cp_document_alignment,
)
from relax.utils.data.seqlen_balancing import get_seqlen_balanced_partitions
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.metrics.metric_utils import compute_rollout_step
from relax.utils.misc import load_function
from relax.utils.multimodal.stats import count_images, get_multimodal_token_counts
from relax.utils.opd.opd_utils import OPD_ROLLOUT_LOG_SKIP_FIELDS
from relax.utils.sampling_mask import SAMPLING_MASK_FIELDS
from relax.utils.straggler import straggler_rollout_end
from relax.utils.timer import Timer
from relax.utils.training import train_metric_utils
from relax.utils.training.data_fields import PREFERENCE_DATA_FIELDS
from relax.utils.training.flops_counter import FlopsCounter
from relax.utils.training.preference_utils import pack_preference_pair_indices
from relax.utils.types import RolloutBatch

from .cp_utils import (
    dynamic_cp_split_data,
    get_sum_of_sample_mean,
    maybe_padded_total_lengths,
    needs_unsplit_forward,
    slice_bshd_contiguous_cp,
    slice_log_prob_with_cp,
    slice_with_cp,
    zigzag_cp_bounds,
)
from .qsa_layout_metadata import bind_physical_layout, rebind_mapped_layout, valid_physical_layout


logger = get_logger(__name__)
_load_multimodal_input_packer = cache(load_function)

ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY = "rollout_mini_local_sample_counts"
ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY = "rollout_mini_global_sample_counts"
ROLLOUT_MINI_PROMPT_GROUP_COUNTS_KEY = "rollout_mini_prompt_group_counts"


class PrepackedBatch(dict):
    """Marker dict for SFT micro-batches that have already gone through
    ``get_batch`` on the prefetch worker.

    ``get_batch`` short-circuits on ``isinstance(batch, PrepackedBatch)`` so
    the second pass on the training thread only moves data to device without
    re-doing CP splitting / packed-seq bookkeeping.
    """

    __slots__ = ()


@dataclass(frozen=True)
class RolloutMiniBatchPlan:
    num_rollout_minis: int
    mini_rollout_batch_size: int
    fixed_n_samples_per_prompt: int | None
    mini_global_samples: int | None
    mini_local_sample_request: int | None


def build_rollout_minibatch_plan(args: Namespace, dp_size: int) -> RolloutMiniBatchPlan:
    """Build a prompt-group based mini plan for one rollout partition."""
    if dp_size <= 0:
        raise ValueError(f"dp_size must be positive, got {dp_size}")

    rollout_batch_size = int(args.rollout_batch_size)
    n_samples_per_prompt = int(args.n_samples_per_prompt)
    if rollout_batch_size <= 0:
        raise ValueError(f"rollout_batch_size must be positive, got {rollout_batch_size}")
    if n_samples_per_prompt <= 0:
        raise ValueError(f"n_samples_per_prompt must be positive, got {n_samples_per_prompt}")

    num_rollout_minis = args.num_steps_per_rollout
    if num_rollout_minis is None:
        global_batch_size = args.global_batch_size
        if global_batch_size is None:
            raise ValueError("global_batch_size is required when num_steps_per_rollout is not set")
        total_samples = rollout_batch_size * n_samples_per_prompt
        if total_samples % global_batch_size != 0:
            raise ValueError(
                "rollout_batch_size * n_samples_per_prompt must be divisible by global_batch_size "
                f"when deriving rollout minis, got {total_samples=} and {global_batch_size=}"
            )
        num_rollout_minis = total_samples // global_batch_size

    num_rollout_minis = int(num_rollout_minis)
    if num_rollout_minis <= 0:
        raise ValueError(f"num_rollout_minis must be positive, got {num_rollout_minis}")
    if rollout_batch_size % num_rollout_minis != 0:
        raise ValueError(
            "rollout_batch_size must be divisible by num_rollout_minis, "
            f"got rollout_batch_size={rollout_batch_size}, num_rollout_minis={num_rollout_minis}"
        )

    mini_rollout_batch_size = rollout_batch_size // num_rollout_minis
    if mini_rollout_batch_size <= 0:
        raise ValueError(f"mini_rollout_batch_size must be positive, got {mini_rollout_batch_size}")
    # IdentityWindowSampler requests logical Sample.index identities, then
    # places their context rows across DPs. A prompt group may span DPs;
    # only the global sample count (after n_samples_per_prompt) must divide DP.
    mini_global_samples = mini_rollout_batch_size * n_samples_per_prompt
    if mini_global_samples % dp_size != 0:
        raise ValueError(
            "mini_rollout_batch_size * n_samples_per_prompt must be divisible by data parallel size, "
            f"got mini_global_samples={mini_global_samples}, dp_size={dp_size}"
        )

    global_batch_size = args.global_batch_size
    if global_batch_size is not None and int(global_batch_size) != mini_global_samples:
        raise ValueError(
            "global_batch_size must match the fixed-n_samples rollout mini size in phase 1, "
            f"got global_batch_size={global_batch_size}, expected={mini_global_samples}"
        )

    return RolloutMiniBatchPlan(
        num_rollout_minis=num_rollout_minis,
        mini_rollout_batch_size=mini_rollout_batch_size,
        fixed_n_samples_per_prompt=n_samples_per_prompt,
        mini_global_samples=mini_global_samples,
        mini_local_sample_request=mini_global_samples // dp_size,
    )


def _same_scalar_value(lhs: Any, rhs: Any) -> bool:
    if isinstance(lhs, torch.Tensor) and isinstance(rhs, torch.Tensor):
        return torch.equal(lhs, rhs)
    return lhs == rhs


def concat_rollout_batches(rollout_batches: Sequence[RolloutBatch]) -> RolloutBatch:
    """Concatenate rollout mini windows while preserving scalar metadata."""
    if not rollout_batches:
        raise ValueError("rollout_batches must not be empty")

    merged: RolloutBatch = {}
    tensor_batches: dict[str, list[torch.Tensor]] = {}
    scalar_values: dict[str, Any] = {}

    for batch in rollout_batches:
        if batch is None:
            raise ValueError("rollout_batches must not contain None")
        batch_size = len(batch.get("total_lengths", []))
        if batch_size <= 0:
            raise ValueError("rollout mini batch must contain at least one sample")

        for key, value in batch.items():
            if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
                if key not in merged:
                    merged[key] = []
                merged[key].extend(value)
            elif isinstance(value, torch.Tensor) and value.ndim > 0 and value.size(0) == batch_size:
                tensor_batches.setdefault(key, []).append(value)
            else:
                if key in scalar_values:
                    if not _same_scalar_value(scalar_values[key], value):
                        raise ValueError(f"Scalar rollout field {key!r} differs across mini batches")
                else:
                    scalar_values[key] = value

    for key, tensors in tensor_batches.items():
        if key in merged:
            raise ValueError(f"Rollout field {key!r} appears as both list-like and tensor-like")
        merged[key] = torch.cat(tensors, dim=0)

    for key, value in scalar_values.items():
        if key in merged:
            raise ValueError(f"Rollout field {key!r} appears as both scalar and batched data")
        merged[key] = value

    return merged


PAD_RULES = {
    # shape like [1, 128, 1036]
    "input_features": dict(
        transpose=(0, 2),
        padding_value=0.0,
    ),
    # shape like [1, 1036]
    "feature_attention_mask": dict(
        transpose=(0, 1),
        padding_value=0,
    ),
}


def _round_up_to_microbatch_group(num_microbatches: torch.Tensor, microbatch_group_size: int) -> torch.Tensor:
    return torch.clamp(
        (num_microbatches + microbatch_group_size - 1) // microbatch_group_size * microbatch_group_size,
        min=1,
    )


def _get_micro_batch_token_capacity(args: Namespace, max_tokens: int, cp_size: int) -> int:
    if args.allgather_cp or getattr(args, "mimo_local_image_cp", False):
        pad_size = mpu.get_tensor_model_parallel_world_size() * args.data_pad_size_multiplier
        max_tokens = padded_token_budget(max_tokens, pad_size)
    return max_tokens * cp_size


def _get_first_fit_partitions(total_lengths: Sequence[int], capacity: int) -> list[list[int]]:
    partitions: list[list[int]] = []
    partition_token_counts: list[int] = []
    for sample_idx, length in enumerate(total_lengths):
        length = int(length)
        for partition_idx, token_count in enumerate(partition_token_counts):
            if token_count + length <= capacity:
                partitions[partition_idx].append(sample_idx)
                partition_token_counts[partition_idx] += length
                break
        else:
            partitions.append([sample_idx])
            partition_token_counts.append(length)
    return partitions


def _partitions_fit_capacity_or_singleton_oversize(
    partitions: Sequence[Sequence[int]],
    partition_token_counts: Sequence[int],
    total_lengths: Sequence[int],
    capacity: int,
) -> bool:
    return all(
        token_count <= capacity or (len(partition) == 1 and int(total_lengths[partition[0]]) > capacity)
        for partition, token_count in zip(partitions, partition_token_counts)
    )


def _get_capacity_safe_balanced_partitions(
    total_lengths: Sequence[int], num_partitions: int, capacity: int
) -> list[list[int]]:
    partitions = get_seqlen_balanced_partitions(total_lengths, num_partitions, equal_size=False)
    partition_token_counts = [sum(int(total_lengths[idx]) for idx in partition) for partition in partitions]
    if _partitions_fit_capacity_or_singleton_oversize(partitions, partition_token_counts, total_lengths, capacity):
        return partitions

    balanced_max_tokens = max(partition_token_counts)
    partitions = _get_first_fit_partitions(total_lengths, capacity)
    partition_token_counts = [sum(int(total_lengths[idx]) for idx in partition) for partition in partitions]
    if len(partitions) > num_partitions or not _partitions_fit_capacity_or_singleton_oversize(
        partitions, partition_token_counts, total_lengths, capacity
    ):
        raise RuntimeError(
            "first-fit dynamic microbatch partitions cannot satisfy the synchronised schedule: "
            f"first_fit_partitions={len(partitions)}, num_partitions={num_partitions}, capacity={capacity}"
        )

    _split_to_count(partitions, partition_token_counts, total_lengths, num_partitions)

    flat_indices = [idx for partition in partitions for idx in partition]
    if sorted(flat_indices) != list(range(len(total_lengths))) or not _partitions_fit_capacity_or_singleton_oversize(
        partitions, partition_token_counts, total_lengths, capacity
    ):
        raise RuntimeError("capacity-safe dynamic microbatch partitioning produced an invalid partition")

    logger.warning(
        "Balanced dynamic microbatches violated token capacity; using first-fit partitions with any oversized "
        "samples isolated: "
        f"balanced_max_tokens={balanced_max_tokens}, capacity={capacity}, num_partitions={num_partitions}"
    )
    return partitions


def _split_to_count(
    partitions: list[list[int]], partition_token_counts: list[int], total_lengths: Sequence[int], num_partitions: int
) -> None:
    while len(partitions) < num_partitions:
        splittable = [idx for idx, partition in enumerate(partitions) if len(partition) > 1]
        if not splittable:
            raise RuntimeError(
                "dynamic microbatch partitions cannot be split into the synchronised number of non-empty batches: "
                f"current={len(partitions)}, requested={num_partitions}"
            )
        partition_idx = max(splittable, key=lambda idx: (partition_token_counts[idx], -idx))
        partition = partitions[partition_idx]
        sample_idx = max(partition, key=lambda idx: (int(total_lengths[idx]), -idx))
        partition.remove(sample_idx)
        sample_length = int(total_lengths[sample_idx])
        partition_token_counts[partition_idx] -= sample_length
        partitions.append([sample_idx])
        partition_token_counts.append(sample_length)


def _extract_sample_vision_patches(rollout_data: dict[str, Any], num_samples: int) -> list[int]:
    """Best-effort per-sample visual patch count extraction via shared grid
    helper."""
    mm_inputs = rollout_data.get("multimodal_train_inputs")
    if not isinstance(mm_inputs, Sequence) or len(mm_inputs) != num_samples:
        return [0] * num_samples
    from relax.utils.utils import _extract_image_grids

    counts: list[int] = []
    for entry in mm_inputs:
        if entry is None:
            counts.append(0)
            continue
        grids = _extract_image_grids(entry)
        counts.append(sum(t * h * w for t, h, w in grids))
    return counts


def plan_step_runtime_balanced_dp(
    total_lengths: Sequence[int],
    *,
    dp_size: int,
    token_capacity: int,
    cost_model: Any,
    bucket: Any = None,
    vision_patches: Sequence[int] | None = None,
    sparse_budgets: Sequence[int] | None = None,
    vpp_group_size: int = 1,
) -> Any:
    """Build a capacity-safe, VPP-aligned cross-DP runtime-balanced plan.

    Automatically falls back to seqlen-based LPT when ``cost_model`` has not
    passed chronological holdout validation for ``bucket``.
    """
    from relax.utils.data.runtime_balancing import (
        CostBucketKey,
        SampleCostSpec,
        plan_dp_runtime_balanced_partitions,
    )

    specs = [
        SampleCostSpec(
            sample_idx=idx,
            seq_len=int(length),
            vision_patches=int(vision_patches[idx]) if vision_patches is not None else 0,
            sparse_budget=int(sparse_budgets[idx]) if sparse_budgets is not None else 0,
        )
        for idx, length in enumerate(total_lengths)
    ]
    return plan_dp_runtime_balanced_partitions(
        specs,
        dp_size=dp_size,
        token_capacity=token_capacity,
        cost_model=cost_model,
        bucket=bucket if bucket is not None else CostBucketKey(),
        vpp_group_size=vpp_group_size,
    )


def _get_seqlen_partitions_with_dummy_padding(
    seqlens: list[int],
    num_partitions: int,
    capacity: int,
    packing_strategy: str = "balanced",
    *,
    lpt: bool = False,
) -> tuple[list[list[int]], set[int]]:
    if packing_strategy == "binpack":
        partitions = get_binpack_partitions(seqlens, capacity)
        if lpt and len(partitions) < num_partitions:
            loads = [sum(seqlens[i] for i in part) for part in partitions]
            _split_to_count(partitions, loads, seqlens, min(num_partitions, len(seqlens)))
    else:
        real_partition_count = min(len(seqlens), num_partitions)
        partitions = _get_capacity_safe_balanced_partitions(seqlens, real_partition_count, capacity)
    real_partition_count = len(partitions)
    assert real_partition_count <= num_partitions, (
        f"{real_partition_count} partitions > num_partitions={num_partitions}"
    )
    dummy_offsets: set[int] = set()
    if real_partition_count < num_partitions:
        shortest_partition = min(partitions, key=lambda partition: sum(seqlens[index] for index in partition))
        for offset in range(real_partition_count, num_partitions):
            partitions.append(list(shortest_partition))
            dummy_offsets.add(offset)
    return partitions, dummy_offsets


def plan_sft_prepack(
    args: Namespace, samples: list[int], num_partitions: int | None = None
) -> tuple[list[list[int]], set[int]]:
    """Plan the local CPU window or align it to the DP-wide microbatch
    count."""
    capacity = _get_micro_batch_token_capacity(args, args.max_tokens_per_gpu, mpu.get_context_parallel_world_size())
    if num_partitions is None:
        if args.sft_packing_strategy == "binpack":
            return get_binpack_partitions(samples, capacity), set()
        num_partitions = get_minimum_num_micro_batch_size(samples, capacity)
    lpt = getattr(args, "sft_dp_balance_strategy", "kk") == "lpt"
    return _get_seqlen_partitions_with_dummy_padding(
        samples, num_partitions, capacity, args.sft_packing_strategy, lpt=lpt
    )


def pad_and_flatten(
    tensor_list,
    transpose=None,
    padding_value=0,
):
    """Pad a list of variable-length tensors to the same length and then
    flatten them.

    This function:
    1. Padding is applied along dim=0 by default, pass 'transpose' to swap dimensions
       before and after padding;
    2. Pad all tensors in the tensor list to match the longest tensor in the list.;
    3. Concatenates the padded tensors along the first dimension;
    4. Returns the concatenated tensor and a list of lengths (size of padding dim) for
       each padded tensor.

    Args:
        tensor_list (List[Tensor]):
            A list of tensors. The first dimension is treated as the variable-length
            dimension.
        transpose (Tuple[int, int] or None, optional):
            If not None, each tensor is transposed with `t.transpose(*transpose)`
            before padding, and each padded tensor is transposed back with the same
            arguments afterward.
        padding_value (float or int, optional):
            Value used for padding shorter tensors up to the maximum length.

    Returns:
        Tuple[Tensor, List[int]]:
            - A single concatenated tensor of all padded tensors along dim 0.
            - A list of integers indicating the size of padding dim for each
              padded tensor.

    Note:
        - When `len(tensor_list) == 1`, no padding is performed. The single tensor
          is returned as-is along with its length in a list.
        - This function assumes that all tensors are compatible for padding and
          concatenation after any optional transpose.
    """
    if len(tensor_list) == 1:
        t = tensor_list[0]
        return t, [t.size(0)]

    if transpose is not None:
        # Pad time independently of the number of media items/chunks. Using
        # pad_sequence after transposing would require identical chunk counts
        # across samples (or incorrectly broadcast a singleton chunk).
        max_length = max(t.transpose(*transpose).size(0) for t in tensor_list)
        padded_list = []
        for tensor in tensor_list:
            transposed = tensor.transpose(*transpose)
            padding = [0] * (2 * transposed.ndim)
            padding[-1] = max_length - transposed.size(0)
            padded_list.append(F.pad(transposed, padding, value=padding_value).transpose(*transpose))
        return torch.cat(padded_list, dim=0), [t.size(0) for t in tensor_list]

    padded = pad_sequence(
        tensor_list,
        batch_first=True,
        padding_value=padding_value,
    )

    padded_list = [t for t in padded]  # noqa: C416

    num_items = [t.size(0) for t in padded_list]
    return torch.cat(padded_list, dim=0), num_items


def _build_allgather_thd_metadata(
    sequence_lengths: Sequence[int], physical_total_length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Build separate real and physical THD metadata for allgather CP."""
    if not sequence_lengths:
        raise ValueError("allgather THD metadata requires at least one sequence")

    real_cu_list = [0]
    for sequence_length in sequence_lengths:
        real_cu_list.append(real_cu_list[-1] + int(sequence_length))

    real_total_length = real_cu_list[-1]
    if physical_total_length < real_total_length:
        raise ValueError(
            f"physical_total_length={physical_total_length} is smaller than real_total_length={real_total_length}"
        )

    real_cu_seqlens = torch.tensor(real_cu_list, dtype=torch.int32, device=device)
    padded_cu_list = real_cu_list
    if physical_total_length == real_total_length:
        padded_cu_seqlens = real_cu_seqlens
        padding_mask = None
    else:
        padded_cu_list = real_cu_list.copy()
        padded_cu_list[-1] = physical_total_length
        padded_cu_seqlens = torch.tensor(padded_cu_list, dtype=torch.int32, device=device)
        padding_mask = torch.zeros(physical_total_length, dtype=torch.bool, device=device)
        padding_mask[real_total_length:] = True

    max_seqlen = max(end - start for start, end in zip(padded_cu_list[:-1], padded_cu_list[1:], strict=True))
    return real_cu_seqlens, padded_cu_seqlens, max_seqlen, padding_mask


def mimo_cp_image_rows(tokens, image_token_id, cp_size, cp_rank):
    """Return local feature rows and the full slot count for one CPU
    document."""
    tokens = torch.as_tensor(tokens, device="cpu")
    slots = torch.where(tokens == image_token_id)[0]
    _, (start, end), (mirror_start, mirror_end) = zigzag_cp_bounds(tokens.numel(), cp_size, cp_rank)
    rows = torch.where(((start <= slots) & (slots < end)) | ((mirror_start <= slots) & (slots < mirror_end)))[0]
    return rows, slots.numel()


def _lpt_dummy_batch(batch: dict, device: torch.device | None) -> dict:
    """Build one text-only next-token pair.

    Normal packing applies TP/CP and model padding.
    """
    from relax.utils.training.metadata_metrics import METADATA_GROUP_FIELD

    device = device or batch["tokens"][0].device
    dummy = {
        "__is_dummy__": True,
        "tokens": [torch.zeros(2, dtype=torch.long, device=device)],
        "loss_masks": [torch.zeros(2, dtype=torch.int, device=device)],
        "total_lengths": [2],
        "response_lengths": [2],
    }
    # Preserve metric schemas and step metadata without retaining any image,
    # replay payload, labels or per-token fields from the placeholder row.
    for key in ("micro_batch_index", "dynamic_global_batch_size", "dataset_ids", METADATA_GROUP_FIELD):
        if batch.get(key) is not None:
            dummy[key] = batch[key]
    if batch.get("selective_loss_masks_cpu") is not None:
        dummy["selective_loss_masks_cpu"] = [torch.zeros(2, dtype=torch.int, device="cpu")]
    return dummy


def get_batch(
    data_iterator: "DataIterator",
    keys: Sequence[str],
    pad_multiplier: int = 128,
    qkv_format: str = "thd",
    allgather_cp: bool = False,
    is_vl_model: bool = False,
    pack_device: torch.device | None = None,
    model_chunk: Any = None,
) -> dict[str, torch.Tensor | PackedSeqParams | list[torch.Tensor] | None]:
    """Generate a CP-ready micro-batch with packed sequence parameters.

    Steps:
    - Fetch raw fields via iterator.
    - Save original token tensors under "unconcat_tokens".
    - Slice tokens into two chunks for Context Parallelism (CP), concatenate, and pad to a configurable multiple.
    - Build cu_seqlens and `PackedSeqParams` with T-H-D layout (T: sequence length, H: attention heads, D: head dimension).

    Args:
        data_iterator: Iterator providing micro-batch data.
        keys: List of keys to fetch from the iterator.
        pad_multiplier: Multiplier for padding size calculation (default: 128).

    Returns a dict including:
    - "tokens": torch.LongTensor of shape [1, T_padded] on the current CUDA device
    - "unconcat_tokens": list[torch.LongTensor] for the micro-batch before CP slicing/concat
    - "packed_seq_params": PackedSeqParams with T-H-D settings (cu_seqlens on CUDA, dtype=int)
    Plus any other requested keys forwarded from the iterator.
    """

    assert "tokens" in keys
    sampling_reference = False
    if "rollout_sampling_mask_ids" in keys and get_args().use_rollout_sampling_replay:
        from megatron.core.utils import unwrap_model

        from relax.distributed.replay_manager import replay_data_manager

        sampling_reference = replay_data_manager.uses_references and (
            model_chunk is None or unwrap_model(model_chunk).post_process
        )
    if sampling_reference:
        keys = (
            *[key for key in keys if key not in SAMPLING_MASK_FIELDS],
            "rollout_replay_refs",
            "sampling_replay_partition",
        )
    replay_mm = False
    if isinstance(data_iterator, DataIterator):
        if getattr(get_args(), "use_rollout_mm_embedding_replay", False):
            from relax.distributed.replay_manager.backend.mm_megatron import bind_mm_replay_batch, uses_native_vision

            replay_mm = not uses_native_vision()
            if replay_mm and "rollout_replay_refs" not in keys:
                keys = (*keys, "rollout_replay_refs")
        extra_keys = []
        if "mimo_cp_image_rows" in data_iterator.rollout_data:
            extra_keys.append("mimo_cp_image_rows")
        if Envs.RELAX_SFT_SELECTIVE_LOGITS:
            extra_keys.append("selective_loss_masks_cpu")
        if "embedding_positions" in data_iterator.rollout_data:
            extra_keys.append("embedding_positions")
        batch = data_iterator.get_next([*keys, *extra_keys] if extra_keys else keys)

        if getattr(get_args(), "partial_rollout", False) and getattr(
            get_args(), "use_dynamic_global_batch_size", False
        ):
            step_global_sample_counts = data_iterator.rollout_data.get(ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY)
            if step_global_sample_counts is not None:
                batch["dynamic_global_batch_size"] = int(step_global_sample_counts[0])
            else:
                dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
                batch["dynamic_global_batch_size"] = len(data_iterator.rollout_data["total_lengths"]) * dp_size
        elif "dynamic_global_batch_size" in data_iterator.rollout_data:
            batch["dynamic_global_batch_size"] = data_iterator.rollout_data["dynamic_global_batch_size"]
    else:
        batch, _ = next(data_iterator)

    from relax.backends.megatron.tracing_utils import sample_identities
    from relax.utils.agentic_obs.train_hooks import capture_training_input
    from relax.utils.tracing.train import record_samples

    lpt_dummy = batch.get("__is_dummy__", False) and getattr(get_args(), "sft_dp_balance_strategy", "kk") == "lpt"
    if lpt_dummy and not isinstance(batch, PrepackedBatch):
        batch = _lpt_dummy_batch(batch, pack_device)
        replay_mm = sampling_reference = False
    if not lpt_dummy:
        capture_training_input(batch)
        record_samples(sample_identities(batch))
    if isinstance(batch, PrepackedBatch):
        return batch

    if sampling_reference:
        from relax.distributed.replay_manager.sampling import materialize

        batch = dict(batch)
        materialize(batch, replay_data_manager.region(batch.pop("sampling_replay_partition")[0]))

    if pack_device is not None:
        for key, dtype in (
            ("tokens", torch.long),
            ("loss_masks", torch.int),
            ("pre_shifted_labels", torch.long),
        ):
            values = batch.get(key)
            if values is not None:
                batch[key] = [torch.as_tensor(value, dtype=dtype, device=pack_device) for value in values]

    args = get_args()
    use_dynamic_context_parallel = getattr(args, "dynamic_context_parallel", False)
    ple_enabled = not getattr(args, "disable_qwen_ple", False)
    use_sharded_ple = ple_enabled and Envs.RELAX_QWEN38_PLE_SHARDED
    use_ple_halo = ple_enabled and os.environ.get("QWEN38_PLE_INPUT_HALO_CP") == "1"
    if use_sharded_ple:
        from megatron.core.transformer.per_layer_embedding import PerLayerEmbedding

        if not hasattr(PerLayerEmbedding, "prepare_sharded"):
            raise RuntimeError("RELAX_QWEN38_PLE_SHARDED requires the sharded PLE Megatron patch in this image.")
        if use_dynamic_context_parallel or allgather_cp:
            raise ValueError("Sharded PLE requires static zigzag context parallelism.")
    if use_dynamic_context_parallel and use_ple_halo:
        raise ValueError("Input-halo PLE does not support dynamic context parallelism")
    if use_dynamic_context_parallel and pack_device is not None and pack_device.type == "cpu":
        raise ValueError("CPU prepacking does not support dynamic context parallelism.")
    if use_dynamic_context_parallel:
        # Pick this mb's CP size with the SAME per-GPU token budget the iterator was packed
        # with: forward-only iterators carry log_probs_max_tokens_per_gpu, the training
        # iterator carries max_tokens_per_gpu. Using the wrong (smaller) budget would over-
        # estimate CP (fewer DP subdivisions) and lose forward-only throughput. Falls back to
        # args.max_tokens_per_gpu when the iterator didn't record one.
        mt = getattr(data_iterator, "max_tokens_per_gpu", None) or get_args().max_tokens_per_gpu
        cp_size = dynamic_cp_split_data(batch, mt)
        batch["dynamic_cp_size"] = cp_size
        cp_group = mpu.get_dynamic_data_context_parallel_groups(group_size=cp_size)
        cp_rank = dist.get_rank(cp_group)
        batch["dynamic_cp_rank"] = cp_rank
        logger.info(
            f"[dynamic_cp] micro-step dynamic_cp_size={cp_size} (num_samples={len(batch['total_lengths'])}, max_token_per_gpu={mt})"
        )
    else:
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()

    if allgather_cp and cp_size > 1 and use_ple_halo:
        raise ValueError("Input-halo PLE requires per-document zigzag packing, not allgather CP")

    tokens = batch["tokens"]
    batch_device = pack_device or tokens[0].device
    qsa_stage2_enabled = (getattr(get_args(), "qsa_indexer_loss_coeff", 0.0) or 0.0) > 0
    if qsa_stage2_enabled and allgather_cp and cp_size > 1:
        raise NotImplementedError("QSA Stage-2 CP requires per-document zigzag packing, not allgather CP")
    # use 0 as the pad token id should be fine?
    pad_token_id = 0
    pad_size = mpu.get_tensor_model_parallel_world_size() * pad_multiplier
    # for cp, we need all tokens to calculate logprob
    batch["unconcat_tokens"] = tokens
    pre_shifted_labels = batch.get("pre_shifted_labels")
    if pre_shifted_labels is not None:
        args = get_args()
        if args.loss_type != "sft":
            raise ValueError("pre-shifted labels are only supported for SFT")
        if cp_size != 1:
            raise ValueError("pre-shifted SFT labels currently require context_parallel_size=1")
        if args.enable_mtp_training:
            raise ValueError("pre-shifted SFT labels are incompatible with MTP")
        if any(label.shape != token.shape for label, token in zip(pre_shifted_labels, tokens, strict=True)):
            raise ValueError("pre-shifted labels and tokens must have identical per-sample shapes")
        batch["unconcat_pre_shifted_labels"] = pre_shifted_labels

    global_packed_thd_cp = qkv_format == "thd" and cp_size > 1 and getattr(get_args(), "global_packed_thd_cp", False)
    if qkv_format == "bshd":
        max_seqlen = batch["max_seq_lens"][0]
        assert max([t.size(0) for t in tokens]) <= max_seqlen

        if allgather_cp:
            # Response fields were already CP-sliced against this length at ingestion.
            alignment = 2 * cp_size * pad_size
            if max_seqlen % alignment:
                raise ValueError(
                    "BSHD allgather CP length must be aligned in post_process_rollout_data "
                    "before response fields are sliced; get_batch cannot change it."
                )

        # For VL models with CP > 1, Bridge expects UNSPLIT tokens (it handles CP
        # splitting internally after vision embedding).  Save padded-but-unsplit
        # tokens so model.py can pass them to Bridge instead of the CP-split ones.
        if cp_size > 1:
            chunk_size = (max_seqlen + 2 * cp_size - 1) // (2 * cp_size)
            padded_len = 2 * cp_size * chunk_size
            unsplit = [F.pad(t, (0, padded_len - t.size(0)), value=pad_token_id) for t in tokens]
            batch["unsplit_tokens"] = torch.stack(unsplit)

        if allgather_cp:
            tokens = [
                slice_bshd_contiguous_cp(t, pad_token_id, max_seqlen, cp_size=cp_size, cp_rank=cp_rank) for t in tokens
            ]
        else:
            tokens = [slice_with_cp(t, pad_token_id, qkv_format, max_seqlen) for t in tokens]
        tokens = torch.stack(tokens)
        packed_seq_params = None

    elif global_packed_thd_cp:
        # GLM Bridge consumes a single global THD row. Keep one physical
        # layout for the Bridge, rank-local tokens, and the external SFT loss.
        align_size = 2 * cp_size * mpu.get_tensor_model_parallel_world_size()
        valid_lengths = [t.numel() for t in tokens]
        padded_lengths = [padded_document_length(length, align_size) for length in valid_lengths]
        padded_tokens = [
            F.pad(t, (0, length - t.numel()), value=pad_token_id)
            for t, length in zip(tokens, padded_lengths, strict=True)
        ]
        offsets = [0]
        for length in padded_lengths:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=batch_device)
        max_seqlen = max(padded_lengths)
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
        )
        packed_seq_params.cu_seqlens_q_cpu = offsets
        packed_seq_params.valid_seqlens_q_cpu = valid_lengths
        packed_seq_params.num_valid_tokens = sum(valid_lengths)
        if getattr(get_args(), "linear_cp_mode", None) == "chunkwise" and not use_dynamic_context_parallel:
            _prebuild_cp_route(packed_seq_params, offsets, cp_size, cp_rank, batch_device)
        batch["unsplit_tokens"] = torch.cat(padded_tokens).unsqueeze(0)
        batch["vlm_packed_seq_params"] = packed_seq_params
        batch["padded_total_lengths"] = padded_lengths
        batch["cp_output_is_zigzag"] = True
        tokens = torch.cat(
            [slice_with_cp(t, pad_token_id, dynamic_cp_size=cp_size, dynamic_cp_rank=cp_rank) for t in padded_tokens]
        ).unsqueeze(0)
        if valid_lengths != padded_lengths:
            positions = torch.arange(max_seqlen, device=batch_device)
            batch["padding_mask"] = torch.cat(
                [
                    slice_with_cp(positions[:padded] >= valid, True, dynamic_cp_size=cp_size, dynamic_cp_rank=cp_rank)
                    for valid, padded in zip(valid_lengths, padded_lengths, strict=True)
                ]
            ).unsqueeze(0)
        pad = 0

    elif qkv_format == "thd":
        # bridge Qwen3VLModel.forward (used for Qwen3-VL and text-only
        # Qwen3.5 / Qwen3.6 sharing the same architecture) expects per-sample
        # BSHD-padded input_ids + attention_mask, and re-derives the THD
        # packing internally with document-aligned lengths.  Provide unsplit
        # inputs and a matching packed_seq_params so the caller-side cu_seqlens
        # agrees with what the bridge derives from attention_mask.
        # Mirrors verl's build_vlm_attn_mask_thd + preprocess_thd_engine.
        # Routed by `is_vl_model` (set from hf_config) rather than presence of
        # multimodal_train_inputs, so VL models with text-only batches still
        # land here — bridge skips vision embedding when image_grid_thw is None.
        has_mm_inputs = batch.get("multimodal_train_inputs") is not None
        needs_unsplit_input = needs_unsplit_forward(get_args(), has_mm_inputs or is_vl_model)
        if needs_unsplit_input and cp_size > 1:
            tp_size = mpu.get_tensor_model_parallel_world_size()
            args = get_args()
            align_size = vl_cp_document_alignment(args, tp_size, cp_size)
            device = batch_device

            seqlens = [t.size(0) for t in tokens]
            seqlens_padded = [padded_document_length(s, align_size) for s in seqlens]
            cu_seqlens_padded = torch.zeros(len(tokens) + 1, dtype=torch.int32, device=device)
            cu_seqlens_padded[1:] = torch.cumsum(torch.tensor(seqlens_padded, dtype=torch.int32, device=device), dim=0)
            max_seqlen_padded = max(seqlens_padded)

            unsplit_tokens = pad_sequence(tokens, batch_first=True, padding_value=pad_token_id)
            # Bridge treats a single-row input as an already packed THD stream.
            # Its physical length must match cu_seqlens, including TP/CP padding.
            unsplit_tokens = F.pad(unsplit_tokens, (0, max_seqlen_padded - unsplit_tokens.size(1)), value=pad_token_id)
            unsplit_attention_mask = torch.zeros_like(unsplit_tokens, dtype=torch.bool)
            for i, s in enumerate(seqlens):
                unsplit_attention_mask[i, :s] = True

            batch["unsplit_tokens"] = unsplit_tokens
            batch["unsplit_attention_mask"] = unsplit_attention_mask
            vlm_packed_seq_params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens_padded,
                cu_seqlens_kv=cu_seqlens_padded,
                max_seqlen_q=max_seqlen_padded,
                max_seqlen_kv=max_seqlen_padded,
                cu_seqlens_q_padded=cu_seqlens_padded,
                cu_seqlens_kv_padded=cu_seqlens_padded,
            )
            if args.qwen38_sft_mok_packing:
                vlm_packed_seq_params.qwen38_sft_document_alignment = align_size
            # Preserve producer-owned physical boundaries for QSA without device synchronization.
            select_offsets = [0]
            for length in seqlens_padded:
                select_offsets.append(select_offsets[-1] + length)
            vlm_packed_seq_params.cu_seqlens_q_cpu = select_offsets
            vlm_packed_seq_params.qsa_select_offsets_cpu = tuple(select_offsets)
            if Envs.RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE and not use_dynamic_context_parallel and not allgather_cp:
                _prebuild_cp_route(vlm_packed_seq_params, select_offsets, cp_size, cp_rank, device)
            if use_sharded_ple or Envs.RELAX_QWEN38_QSA_CPU_LAYOUT or use_ple_halo:
                bind_physical_layout(vlm_packed_seq_params, tuple(select_offsets))
            if qsa_stage2_enabled:
                # Keep the attention/CP boundaries physical. Stage-2 QSA uses
                # these original lengths to exclude trailing pad queries.
                vlm_packed_seq_params.qsa_stage2_valid_lengths = torch.tensor(
                    seqlens, dtype=torch.int32, device=device
                )
                physical_starts = [0]
                for length in seqlens_padded:
                    physical_starts.append(physical_starts[-1] + length)
                vlm_packed_seq_params.qsa_stage2_layout_cpu = (tuple(physical_starts), tuple(seqlens))
            if use_dynamic_context_parallel:
                vlm_packed_seq_params.local_cp_size = cp_size
                vlm_packed_seq_params.cp_group = cp_group
            batch["vlm_packed_seq_params"] = vlm_packed_seq_params
            # Bridge returns per-document zigzag CP outputs even when attention
            # uses allgather CP. Loss slicing must follow the output layout.
            batch["cp_output_is_zigzag"] = True
            # Per-sample physical lengths consumed by loss helpers so
            # their per-sample chunking matches bridge's preprocess_packed_seqs.
            batch["padded_total_lengths"] = seqlens_padded

        if allgather_cp:
            # DSA mode: concatenate all sequences first, then slice once with CP.
            # We also pad the *global* concatenated stream to make per-rank chunks equal.
            sequence_lengths = [t.size(0) for t in tokens]
            tokens = torch.cat(tokens, dim=0)

            # Pad global stream so (1) divisible by cp_size (equal chunks),
            # (2) divisible by pad_size (reduce fragmentation).
            global_pad_size = cp_size * pad_size
            pad = (global_pad_size - tokens.size(0) % global_pad_size) % global_pad_size
            if pad != 0:
                tokens = F.pad(tokens, (0, pad), value=pad_token_id)

            cu_seqlens, cu_seqlens_padded, max_seqlen, global_padding_mask = _build_allgather_thd_metadata(
                sequence_lengths,
                tokens.size(0),
                batch_device,
            )
            if global_padding_mask is not None:
                batch["padding_mask"] = global_padding_mask.chunk(cp_size, dim=0)[cp_rank].unsqueeze(0)
            cu_seqlens_cpu = [0]
            for sequence_length in sequence_lengths:
                cu_seqlens_cpu.append(cu_seqlens_cpu[-1] + sequence_length)
            tokens = tokens.chunk(cp_size, dim=0)[cp_rank]
        else:
            tokens = [
                slice_with_cp(t, pad_token_id, qkv_format, dynamic_cp_size=cp_size, dynamic_cp_rank=cp_rank)
                for t in tokens
            ]

            cu_seqlens = [0]
            for t in tokens:
                cu_seqlens.append(cu_seqlens[-1] + t.size(0))

            tokens = torch.cat(tokens)

            # Always pad to reduce memory fragmentation and maybe make the computation faster
            pad = (pad_size - tokens.size(0) % pad_size) % pad_size
            if pad != 0:
                tokens = F.pad(tokens, (0, pad), value=pad_token_id)
                cu_seqlens.append(cu_seqlens[-1] + pad)

            # thd requires the cu_seqlens to be of the origin length
            cu_seqlens_cpu = [offset * cp_size for offset in cu_seqlens]
            cu_seqlens = torch.tensor(cu_seqlens_cpu, dtype=torch.int, device=batch_device)

        if not allgather_cp:
            max_seqlen = max(end - start for start, end in zip(cu_seqlens_cpu, cu_seqlens_cpu[1:]))
        packed_seq_params = PackedSeqParams(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded if allgather_cp else None,
            cu_seqlens_kv_padded=cu_seqlens_padded if allgather_cp else None,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
            qkv_format="thd",
        )
        # The NPU Megatron pin does not accept this constructor keyword.
        packed_seq_params.pad_between_seqs = pad != 0 if allgather_cp else None
        if qsa_stage2_enabled:
            valid_lengths = [int(sample.size(0)) for sample in batch["unconcat_tokens"]]
            physical_cu = cu_seqlens_padded if allgather_cp else cu_seqlens
            extra_segments = physical_cu.numel() - 1 - len(valid_lengths)
            if extra_segments not in (0, 1) or (extra_segments == 1 and pad == 0):
                raise ValueError("QSA Stage-2 requires one physical segment per sample plus optional tail padding.")
            valid_lengths.extend([0] * extra_segments)
            packed_seq_params.qsa_stage2_valid_lengths = torch.tensor(
                valid_lengths, dtype=torch.int32, device=batch_device
            )
            physical_starts = list(cu_seqlens_cpu)
            if allgather_cp:
                # The all-gather layout extends the last document's physical end
                # instead of adding a padding-only segment.
                physical_starts[-1] += pad
            packed_seq_params.qsa_stage2_layout_cpu = (tuple(physical_starts), tuple(valid_lengths))
        # Python boundaries let attention implementations iterate packed
        # subsequences without synchronizing individual accelerator scalars.
        packed_seq_params.cu_seqlens_q_cpu = cu_seqlens_cpu
        # Zigzag CP pads each sample separately; valid tokens need not form a prefix.
        valid_lengths = [sample.numel() for sample in batch["unconcat_tokens"]]
        packed_seq_params.valid_seqlens_q_cpu = valid_lengths + [0] * (len(cu_seqlens_cpu) - 1 - len(valid_lengths))
        # Auxiliary attention losses must exclude the optional padding-only tail.
        packed_seq_params.num_valid_tokens = sum(valid_lengths)
        select_offsets = list(cu_seqlens_cpu)
        if allgather_cp:
            select_offsets[-1] += pad
        # Packed model layouts need physical endpoints without a device read.
        packed_seq_params.cu_seqlens_q_padded_cpu = tuple(select_offsets)
        packed_seq_params.qsa_select_offsets_cpu = tuple(select_offsets)
        if Envs.RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE and not use_dynamic_context_parallel and not allgather_cp:
            _prebuild_cp_route(packed_seq_params, select_offsets, cp_size, cp_rank, batch_device)
        if use_sharded_ple or Envs.RELAX_QWEN38_QSA_CPU_LAYOUT or use_ple_halo:
            bind_physical_layout(packed_seq_params, tuple(select_offsets))
        if use_dynamic_context_parallel:
            packed_seq_params.local_cp_size = cp_size
            packed_seq_params.cp_group = cp_group

        # DSv4 hybrid attention rejects the default 'zigzag' layout and reads the
        # *_padded cu_seqlens to rebuild per-rank position ids and the sliding-window
        # boundary exchange (csa_cp_utils). The allgather-CP branch above already
        # produces exactly mcore's contiguous layout -- one global stream, rank r
        # taking rows [r*L/cp, (r+1)*L/cp) -- and pads the stream to a multiple of
        # cp_size. The real and physical endpoints remain distinct so DSA and
        # MoE can identify the tail padding instead of treating it as data.
        if cp_size > 1 and getattr(get_args(), "cp_partition_mode", "zigzag") == "contiguous":
            assert allgather_cp, (
                "--cp-partition-mode contiguous requires --allgather-cp; the default "
                "per-sample zigzag split does not produce a contiguous global stream."
            )
            packed_seq_params.cp_partition_mode = "contiguous"

        tokens = tokens.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported qkv_format: {qkv_format}")

    batch["tokens"] = tokens
    batch["packed_seq_params"] = packed_seq_params

    from relax.utils.sft_utils import align_loss_mask_for_sft

    loss_masks: list[torch.Tensor] = []
    per_sample_loss_masks: list[torch.Tensor] = []
    full_per_sample_loss_masks: list[torch.Tensor] = []
    for sample_idx, (loss_mask, total_length, response_length) in enumerate(
        zip(batch["loss_masks"], batch["total_lengths"], batch["response_lengths"], strict=True)
    ):
        if pre_shifted_labels is not None:
            if response_length != total_length:
                raise ValueError("pre-shifted SFT labels require response_length == total_length")
            per_sample_loss_masks.append(loss_mask)
        elif response_length == total_length:
            loss_mask = align_loss_mask_for_sft(loss_mask)
            per_sample_loss_masks.append(loss_mask)
        else:
            per_sample_loss_masks.append(loss_mask)
            prompt_length = total_length - response_length
            loss_mask = F.pad(loss_mask, (prompt_length - 1, 1), value=0)
        # Pre-CP, per-sample full-length mask used for the bridge-aligned MTP
        # labels/mask below (built after this loop closes).
        full_per_sample_loss_masks.append(loss_mask)
        if global_packed_thd_cp:
            loss_mask = F.pad(loss_mask, (0, padded_lengths[sample_idx] - total_length), value=0)
        if qkv_format == "bshd" and allgather_cp:
            loss_mask = slice_bshd_contiguous_cp(loss_mask, 0, max_seqlen, cp_size=cp_size, cp_rank=cp_rank)
        elif not allgather_cp:
            loss_mask = slice_with_cp(
                loss_mask, 0, qkv_format, max_seqlen, dynamic_cp_size=cp_size, dynamic_cp_rank=cp_rank
            )
        loss_masks.append(loss_mask)
    if pre_shifted_labels is not None:
        for loss_mask, labels in zip(full_per_sample_loss_masks, pre_shifted_labels, strict=True):
            if not torch.equal(loss_mask.bool(), labels.ne(-100)):
                raise ValueError("pre-shifted SFT loss mask must equal labels != -100")
    batch["loss_masks"] = per_sample_loss_masks

    if qkv_format == "bshd":
        loss_masks = torch.stack(loss_masks)
    elif qkv_format == "thd" and allgather_cp:
        # DSA: concatenate first (same as tokens), pad globally (same pad as above), then slice once.
        loss_masks = torch.cat(loss_masks, dim=0)
        if pad != 0:
            loss_masks = F.pad(loss_masks, (0, pad), value=0)
        loss_masks = loss_masks.chunk(cp_size, dim=0)[cp_rank].unsqueeze(0)
    elif qkv_format == "thd":
        loss_masks = torch.cat(loss_masks)
        loss_masks = F.pad(loss_masks, (0, pad), value=0).unsqueeze(0)

    assert loss_masks.shape == tokens.shape, f"loss_masks.shape: {loss_masks.shape}, tokens.shape: {tokens.shape}"
    batch["full_loss_masks"] = loss_masks

    # Bridge-aligned MTP labels/loss_mask for the VL+THD+CP unsplit path.
    # Legacy `batch["tokens"]` / `batch["full_loss_masks"]` use per-sample
    # align=2*cp_size + global pad, but the bridge's preprocess_packed_seqs
    # repacks hidden_states with per-document alignment (matching
    # vlm_packed_seq_params). The two per-rank lengths diverge, so MTP labels
    # must mirror the bridge layout: per-sample pad to seqlens_padded[i],
    # then CP-slice with the standard 2-chunk pattern, then concat.
    if qkv_format == "thd" and "vlm_packed_seq_params" in batch and getattr(get_args(), "enable_mtp_training", False):
        orig_tokens = batch["unconcat_tokens"]
        seqlens_padded_list = batch["padded_total_lengths"]
        mtp_label_chunks: list[torch.Tensor] = []
        mtp_loss_chunks: list[torch.Tensor] = []
        for sample_tokens, sample_mask, pad_to in zip(
            orig_tokens, full_per_sample_loss_masks, seqlens_padded_list, strict=True
        ):
            pad_to = int(pad_to)
            t_padded = F.pad(sample_tokens, (0, pad_to - sample_tokens.size(0)), value=pad_token_id)
            m_padded = F.pad(sample_mask, (0, pad_to - sample_mask.size(0)), value=0)
            if len(orig_tokens) == 1:
                # Bridge slices this next-token mask only for packed singleton input.
                batch["unsplit_full_mtp_loss_mask"] = m_padded.unsqueeze(0)
            # This VL/THD path bypasses MCore's default label construction, so
            # labels must be pre-shifted by one here (label[t] = x[t+1]); MCore's
            # per-depth roll advances label and mask together afterwards.
            #
            # The mask must NOT be shifted: ``m_padded`` (from
            # ``full_per_sample_loss_masks`` via ``align_loss_mask_for_sft``) is
            # already in the same next-token-aligned frame as the shifted label.
            # Shifting it again would leave it leading the label by one token, so
            # each MTP depth would supervise the position one past what it predicts.
            mtp_labels_padded = F.pad(t_padded[1:], (0, 1), value=pad_token_id)
            mtp_loss_mask_padded = m_padded
            segments = zigzag.ranges(pad_to, cp_size, cp_rank)
            mtp_label_chunks.extend(mtp_labels_padded[a:b] for a, b in segments)
            mtp_loss_chunks.extend(mtp_loss_mask_padded[a:b] for a, b in segments)
        batch["unsplit_mtp_labels"] = torch.cat(mtp_label_chunks).unsqueeze(0)
        batch["unsplit_mtp_loss_mask"] = torch.cat(mtp_loss_chunks).unsqueeze(0)

    # Process multimodal training tensors if present
    multimodal_train_inputs = batch.get("multimodal_train_inputs", None)
    packer_path = getattr(get_args(), "multimodal_input_packer_path", None)
    if multimodal_train_inputs is not None and packer_path:
        pack_inputs = _load_multimodal_input_packer(packer_path)
        batch["multimodal_train_inputs"] = pack_inputs(
            multimodal_train_inputs,
            [sample.numel() for sample in batch["unconcat_tokens"]],
            qkv_format=qkv_format,
            is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
        )
    elif multimodal_train_inputs is not None:
        multimodal_data = {}  # key -> concatenated tensor
        multimodal_num_items = {}  # key -> list of item counts per sequence
        tensor_dict_list = {}
        input_key_map = getattr(get_args(), "multimodal_input_key_map", {})

        for mm_input_dict in multimodal_train_inputs:
            if mm_input_dict is None:
                continue
            for key, mm_tensor in mm_input_dict.items():
                if replay_mm and key in ("pixel_values", "pixel_values_videos"):
                    continue
                mapped_key = input_key_map.get(key, key)
                if mapped_key != key and mapped_key in mm_input_dict:
                    raise ValueError(f"Multimodal inputs contain both {key!r} and its mapped key {mapped_key!r}.")
                if isinstance(mm_tensor, list):
                    mm_tensor = torch.tensor(mm_tensor)
                tensor_dict_list.setdefault(mapped_key, []).append(mm_tensor)

        for key, tensor_list in tensor_dict_list.items():
            if key in PAD_RULES:
                multimodal_data[key], multimodal_num_items[key] = pad_and_flatten(
                    tensor_list,
                    **PAD_RULES[key],
                )
            else:
                if len(tensor_list) == 1:
                    multimodal_data[key] = tensor_list[0]
                else:
                    multimodal_data[key] = torch.cat(tensor_list, dim=0)
                multimodal_num_items[key] = [t.size(0) for t in tensor_list]

        if getattr(get_args(), "mimo_local_image_cp", False) and "pixel_values" in multimodal_data:
            image_rows = batch.pop("mimo_cp_image_rows")
            full_count = 0
            local_rows = []
            for rows, count in image_rows:
                local_rows.append(rows + full_count)
                full_count += count
            multimodal_data["image_feature_indices"] = torch.cat(local_rows).to(batch_device, non_blocking=True)
            multimodal_data["image_slot_count"] = full_count
        if getattr(get_args(), "needs_cpu_image_grid", False):
            grid = multimodal_data.get("image_grid_thw")
            if grid is not None and grid.device.type == "cpu":
                multimodal_data["image_grid_thw_cpu"] = grid.tolist()
        batch["multimodal_train_inputs"] = multimodal_data
        batch["multimodal_num_items"] = multimodal_num_items

    if replay_mm:
        bind_mm_replay_batch(batch, model_chunk)

    # Dynamic CP: forward_only merged its per-sample outputs back to full-length
    # responses (dynamic_cp_merge_output), so rollout_data stores full fields.
    # Re-slice them into this mb's CP-local zig-zag layout (with the dynamic cp_size/
    # cp_rank) so they line up with the CP-local log_probs the training forward emits.
    # Reuses batch["padded_total_lengths"] (dynamic-cp-aligned above) — the same value
    # the forward pass consumes — so chunk boundaries match. forward_only never fetches
    # these fields, so this is a no-op there; cp_size == 1 (pure DP) needs no slicing.
    if use_dynamic_context_parallel and cp_size > 1:
        padded_total_lengths = batch.get("padded_total_lengths")
        ptls = padded_total_lengths if padded_total_lengths is not None else [None] * len(batch["total_lengths"])
        _dcp_response_fields = (
            "log_probs",
            "ref_log_probs",
            "rollout_log_probs",
            "rollout_topk_token_ids",
            "rollout_topk_log_probs",
            "rollout_topk_support_complete",
            "advantages",
            "teacher_log_probs",
            "opd_reverse_kl",
        )
        for key in _dcp_response_fields:
            vals = batch.get(key)
            # slice_log_prob_with_cp accepts list[float] | Tensor, so (unlike merge's
            # all_gather) no tensor check: mirror split's type-agnostic per-sample check.
            if isinstance(vals, (list, tuple)) and len(vals) == len(batch["total_lengths"]):
                batch[key] = [
                    slice_log_prob_with_cp(
                        v,
                        tl,
                        rl,
                        qkv_format,
                        padded_total_length=ptl,
                        dynamic_cp_size=cp_size,
                        dynamic_cp_rank=cp_rank,
                    )
                    for v, tl, rl, ptl in zip(
                        vals, batch["total_lengths"], batch["response_lengths"], ptls, strict=False
                    )
                ]

    if (
        Envs.RELAX_SFT_SELECTIVE_LOGITS
        and qkv_format == "thd"
        and getattr(get_args(), "loss_type", None) == "sft"
        and get_args().sft_chunked_logits
    ):
        from .selective_logits import (
            prepare_selective_logits,
            prepare_selective_logits_contiguous,
            prepare_selective_logits_from_cpu_masks,
            prepare_selective_logits_zigzag,
        )

        cpu_batch = batch_device.type == "cpu"
        cpu_masks = batch.get("selective_loss_masks_cpu") is not None
        if cp_size == 1:
            if (
                (not any(multimodal_train_inputs or ()) or Envs.RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS)
                and "unsplit_tokens" not in batch
                and "vlm_packed_seq_params" not in batch
            ):
                if cpu_batch:
                    prepare_selective_logits(batch, get_args())
                elif cpu_masks:
                    prepare_selective_logits_from_cpu_masks(batch, get_args())
        elif (
            (cpu_batch or cpu_masks)
            and allgather_cp
            and getattr(packed_seq_params, "cp_partition_mode", None) == "contiguous"
            and not batch.get("cp_output_is_zigzag", False)
            and not use_dynamic_context_parallel
            and not getattr(get_args(), "enable_mtp_training", False)
            and pre_shifted_labels is None
            and not replay_mm
            and (not any(multimodal_train_inputs or ()) or Envs.RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS)
        ):
            prepare_selective_logits_contiguous(batch, cp_size, cp_rank, masks_aligned=cpu_batch)
        elif (cpu_batch or cpu_masks) and (
            global_packed_thd_cp
            or (
                # Text-only SFT samples can carry empty multimodal slots.
                not any(multimodal_train_inputs or ())
                and not replay_mm
                and not allgather_cp
                and getattr(packed_seq_params, "cp_partition_mode", None) != "contiguous"
            )
        ):
            prepare_selective_logits_zigzag(batch, get_args(), cp_size, cp_rank, masks_aligned=cpu_batch)

    if (
        batch.get("selective_logit_rows") is not None
        and batch.get("micro_batch_index") == 0
        and mpu.is_pipeline_last_stage()
        and mpu.get_tensor_model_parallel_rank() == 0
    ):
        logger.info(
            "Selective logits first microbatch: main selected/full=%s, MTP selected=%s",
            [(rows.numel(), full) for full, rows in batch["selective_logit_rows"]],
            [
                rows.numel()
                for rows in getattr(
                    batch.get("vlm_packed_seq_params", packed_seq_params), "relax_sft_selective_mtp_rows", ()
                )
            ],
        )
    batch.pop("selective_loss_masks_cpu", None)
    for packed_key in ("packed_seq_params", "vlm_packed_seq_params"):
        if batch.get(packed_key) is not None:
            batch[packed_key].is_dummy = batch.get("__is_dummy__", False)
            if lpt_dummy or batch.get("__lpt_dummy_peer__", False):
                batch[packed_key].relax_moe_dummy = lpt_dummy
            if not is_sft_mode(get_args()) and not is_preference_mode(get_args()) and "response_lengths" in batch:
                # Visual placeholders belong to the prompt, not generated token IDs.
                batch[packed_key].prompt_lengths = [
                    total - response
                    for total, response in zip(batch["total_lengths"], batch["response_lengths"], strict=True)
                ]
    # SC candidate tables stay on the host until the loss stage consumes them.
    host_topk = {key: batch.pop(key) for key in ("rollout_topk_token_ids", "rollout_topk_log_probs") if key in batch}
    batch = move_tensors_to_device(batch, batch["tokens"].device)
    batch.update(host_topk)
    if pack_device is not None:
        batch = PrepackedBatch(batch)
    if getattr(get_args(), "_relax_qwen35_optimized", False):
        from relax.models.qwen3_5.recompute import attach_mask

        attach_mask(get_args(), data_iterator, batch)
    return batch


def prepack_sft_micro_batch_cpu(args: Namespace, batch: RolloutBatch) -> PrepackedBatch:
    """Build one complete SFT micro-batch on CPU for background prefetch."""
    iterator = iter([(batch, None)])
    packed = get_batch(
        iterator,
        ["tokens"],
        args.data_pad_size_multiplier,
        args.qkv_format,
        args.allgather_cp,
        getattr(args, "is_vl_model", False),
        pack_device=torch.device("cpu"),
    )
    pinned = pin_tensors(packed)
    return pinned if isinstance(pinned, PrepackedBatch) else PrepackedBatch(pinned)


def gather_log_data(
    metric_name: str,
    args: Namespace,
    rollout_id: int,
    log_dict: dict[str, float],
    metric_weights: dict[str, int] | None = None,
    metric_reductions: dict[str, str] | None = None,
) -> dict[str, float] | None:
    """Gather per-rank metrics, reduce on the DP source rank, and log.

    Expects `log_dict` to contain plain scalars. `metric_weights` provides
    local observation counts for metrics whose DP shards have different sizes.
    `metric_reductions` selects min/max instead of the default weighted mean.
    The DP source rank prints and optionally logs to WandB/TensorBoard with a
    step derived from `rollout_id` and batch sizes. Returns the reduced dict on
    the DP source rank; returns None on others.
    """

    if mpu.get_data_parallel_rank(with_context_parallel=True) == 0:
        dp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)

        gathered_metrics = [None] * dp_size
        # Not sure if this will be a performance bottleneck.
        dist.gather_object(
            (log_dict, metric_weights or {}),
            gathered_metrics,
            dst=mpu.get_data_parallel_src_rank(with_context_parallel=True),
            group=mpu.get_data_parallel_group_gloo(with_context_parallel=True),
        )

        reduced_log_dict = {}
        for key in log_dict:
            reduction = (metric_reductions or {}).get(key)
            if reduction in ("min", "max"):
                reduce_fn = min if reduction == "min" else max
                reduced_log_dict[f"{metric_name}/{key}"] = reduce_fn(metrics[key] for metrics, _ in gathered_metrics)
                continue
            weights = [weights_by_key.get(key, 1) for _, weights_by_key in gathered_metrics]
            reduced_log_dict[f"{metric_name}/{key}"] = sum(
                metrics[key] * weight for (metrics, _), weight in zip(gathered_metrics, weights, strict=True)
            ) / sum(weights)
        logger.info(f"{metric_name} {rollout_id}: {reduced_log_dict}")

        # Calculate step once to avoid duplication
        step = compute_rollout_step(args, rollout_id)
        reduced_log_dict["rollout/step"] = step
        tracking_utils.log(args, reduced_log_dict, step_key="rollout/step")

        return reduced_log_dict
    else:
        dist.gather_object(
            (log_dict, metric_weights or {}),
            None,
            dst=mpu.get_data_parallel_src_rank(with_context_parallel=True),
            group=mpu.get_data_parallel_group_gloo(with_context_parallel=True),
        )
        return None


class DataIterator:
    """Micro-batch iterator over rollout dicts.

    Supports either fixed contiguous micro-batches or an explicit per-step
    index schedule (for dynamic batch sizing / sequence-length balancing).
    """

    def __init__(
        self,
        rollout_data: RolloutBatch,
        micro_batch_size: int | None = None,
        micro_batch_indices: list[list[int]] | None = None,
        max_tokens_per_gpu: int | None = None,
        dummy_micro_batch_offsets: set[int] | None = None,
    ) -> None:
        """Initialize an iterator over `rollout_data`.

        Args:
            rollout_data: Dict of per-sample fields for the local step.
            micro_batch_size: Fixed contiguous slice size when not using dynamic scheduling.
            micro_batch_indices: Explicit indices per micro-batch when using dynamic balancing.
                Must be mutually exclusive with `micro_batch_size`.
            max_tokens_per_gpu: Per-GPU token budget this iterator was built with. Dynamic CP
                reads it in get_batch to pick each mb's CP size consistently with how the
                micro-batches were packed (forward-only uses log_probs_max_tokens_per_gpu,
                training uses max_tokens_per_gpu). None falls back to args.max_tokens_per_gpu.
            dummy_micro_batch_offsets: Microbatch offsets that repeat real rows only to align
                the number of microbatches across data-parallel ranks.
        """
        self.rollout_data = rollout_data
        self.micro_batch_size = micro_batch_size
        self.micro_batch_indices = micro_batch_indices
        self.max_tokens_per_gpu = max_tokens_per_gpu
        self.dummy_micro_batch_offsets = dummy_micro_batch_offsets or set()
        self.first_lpt_dummy: int | None = None
        assert micro_batch_size is None or micro_batch_indices is None
        self.offset = 0

    def get_next(self, keys: Sequence[str]) -> dict[str, Any]:
        """Return the next micro-batch for the requested keys.

        - If `micro_batch_indices` is provided, selects rows according to the current
          index list for each requested key.
        - Otherwise, slices a contiguous window of size `micro_batch_size` starting
          at the current offset.

        Returns a dict mapping each key to a list subset (or None if absent).
        """
        if self.micro_batch_indices is not None:
            micro_batch_index = self.offset
        else:
            micro_batch_index = self.offset // self.micro_batch_size

        batch = {}
        for key in keys:
            vals = self.rollout_data.get(key, None)
            if vals is None:
                batch[key] = None
            else:
                if self.micro_batch_indices is not None:
                    indices = self.micro_batch_indices[self.offset]
                    batch[key] = [vals[i] for i in indices]
                else:
                    assert self.offset + self.micro_batch_size <= len(vals), (
                        f"offset: {self.offset}, micro_batch_size: {self.micro_batch_size}, len(vals): {len(vals)}"
                    )
                    batch[key] = vals[self.offset : self.offset + self.micro_batch_size]

        if self.micro_batch_indices is not None:
            if self.offset in self.dummy_micro_batch_offsets:
                batch["__is_dummy__"] = True
            elif self.first_lpt_dummy is not None and self.offset >= self.first_lpt_dummy:
                batch["__lpt_dummy_peer__"] = True
            self.offset += 1
        else:
            self.offset += self.micro_batch_size
        # A streamed microbatch already has its position in the enclosing stream.
        batch["micro_batch_index"] = self.rollout_data.get("micro_batch_index", micro_batch_index)
        return batch

    def reset(self) -> "DataIterator":
        """Reset internal offset to the start and return self."""
        self.offset = 0
        return self


def expand_preference_rollout_data(rollout_data: RolloutBatch) -> RolloutBatch:
    """Expand pair rows into adjacent chosen/rejected model sequences."""
    if "preference_pair_costs" in rollout_data:
        return rollout_data
    missing = [key for key in PREFERENCE_DATA_FIELDS if key not in rollout_data]
    if missing:
        raise ValueError(f"preference rollout data is missing fields: {missing}")
    pair_count = len(rollout_data["pair_ids"])
    if pair_count <= 0:
        raise ValueError("preference rollout batch must contain at least one pair")
    for key in PREFERENCE_DATA_FIELDS:
        if len(rollout_data[key]) != pair_count:
            raise ValueError(
                f"preference field {key!r} is not pair-row aligned: expected {pair_count}, got {len(rollout_data[key])}"
            )

    flat: RolloutBatch = {
        "tokens": [],
        "loss_masks": [],
        "total_lengths": [],
        "response_lengths": [],
        "preference_branch_pair_ids": [],
        "preference_is_chosen": [],
    }
    pair_costs: list[int] = []
    pair_ids: list[int] = []
    for index in range(pair_count):
        chosen_length = int(rollout_data["chosen_total_lengths"][index])
        rejected_length = int(rollout_data["rejected_total_lengths"][index])
        if chosen_length <= 0 or rejected_length <= 0:
            raise ValueError(f"preference pair row {index} has non-positive branch length")
        pair_id = int(rollout_data["pair_ids"][index])
        pair_ids.append(pair_id)
        pair_costs.append(chosen_length + rejected_length)
        for prefix, is_chosen in (("chosen", True), ("rejected", False)):
            tokens = rollout_data[f"{prefix}_tokens"][index]
            loss_mask = rollout_data[f"{prefix}_loss_masks"][index]
            total_length = int(rollout_data[f"{prefix}_total_lengths"][index])
            if len(tokens) != total_length or len(loss_mask) != total_length:
                raise ValueError(
                    f"preference pair row {index} {prefix} tensor length does not match declared total_length"
                )
            flat["tokens"].append(tokens)
            flat["loss_masks"].append(loss_mask)
            flat["total_lengths"].append(total_length)
            flat["response_lengths"].append(total_length)
            flat["preference_branch_pair_ids"].append(pair_id)
            flat["preference_is_chosen"].append(is_chosen)
    flat["preference_pair_costs"] = pair_costs
    flat["preference_pair_ids"] = pair_ids
    if "dynamic_global_batch_size" in rollout_data:
        flat["dynamic_global_batch_size"] = rollout_data["dynamic_global_batch_size"]
    return flat


def _split_preference_bins_to_count(bins: list[list[int]], target_count: int) -> list[list[int]]:
    bins = [list(group) for group in bins]
    while len(bins) < target_count:
        candidates = [(len(group), -index, index) for index, group in enumerate(bins) if len(group) > 1]
        _, _, index = max(candidates)
        group = bins[index]
        bins[index] = group[:-1]
        bins.insert(index + 1, [group[-1]])
    return bins


def _get_preference_data_iterator(
    args: Namespace,
    rollout_data: RolloutBatch,
    max_tokens_per_gpu: int | None,
) -> tuple[list[DataIterator], list[int]]:
    pair_costs = [int(cost) for cost in rollout_data["preference_pair_costs"]]
    pair_ids = rollout_data["preference_pair_ids"]
    dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    dynamic_count = rollout_data.get("dynamic_global_batch_size")
    if isinstance(dynamic_count, (list, tuple)):
        normalized = {int(value) for value in dynamic_count}
        if len(normalized) != 1:
            raise ValueError(f"dynamic_global_batch_size values must be identical, got {dynamic_count}")
        dynamic_count = normalized.pop()
    expected_global_pairs = int(args.global_batch_size) if dynamic_count is None else int(dynamic_count)
    capacity = int(max_tokens_per_gpu or args.max_tokens_per_gpu)
    pair_bins = pack_preference_pair_indices(pair_costs, pair_ids, capacity=capacity)
    control_values = [None] * dp_size
    dist.all_gather_object(
        control_values,
        (len(pair_costs), expected_global_pairs, len(pair_bins)),
        group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
    )
    local_pair_counts = {int(values[0]) for values in control_values}
    if len(local_pair_counts) != 1:
        raise ValueError(f"preference objectives require equal local pair rows on every DP rank: {local_pair_counts}")
    declared_global_pairs = {int(values[1]) for values in control_values}
    if len(declared_global_pairs) != 1:
        raise ValueError(f"dynamic_global_batch_size must be identical on every DP rank: {declared_global_pairs}")
    step_global_pair_count = local_pair_counts.pop() * dp_size
    declared_global_pair_count = declared_global_pairs.pop()
    if declared_global_pair_count != step_global_pair_count:
        raise ValueError(
            "dynamic_global_batch_size must equal the step-global preference pair count: "
            f"declared={declared_global_pair_count}, actual={step_global_pair_count}, "
            f"local={len(pair_costs)}, dp_size={dp_size}"
        )
    rollout_data["dynamic_global_batch_size"] = step_global_pair_count
    rollout_data[ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY] = [step_global_pair_count]
    pair_bins = _split_preference_bins_to_count(pair_bins, max(int(values[2]) for values in control_values))
    branch_bins = [
        [branch for pair_index in group for branch in (2 * pair_index, 2 * pair_index + 1)] for group in pair_bins
    ]
    iterator = DataIterator(rollout_data, micro_batch_indices=branch_bins, max_tokens_per_gpu=capacity)
    return [iterator], [len(branch_bins)]


def _get_embedding_data_iterator(args: Namespace, rollout_data: RolloutBatch) -> tuple[list[DataIterator], list[int]]:
    """Keep the step's complete DP negative set in one shared-loop
    microbatch."""
    local_pairs = int(rollout_data.get("embedding_pair_count", 0))
    dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    alignment = int(args.data_pad_size_multiplier)
    tokens = sum(rollout_data["total_lengths"])
    required_tokens = (tokens + alignment - 1) // alignment * alignment
    observations = [None] * dp_size
    dist.all_gather_object(
        observations,
        (local_pairs, int(args.global_batch_size), required_tokens, int(args.max_tokens_per_gpu)),
        group=mpu.get_data_parallel_group_gloo(with_context_parallel=False),
    )
    counts = {value[0] for value in observations}
    declared = {value[1] for value in observations}
    if len(counts) != 1 or len(declared) != 1 or local_pairs <= 0 or local_pairs * dp_size != args.global_batch_size:
        raise ValueError("embedding requires equal complete pair rows on all DP ranks and global_batch_size pairs")
    if any(value[2] > value[3] for value in observations):
        raise ValueError(
            "Complete contrastive batch exceeds max_tokens_per_gpu; increase the budget or reduce global_batch_size. "
            "Splitting it into independent InfoNCE microbatches changes the negative set."
        )
    if len(rollout_data["tokens"]) != 2 * local_pairs:
        raise ValueError("Every embedding pair must expand to exactly two adjacent sequences")
    rollout_data["dynamic_global_batch_size"] = int(args.global_batch_size)
    rollout_data[ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY] = [int(args.global_batch_size)]
    iterator = DataIterator(rollout_data, micro_batch_indices=[list(range(2 * local_pairs))])
    return [iterator], [1]


def get_data_iterator(
    args: Namespace,
    model: torch.nn.Module | Sequence[torch.nn.Module],
    rollout_data: RolloutBatch,
    max_tokens_per_gpu: int | None = None,
) -> tuple[list[DataIterator], list[int]]:
    """Create iterators and a micro-batch schedule for a rollout step.

    - If `use_dynamic_batch_size` is False, splits into fixed-size contiguous
      micro-batches of `micro_batch_size`.
    - If True, computes the micro-batch count using the token budget, aligns
      it across DP/VPP, and balances with KK. Falls back to first-fit if KK
      exceeds the capacity.

    Returns `(data_iterators, num_microbatches)` where:
    - `data_iterators`: list of `DataIterator`, one per VPP stage (size 1 if VPP disabled)
    - `num_microbatches`: list[int], one per local step in the rollout (length = steps)
    """
    if is_embedding_sft_mode(args):
        return _get_embedding_data_iterator(args, rollout_data)
    if is_preference_mode(args):
        return _get_preference_data_iterator(args, rollout_data, max_tokens_per_gpu)

    dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
    dp_group = mpu.get_data_parallel_group()
    vpp_size = mpu.get_virtual_pipeline_model_parallel_world_size()
    if vpp_size is None:
        vpp_size = 1
    if vpp_size > 1:
        from megatron.core.utils import get_model_config

        config = get_model_config(model[0])
        microbatch_group_size_per_vp_stage = config.microbatch_group_size_per_vp_stage
    cp_size = mpu.get_context_parallel_world_size()

    num_local_samples = len(rollout_data["total_lengths"])
    step_global_sample_counts = rollout_data.get(ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY)
    lpt = (
        getattr(args, "sft_dp_balance_strategy", "kk") == "lpt"
        and ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY in rollout_data
    )
    if lpt and step_global_sample_counts is None:
        # A complete TQ SFT batch is one step, including ranks with more than GBS / DP rows.
        step_global_sample_counts = [args.global_batch_size]
    if args.partial_rollout and args.use_dynamic_global_batch_size:
        if step_global_sample_counts is not None:
            if not isinstance(step_global_sample_counts, list) or len(step_global_sample_counts) != 1:
                raise ValueError(
                    f"{ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY} must contain exactly one logical sample count "
                    f"for partial dynamic-global training, got {step_global_sample_counts}"
                )
            global_batch_size = int(step_global_sample_counts[0])
        else:
            global_batch_size = num_local_samples * dp_size
    else:
        global_batch_size = rollout_data.get("dynamic_global_batch_size", args.global_batch_size)
    num_local_gbs = global_batch_size // dp_size
    step_local_sample_counts = rollout_data.get(ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY)

    if step_local_sample_counts is not None:
        if not isinstance(step_local_sample_counts, list) or not step_local_sample_counts:
            raise ValueError(f"{ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY} must be a non-empty list")
        if any((not isinstance(count, int)) or count <= 0 for count in step_local_sample_counts):
            raise ValueError(
                f"{ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY} must contain positive integers, "
                f"got {step_local_sample_counts}"
            )
        if sum(step_local_sample_counts) != num_local_samples:
            raise ValueError(
                f"sum({ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY}) must equal num_local_samples, "
                f"got counts={step_local_sample_counts}, num_local_samples={num_local_samples}"
            )
        num_steps_per_rollout = len(step_local_sample_counts)
    elif num_local_samples <= num_local_gbs:
        num_local_gbs = num_local_samples
        num_steps_per_rollout = 1
    else:
        if num_local_samples % num_local_gbs != 0:
            raise ValueError(
                "num_local_samples must be divisible by local global-batch size when explicit rollout mini "
                f"boundaries are absent, got num_local_samples={num_local_samples}, num_local_gbs={num_local_gbs}"
            )
        num_steps_per_rollout = num_local_samples // num_local_gbs

    # With balance_data, synchronise num_steps_per_rollout across DP ranks so
    # collectives stay aligned. Explicit rollout-mini boundaries or divisible
    # fixed-size local steps must already produce the same count on every rank;
    # otherwise fail instead of generating empty batches.
    if args.balance_data:
        local_num_steps_per_rollout = num_steps_per_rollout
        steps_tensor = torch.tensor(
            [num_steps_per_rollout], dtype=torch.int, device=device_utils.make_current_torch_device()
        )
        dist.all_reduce(steps_tensor, op=dist.ReduceOp.MAX, group=dp_group)
        num_steps_per_rollout = steps_tensor.item()
        if num_steps_per_rollout != local_num_steps_per_rollout:
            raise RuntimeError(
                "training step count differs across DP ranks under balance_data: "
                f"local={local_num_steps_per_rollout}, global_max={num_steps_per_rollout}"
            )

    if step_local_sample_counts is None:
        step_local_sample_counts = [num_local_gbs for _ in range(num_steps_per_rollout)]

    if step_global_sample_counts is None and global_batch_size != args.global_batch_size:
        step_global_sample_counts = [global_batch_size for _ in range(num_steps_per_rollout)]
    if step_global_sample_counts is not None:
        rollout_data[ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY] = [int(count) for count in step_global_sample_counts]

    if global_batch_size != args.global_batch_size:
        logger.info(
            f"Using dynamic global_batch_size={global_batch_size} (original={args.global_batch_size}), "
            f"num_local_samples={num_local_samples}, num_steps_per_rollout={num_steps_per_rollout}"
        )

    def _generate_data_iterator(
        rollout_data,
        micro_batch_size,
        micro_batch_indices=None,
        max_tokens_per_gpu=None,
        dummy_micro_batch_offsets=None,
    ):
        data_iterator = []
        for _ in range(vpp_size):
            data_iterator.append(
                DataIterator(
                    rollout_data,
                    micro_batch_size,
                    micro_batch_indices,
                    max_tokens_per_gpu=max_tokens_per_gpu,
                    dummy_micro_batch_offsets=dummy_micro_batch_offsets,
                )
            )
        return data_iterator

    wholepack_plan = rollout_data.pop("_sft_wholepack_v1", None)
    if wholepack_plan is not None:
        from relax.utils.data.wholepack import enabled

        if not enabled(args):
            raise ValueError("Whole-pack metadata requires the optimized training recipe")
        return _generate_data_iterator(
            rollout_data,
            None,
            wholepack_plan["indices"],
            max_tokens_per_gpu=args.max_tokens_per_gpu,
            dummy_micro_batch_offsets=set(wholepack_plan["dummy"]),
        ), [int(wholepack_plan["K"])]

    if not args.use_dynamic_batch_size:
        invalid_counts = [count for count in step_local_sample_counts if count % args.micro_batch_size != 0]
        if invalid_counts:
            raise ValueError(
                "Each rollout mini local sample count must be divisible by micro_batch_size, "
                f"got invalid_counts={invalid_counts}, micro_batch_size={args.micro_batch_size}"
            )
        num_microbatches = [count // args.micro_batch_size for count in step_local_sample_counts]
        data_iterator = _generate_data_iterator(rollout_data, args.micro_batch_size)
    else:
        _max_tokens = max_tokens_per_gpu if max_tokens_per_gpu is not None else args.max_tokens_per_gpu
        assert _max_tokens is not None
        micro_batch_token_capacity = _get_micro_batch_token_capacity(args, _max_tokens, cp_size)
        # calculate the number of mirobatches for each step
        samples = rollout_data["total_lengths"]
        packing_strategy = args.sft_packing_strategy
        assert len(samples) == num_local_samples
        # Bridge pads each THD document before CP splitting, including text-only
        # batches of VL models. Plan with those physical lengths as well.
        needs_unsplit_input = needs_unsplit_forward(args, rollout_data.get("multimodal_train_inputs") is not None)
        if args.qkv_format == "thd" and cp_size > 1 and needs_unsplit_input:
            alignment = vl_cp_document_alignment(args, mpu.get_tensor_model_parallel_world_size(), cp_size)
            samples = [padded_document_length(length, alignment) for length in samples]
        elif getattr(args, "mimo_local_image_cp", False):
            samples = [padded_document_length(length, 2 * cp_size) for length in samples]
        num_microbatches = []
        step_offsets = np.cumsum([0, *step_local_sample_counts]).tolist()
        for i in range(num_steps_per_rollout):
            start = step_offsets[i]
            end = step_offsets[i + 1]
            if packing_strategy == "binpack":
                num_microbatches.append(len(get_binpack_partitions(samples[start:end], micro_batch_token_capacity)))
            else:
                num_microbatches.append(
                    get_minimum_num_micro_batch_size(samples[start:end], micro_batch_token_capacity)
                )

        # Piggyback MIN(rows) on the existing MAX so real peers also use
        # reduced token counts for global MoE loss when a rank needs padding.
        check_moe = lpt and getattr(args, "num_experts", None)
        if check_moe:
            num_microbatches.append(-num_local_samples)
        required_num_microbatches = torch.tensor(
            num_microbatches, dtype=torch.int, device=device_utils.make_current_torch_device()
        )
        dist.all_reduce(required_num_microbatches, op=dist.ReduceOp.MAX, group=dp_group)
        if vpp_size > 1:
            if check_moe:
                required_num_microbatches[:-1] = _round_up_to_microbatch_group(
                    required_num_microbatches[:-1], microbatch_group_size_per_vp_stage
                )
            else:
                required_num_microbatches = _round_up_to_microbatch_group(
                    required_num_microbatches, microbatch_group_size_per_vp_stage
                )

        num_microbatches = required_num_microbatches.tolist()
        if check_moe:
            min_rows = -num_microbatches.pop()

        use_runtime_balancing = bool(getattr(args, "use_runtime_aware_balancing", False))
        runtime_cost_model = rollout_data.get("_runtime_cost_model") if use_runtime_balancing else None
        runtime_bucket = rollout_data.get("_runtime_cost_bucket") if use_runtime_balancing else None
        sample_vision_patches = (
            _extract_sample_vision_patches(rollout_data, len(samples)) if runtime_cost_model is not None else None
        )

        # Prefer Karmarkar-Karp balancing when it respects capacity. If it
        # overflows, first-fit reconstructs the schedule used to derive the
        # local K, keeping indivisible oversized samples isolated, then
        # deterministically splits it to the DP/VPP K.
        micro_batch_indices = []
        dummy_micro_batch_offsets: set[int] = set()
        for i, num_mbs in enumerate(num_microbatches):
            start = step_offsets[i]
            end = step_offsets[i + 1]
            step_samples = samples[start:end]
            partitions = None
            local_dummy_offsets: set[int] = set()
            if runtime_cost_model is not None:
                from relax.utils.data.runtime_balancing import (
                    CostBucketKey,
                    SampleCostSpec,
                    pack_local_runtime_balanced_microbatches,
                )

                bucket = runtime_bucket if runtime_bucket is not None else CostBucketKey()
                if runtime_cost_model.is_bucket_ready(bucket):
                    step_specs = [
                        SampleCostSpec(
                            sample_idx=local_idx,
                            seq_len=int(length),
                            vision_patches=(
                                int(sample_vision_patches[start + local_idx])
                                if sample_vision_patches is not None
                                else 0
                            ),
                        )
                        for local_idx, length in enumerate(step_samples)
                    ]
                    try:
                        partitions, local_dummy_offsets = pack_local_runtime_balanced_microbatches(
                            step_specs,
                            num_microbatches=num_mbs,
                            token_capacity=micro_batch_token_capacity,
                            cost_model=runtime_cost_model,
                            bucket=bucket,
                        )
                    except (ValueError, RuntimeError):
                        partitions = None

            if partitions is None:
                partitions, local_dummy_offsets = _get_seqlen_partitions_with_dummy_padding(
                    step_samples,
                    num_mbs,
                    micro_batch_token_capacity,
                    packing_strategy=packing_strategy,
                    lpt=lpt,
                )
            base_offset = len(micro_batch_indices)
            micro_batch_indices.extend([[idx + start for idx in partition] for partition in partitions])
            dummy_micro_batch_offsets.update(base_offset + offset for offset in local_dummy_offsets)

        if runtime_cost_model is not None and dist.is_initialized():
            # Guarantee identical microbatch ordering across TP/PP/CP peers of the
            # same model replica (even when multimodal_train_inputs is absent on PP > 0).
            if mpu.get_pipeline_model_parallel_world_size() > 1:
                pp_group = mpu.get_pipeline_model_parallel_group()
                pp_src = dist.get_global_rank(pp_group, 0)
                plan_box = [micro_batch_indices, sorted(dummy_micro_batch_offsets)]
                dist.broadcast_object_list(plan_box, src=pp_src, group=pp_group)
                micro_batch_indices = plan_box[0]
                dummy_micro_batch_offsets = set(plan_box[1])
            tcp_group = mpu.get_tensor_and_context_parallel_group()
            if dist.get_world_size(group=tcp_group) > 1:
                tcp_src = dist.get_global_rank(tcp_group, 0)
                plan_box = [micro_batch_indices, sorted(dummy_micro_batch_offsets)]
                dist.broadcast_object_list(plan_box, src=tcp_src, group=tcp_group)
                micro_batch_indices = plan_box[0]
                dummy_micro_batch_offsets = set(plan_box[1])

        if getattr(args, "dynamic_context_parallel", False):
            # Dynamic CP: within each step, order micro-batches by their longest
            # packed sub-sequence, ascending (shortest first).
            total_lengths = rollout_data["total_lengths"]
            step_mb_offsets = np.cumsum([0, *num_microbatches]).tolist()
            ordered: list[list[int]] = []
            ordered_dummy_offsets: set[int] = set()
            for s in range(len(num_microbatches)):
                block = [
                    (micro_batch_indices[offset], offset in dummy_micro_batch_offsets)
                    for offset in range(step_mb_offsets[s], step_mb_offsets[s + 1])
                ]
                block.sort(key=lambda item: max((total_lengths[i] for i in item[0]), default=0))
                for micro_batch, is_dummy in block:
                    if is_dummy:
                        ordered_dummy_offsets.add(len(ordered))
                    ordered.append(micro_batch)
            micro_batch_indices = ordered
            dummy_micro_batch_offsets = ordered_dummy_offsets

        flat_micro_batch_indices = [
            idx
            for offset, partition in enumerate(micro_batch_indices)
            if offset not in dummy_micro_batch_offsets
            for idx in partition
        ]
        if len(flat_micro_batch_indices) != num_local_samples or sorted(flat_micro_batch_indices) != list(
            range(num_local_samples)
        ):
            raise RuntimeError("dynamic microbatch partitions must contain every local sample exactly once")
        logger.info(
            f"After dynamic batching, num_microbatches: {num_microbatches}, micro_batch_indices: {micro_batch_indices}, "
            f"dummy_microbatches={len(dummy_micro_batch_offsets)}"
        )
        data_iterator = _generate_data_iterator(
            rollout_data,
            None,
            micro_batch_indices,
            max_tokens_per_gpu=_max_tokens,
            dummy_micro_batch_offsets=dummy_micro_batch_offsets,
        )
        if check_moe and min_rows < num_microbatches[0]:
            for iterator in data_iterator:
                # Dynamic CP sorts packs independently, so a dummy can move to any slot.
                iterator.first_lpt_dummy = 0 if getattr(args, "dynamic_context_parallel", False) else min_rows

    return (
        data_iterator,
        num_microbatches,
    )


def log_rollout_data(
    rollout_id: int,
    args: Namespace,
    rollout_data: RolloutBatch,
) -> None:
    """Summarize rollout fields and log reduced metrics on PP last stage, TP
    rank 0.

    - Tensor-valued lists are concatenated and averaged. For token-level metrics
      like log-probs/returns/advantages/values, computes a CP-correct sample mean
      using `loss_masks` and total/response lengths.
    - Non-tensor lists are averaged elementwise.
    - Scalars are converted to Python numbers.
    """
    if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_last_stage():
        # Under dynamic CP, rollout_data was merged back to full-length responses
        # (dynamic_cp_merge_output), so metrics here run on full data — use cp=1 (no
        # zig-zag chunking / no * cp_size scaling), matching the merged layout.
        cp_size = 1 if getattr(args, "dynamic_context_parallel", False) else mpu.get_context_parallel_world_size()
        log_dict = {}
        metric_weights = {}
        metric_reductions = {}
        is_sft = is_sft_mode(args)
        response_lengths = rollout_data["response_lengths"]
        loss_masks = rollout_data["loss_masks"]
        total_lengths = rollout_data["total_lengths"]
        sample_index_mask_sums = rollout_data.get("sample_index_mask_sums", None)
        step_global_sample_counts = rollout_data.get(ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY)
        if step_global_sample_counts is not None:
            global_identity_count = sum(int(count) for count in step_global_sample_counts)
        elif "dynamic_global_batch_size" in rollout_data:
            global_identity_count = int(rollout_data["dynamic_global_batch_size"])
        else:
            global_identity_count = int(args.rollout_batch_size) * int(args.n_samples_per_prompt)
        max_seq_lens = rollout_data.get("max_seq_lens", None)
        padded_total_lengths = maybe_padded_total_lengths(
            total_lengths,
            args.qkv_format,
            needs_unsplit_forward(args, rollout_data.get("multimodal_train_inputs") is not None),
            args=args,
        )

        for key, val in rollout_data.items():
            if is_sft and key in ("response_lengths", "total_lengths", "learn_lengths", "non_learn_lengths"):
                continue
            if key in [
                "tokens",
                "multimodal_train_inputs",
                "loss_masks",
                "sample_indices",
                "dataset_ids",
                "sft_metric_groups",
                "sample_index_mask_sums",
                # An opaque join key, not a measurement: averaging it would put a
                # meaningless ~1e18 scalar on the metrics dashboard.
                "sample_export_ids",
                "agentic_group_ids",
                "rollout_routed_experts",
                "rollout_replay_refs",
                "sampling_replay_partition",
                *SAMPLING_MASK_FIELDS,
                "rollout_topk_token_ids",
                "rollout_topk_log_probs",
                "rollout_topk_support_complete",
                "max_seq_lens",
                "dynamic_global_batch_size",
                "packed_seq_params",
                "vlm_packed_seq_params",
                "__loss_scale__",
                "_sft_wholepack_v1",
                ROLLOUT_MINI_LOCAL_SAMPLE_COUNTS_KEY,
                ROLLOUT_MINI_GLOBAL_SAMPLE_COUNTS_KEY,
                ROLLOUT_MINI_PROMPT_GROUP_COUNTS_KEY,
                "preference_pair_costs",
                "preference_pair_ids",
                "preference_branch_pair_ids",
                "preference_is_chosen",
            ]:
                continue
            if args.use_opd and key in OPD_ROLLOUT_LOG_SKIP_FIELDS:
                continue
            # Upload per-sample means. Plain numeric row metrics carry their
            # local row counts into the DP reduction because identity-aware
            # placement can assign different physical row counts to each DP.
            if isinstance(val, (list, tuple)):
                if isinstance(val[0], torch.Tensor):
                    # NOTE: Here we have to do the clone().detach(), otherwise the tensor will be
                    # modified in place and will cause problem for the next rollout.
                    use_sample_mean = key in [
                        "rewards",
                        "log_probs",
                        "ref_log_probs",
                        "rollout_log_probs",
                        "returns",
                        "advantages",
                        "values",
                        "teacher_log_probs",
                        "opd_kl_term",
                    ]
                    if use_sample_mean:
                        val = torch.cat(val).clone().detach()
                        val = val.to(loss_masks[0].device)
                        sum_of_sample_mean = get_sum_of_sample_mean(
                            total_lengths,
                            response_lengths,
                            loss_masks,
                            qkv_format=args.qkv_format,
                            max_seq_lens=max_seq_lens,
                            padded_total_lengths=padded_total_lengths,
                            dynamic_cp_size=cp_size,
                            sample_denoms=sample_index_mask_sums,
                        )
                        dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
                        val = cp_size * sum_of_sample_mean(val) * dp_size / global_identity_count
                    else:
                        try:
                            val = torch.cat(val).clone().detach().float()
                        except RuntimeError:
                            # Tensors have mismatched shapes (e.g. variable-length mbs in
                            # streaming mode) — fall back to per-mb mean then average.
                            val = torch.stack([v.float().mean() for v in val])
                        val = val.mean() * cp_size
                else:
                    if not isinstance(val[0], (int, float)):
                        continue
                    metric_weights[key] = len(val)
                    val = sum(val) / len(val)
            elif isinstance(val, torch.Tensor):
                val = val.float().mean()
            else:
                continue
            log_dict[key] = val.item() if isinstance(val, torch.Tensor) else val

        if is_sft and total_lengths:
            # Raw per-sample multimodal inputs stay on CPU; count before packing
            # and include text-only rows as zeros, matching rollout metrics.
            mm_inputs = rollout_data.get("multimodal_train_inputs")
            if mm_inputs is None:
                mm_inputs = [None] * len(total_lengths)
            counts = {
                "total_lengths": total_lengths,
                "learn_lengths": rollout_data["learn_lengths"],
                "non_learn_lengths": rollout_data["non_learn_lengths"],
                "image_count": [count_images(None, mm) for mm in mm_inputs],
                "multimodal_token_count": [get_multimodal_token_counts(mm)["total"] for mm in mm_inputs],
            }
            for name, values in counts.items():
                log_dict[f"{name}/min"] = min(values)
                log_dict[f"{name}/mean"] = sum(values) / len(values)
                log_dict[f"{name}/max"] = max(values)
                metric_weights[f"{name}/mean"] = len(values)
                metric_reductions[f"{name}/min"] = "min"
                metric_reductions[f"{name}/max"] = "max"

        if total_lengths and not is_sft:
            dp_group = mpu.get_data_parallel_group(with_context_parallel=True)
            stats = torch.tensor(
                [max(total_lengths), -min(total_lengths)],
                dtype=torch.int64,
                device=device_utils.make_current_torch_device(),
            )
            dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=dp_group)
            log_dict["total_lengths/max"] = int(stats[0].item())
            log_dict["total_lengths/min"] = -int(stats[1].item())

        reduced_log_dict = gather_log_data("rollout", args, rollout_id, log_dict, metric_weights, metric_reductions)
        if args.ci_test and reduced_log_dict is not None:
            if (
                rollout_id == 0
                and "rollout/log_probs" in reduced_log_dict
                and "rollout/ref_log_probs" in reduced_log_dict
            ):
                # TODO: figure out why there is a small numerical difference in log_probs and ref_log_probs in CI test, and whether it's expected or not.
                # assert reduced_log_dict["rollout/log_probs"] == reduced_log_dict["rollout/ref_log_probs"]
                assert abs(reduced_log_dict["rollout/log_probs"] - reduced_log_dict["rollout/ref_log_probs"]) < 1e-8
            if "rollout/log_probs" in reduced_log_dict:
                assert -0.5 < reduced_log_dict["rollout/log_probs"] < 0
            if "rollout/entropy" in reduced_log_dict:
                assert 0 < reduced_log_dict["rollout/entropy"] < 0.5

    if args.log_multi_turn:
        log_multi_turn_data(rollout_id, args, rollout_data)


def log_multi_turn_data(rollout_id: int, args: Namespace, rollout_data: RolloutBatch) -> None:
    """Log multi-turn auxiliary metrics such as raw/observed response lengths
    and rounds.

    Operates only on PP last stage and TP rank 0. Uses GPU tensors when
    available to compute statistics without host transfers.
    """
    if mpu.get_tensor_model_parallel_rank() == 0 and mpu.is_pipeline_last_stage():
        log_dict = {}
        for key, val in rollout_data.items():
            if key == "loss_masks":
                if val:  # Check if val is not empty
                    device = val[0].device  # Get device from first tensor

                    # Vectorized length calculation using torch
                    raw_response_lengths = torch.tensor([v.shape[0] for v in val], dtype=torch.float32, device=device)
                    log_dict["raw_response_length/response_length_mean"] = raw_response_lengths.mean().item()
                    log_dict["raw_response_length/response_length_max"] = raw_response_lengths.max().item()
                    log_dict["raw_response_length/response_length_min"] = raw_response_lengths.min().item()
                    log_dict["raw_response_length/response_length_clip_ratio"] = (
                        (raw_response_lengths >= args.rollout_max_response_len).float().mean().item()
                    )

                    # Vectorized sum calculation using torch - stay on GPU
                    wo_obs_response_lengths = torch.tensor(
                        [v.sum().item() for v in val], dtype=torch.float32, device=device
                    )
                    log_dict["wo_obs_response_length/response_length_mean"] = wo_obs_response_lengths.mean().item()
                    log_dict["wo_obs_response_length/response_length_max"] = wo_obs_response_lengths.max().item()
                    log_dict["wo_obs_response_length/response_length_min"] = wo_obs_response_lengths.min().item()
            if key == "round_number":
                # Use numpy for vectorized round number statistics
                round_number_array = np.array(val)
                log_dict["multi_turn_metric/round_number_mean"] = np.mean(round_number_array)
                log_dict["multi_turn_metric/round_number_max"] = np.max(round_number_array)
                log_dict["multi_turn_metric/round_number_min"] = np.min(round_number_array)
        gather_log_data("multi_turn", args, rollout_id, log_dict)


def log_perf_data_fwd(args, rollout_id):
    from megatron.core import mpu

    timer_instance = Timer()
    log_dict_raw = deepcopy(timer_instance.log_dict())
    timer_instance.reset()
    is_primary_rank = (
        mpu.get_tensor_model_parallel_rank() == 0
        and mpu.is_pipeline_last_stage()
        and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
    )

    if not is_primary_rank:
        return

    log_dict = {f"perf/{key}_time": val for key, val in log_dict_raw.items()}
    step = compute_rollout_step(args, rollout_id)
    log_dict["actor_fwd/step"] = step
    tracking_utils.log(args, log_dict, step_key="actor_fwd/step")


def log_perf_data(rollout_id: int, args: Namespace, flops_counter: FlopsCounter | None = None) -> None:
    train_metric_utils.log_perf_data_raw(
        rollout_id=rollout_id,
        args=args,
        is_primary_rank=(
            mpu.get_tensor_model_parallel_rank() == 0
            and mpu.is_pipeline_last_stage()
            and mpu.get_data_parallel_rank(with_context_parallel=True) == 0
        ),
        flops_counter=flops_counter,
        world_size=dist.get_world_size(),
        # A Gloo collective once per window: every rank of the actor group must reach it.
        extra_metrics=straggler_rollout_end(rollout_id),
    )


def sync_actor_critic_data(
    args: Namespace,
    rollout_data: RolloutBatch | None = None,
    group: dist.ProcessGroup | None = None,
) -> None:
    """Broadcast `values` (from critic) and optionally
    `log_probs`/`ref_log_probs` (from actor) across PP ranks to align data
    dependencies.

    - Values are broadcast from src=1.
    - Log-probs and ref-log-probs are broadcast from src=0 when KL is used.
    Updates `rollout_data` in place with the synchronized tensors.
    """
    log_probs_key = "log_probs" if not args.use_rollout_logprobs else "rollout_log_probs"
    values, log_probs, ref_log_probs = map(rollout_data.get, ("values", log_probs_key, "ref_log_probs"))

    # return when not the pp last stage
    if not values and not log_probs:
        return

    handles = []

    if not values:
        values = [torch.empty_like(log_prob) for log_prob in log_probs]
    for value in values:
        handles.append(dist.broadcast(value, src=1, group=group, async_op=True))

    if args.kl_coef != 0 or args.use_kl_loss:
        if not log_probs:
            log_probs = [torch.empty_like(value) for value in values]
        if not ref_log_probs:
            ref_log_probs = [torch.empty_like(value) for value in values]
        for ref_log_prob, log_prob in zip(ref_log_probs, log_probs, strict=False):
            handles.append(dist.broadcast(log_prob, src=0, group=group, async_op=True))
            handles.append(dist.broadcast(ref_log_prob, src=0, group=group, async_op=True))

    for handle in handles:
        handle.wait()

    rollout_data.update(
        {
            k: v
            for k, v in {
                "values": values,
                log_probs_key: log_probs,
                "ref_log_probs": ref_log_probs,
            }.items()
            if v is not None
        }
    )


def _prebuild_cp_route(
    packed: PackedSeqParams, offsets: Sequence[int], cp_size: int, cp_rank: int, device: torch.device
) -> None:
    """Build one microbatch route from producer CPU geometry, without a D2H
    copy."""
    if cp_size <= 1:
        return
    from megatron.core.context_parallel_layout.routes import build_thd_cp_partition_route

    packed.cp_partition_route = build_thd_cp_partition_route(
        torch.tensor(offsets, dtype=torch.int64, device="cpu"), cp_size, cp_rank, device=device
    )


def _map_packed_seq_params(data: PackedSeqParams, map_value: Callable[[Any], Any]) -> PackedSeqParams:
    record = valid_physical_layout(data)
    mapped = copy(data)
    for name, value in vars(data).items():
        # ThdCpRoute is a dataclass, not a list/dict handled by the tensor mapper.
        # Preserve host split sizes while mapping the two device index tensors.
        if name == "cp_partition_route" and value is not None:
            route = copy(value)
            route.zigzag_index = map_value(value.zigzag_index)
            route.contiguous_index = map_value(value.contiguous_index)
            setattr(mapped, name, route)
            continue
        setattr(mapped, name, map_value(value))
    rebind_mapped_layout(mapped, record)
    return mapped


def move_tensors_to_device(data: Any, device: torch.device, *, non_blocking: bool = False) -> Any:
    """Recursively move tensors in a (nested) dict/list to the specified
    device.

    Non-tensor values are left unchanged.
    """
    if isinstance(data, dict):
        # MoonViT consumes grid_thws as Python geometry. Preserve host metadata
        # instead of copying it to CUDA only to synchronize it back in forward.
        # Sampling replay also selects CSR rows on CPU before building its GPU mask.
        return {
            k: v
            if k in ("grid_thws", *SAMPLING_MASK_FIELDS)
            else move_tensors_to_device(v, device, non_blocking=non_blocking)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [move_tensors_to_device(v, device, non_blocking=non_blocking) for v in data]
    if isinstance(data, tuple):
        return tuple(move_tensors_to_device(v, device, non_blocking=non_blocking) for v in data)
    if isinstance(data, PackedSeqParams):
        return _map_packed_seq_params(
            data,
            lambda value: move_tensors_to_device(value, device, non_blocking=non_blocking),
        )
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=non_blocking)
    return data  # e.g., int, str, None, etc.


def pin_tensors(data: Any) -> Any:
    """Recursively pin CPU tensors in a pre-packed micro-batch."""
    if isinstance(data, dict):
        return {k: pin_tensors(v) for k, v in data.items()}
    if isinstance(data, list):
        return [pin_tensors(v) for v in data]
    if isinstance(data, tuple):
        return tuple(pin_tensors(v) for v in data)
    if isinstance(data, PackedSeqParams):
        return _map_packed_seq_params(data, pin_tensors)
    if isinstance(data, torch.Tensor) and data.device.type == "cpu":
        try:
            return data.contiguous().pin_memory()
        except RuntimeError as exc:
            from relax.utils.data.micro_batch_ring import _raise_pin_memory_failure

            _raise_pin_memory_failure("pin_tensors", exc)
    return data


def record_tensors_on_stream(data: Any, stream: Any) -> None:
    """Keep asynchronously copied tensors alive on the consuming stream."""
    if isinstance(data, dict):
        for value in data.values():
            record_tensors_on_stream(value, stream)
    elif isinstance(data, (list, tuple)):
        for value in data:
            record_tensors_on_stream(value, stream)
    elif isinstance(data, PackedSeqParams):
        for name, value in vars(data).items():
            if name == "cp_partition_route" and value is not None:
                record_tensors_on_stream(value.zigzag_index, stream)
                record_tensors_on_stream(value.contiguous_index, stream)
            else:
                record_tensors_on_stream(value, stream)
    elif isinstance(data, torch.Tensor) and data.device.type != "cpu":
        data.record_stream(stream)
