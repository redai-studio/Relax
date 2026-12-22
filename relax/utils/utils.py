# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import os
import socket
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import ray
import torch
from tensordict import TensorDict, TensorDictBase

from relax.algorithms import get_algorithm
from relax.algorithms.rewards import REWARD_NORMALIZERS
from relax.distributed.replay_manager import replay_data_manager, rollout_kinds
from relax.distributed.replay_manager.producer import PendingSampleWrite
from relax.utils.agentic_obs import observation_data_fields
from relax.utils.agentic_obs.records import UNASSIGNED_SAMPLE_EXPORT_ID, encode_group_ids, group_ids_to_tensor
from relax.utils.data.image_refs import MULTIMODAL_PAYLOAD_FIELDS
from relax.utils.device import get_ray_accelerator_name
from relax.utils.env import Envs, propagated_env_vars, validate_env
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.multimodal.stats import get_image_metric_inputs
from relax.utils.timer import Timer
from relax.utils.tracing.decorators import trace_transfer
from relax.utils.types import RolloutBatch, Sample


logger = get_logger(__name__)
CURRENT_ROLLOUT_BATCH = []


def _has_image_inputs(multimodal_train_inputs) -> bool:
    """Detect image payloads without requiring model-specific grid metadata."""
    if multimodal_train_inputs is None:
        return False
    inputs = [multimodal_train_inputs] if isinstance(multimodal_train_inputs, dict) else multimodal_train_inputs
    for mm_input in inputs:
        if mm_input is None:
            continue
        for key in ("pixel_values", "image_position_ids"):
            value = mm_input.get(key)
            if value is not None and (value.numel() > 0 if isinstance(value, torch.Tensor) else len(value) > 0):
                return True
        grid, _ = get_image_metric_inputs(mm_input)
        if grid is not None and len(grid) > 0:
            return True
    return False


def _extract_image_grids(multimodal_train_inputs) -> list[tuple[int, int, int]]:
    """Keep original CPU (T,H,W) geometry for model-specific FLOPs estimates.

    MoonViT attends over T*H*W before temporal pooling; a list of per-frame H*W
    lengths loses this information. Called on rollout metadata, before the
    training batch moves tensors to the accelerator.
    """
    inputs = [multimodal_train_inputs] if isinstance(multimodal_train_inputs, dict) else multimodal_train_inputs
    grids: list[tuple[int, int, int]] = []
    for mm_input in inputs:
        if mm_input is None:
            continue
        image_grid, _ = get_image_metric_inputs(mm_input)
        for grid in (image_grid, mm_input.get("video_grid_thw")):
            if grid is None:
                continue
            if isinstance(grid, torch.Tensor):
                grid = grid.tolist()
            grids.extend((int(t), int(h), int(w)) for t, h, w in grid)
    return grids


def _extract_images_seqlens(multimodal_train_inputs) -> list[int]:
    """Legacy per-frame H*W counts; keep existing non-K3 estimator
    semantics."""
    return [h * w for t, h, w in _extract_image_grids(multimodal_train_inputs) for _ in range(t)]


def _extract_audio_seqlens(multimodal_train_inputs) -> list[int]:
    """Extract per-audio raw mel feature lengths from multimodal_train_inputs.

    Accepts either:
      - ``list[dict | None]``: per-sample dicts (pre-batch format)
      - ``dict``: concatenated tensors (post-``prepare_batch`` format)

    Returns the effective mel frame count for each audio clip, derived from
    ``feature_attention_mask.sum(-1)``.
    """
    if isinstance(multimodal_train_inputs, dict):
        feat_mask = multimodal_train_inputs.get("feature_attention_mask")
        if feat_mask is None:
            return []
        if isinstance(feat_mask, torch.Tensor):
            return feat_mask.sum(-1).tolist()
        return torch.tensor(feat_mask).sum(-1).tolist()

    audio_seqlens: list[int] = []
    for mm_input in multimodal_train_inputs:
        if mm_input is None:
            continue
        feat_mask = mm_input.get("feature_attention_mask")
        if feat_mask is None:
            continue
        if isinstance(feat_mask, torch.Tensor):
            lengths = feat_mask.sum(-1)
            audio_seqlens.extend(lengths.tolist())
        elif isinstance(feat_mask, (list, np.ndarray)):
            feat_mask_t = torch.tensor(feat_mask)
            lengths = feat_mask_t.sum(-1)
            audio_seqlens.extend(lengths.tolist())
    return audio_seqlens


def record_batch_perf_metadata(
    rollout_data: RolloutBatch,
    dp_group: torch.distributed.ProcessGroup,
    *,
    include_response_lens: bool,
    unique_data: bool = True,
) -> None:
    """Gather original sample lengths and CPU modality metadata once per DP
    group.

    ``unique_data=False`` marks TP/CP partners that replay an identical
    shard: they skip extraction and contribute empty metadata so each sample
    is counted once while every rank still joins the collective.
    """
    if unique_data:
        mm_inputs = rollout_data.get("multimodal_train_inputs") or []
        response_lens = []
        if include_response_lens:
            # SFT already counted supervised tokens on CPU before moving its loss masks.
            if "learn_lengths" in rollout_data:
                response_lens = rollout_data["learn_lengths"]
            else:
                counts = [torch.as_tensor(mask).sum() for mask in rollout_data["loss_masks"]]
                if counts:
                    response_lens = torch.stack(counts).to(device="cpu", dtype=torch.long).tolist()
        local_metadata = (
            rollout_data["total_lengths"],
            response_lens,
            _has_image_inputs(mm_inputs),
            _extract_image_grids(mm_inputs),
            _extract_audio_seqlens(mm_inputs),
        )
    else:
        local_metadata = ([], [], False, [], [])
    # Text-only ranks also participate when another DP shard contains images.
    gathered = [None] * torch.distributed.get_world_size(dp_group)
    torch.distributed.all_gather_object(gathered, local_metadata, group=dp_group)
    lengths, responses, has_images, grids, audio = zip(*gathered, strict=True)
    timer = Timer()
    timer.seq_lens = [length for shard in lengths for length in shard]
    timer.response_lens = [length for shard in responses for length in shard]
    timer.has_image_inputs = any(has_images)
    timer.image_grid_thw = [grid for shard in grids for grid in shard]
    timer.images_seqlens = [h * w for t, h, w in timer.image_grid_thw for _ in range(t)]
    timer.audio_seqlens = [length for shard in audio for length in shard]


def _has_multimodal_payload(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.numel() > 0
    if isinstance(value, np.ndarray):
        return value.size > 0
    if isinstance(value, (dict, TensorDictBase)):
        get_value = value.get_non_tensor if isinstance(value, TensorDictBase) else value.get
        return any(_has_multimodal_payload(get_value(key)) for key in value.keys())
    if isinstance(value, (list, tuple)):
        return any(_has_multimodal_payload(item) for item in value)
    return bool(value)


def _requires_text_only_turbo_rollouts(args: Any) -> bool:
    if args.train_backend != "fsdp_turbo" or getattr(args, "loss_type", None) == "sft":
        return False
    from relax.utils.model_assets import get_local_model_assets

    _, config = get_local_model_assets(getattr(args, "hf_checkpoint", None))
    return config.get("model_type") not in ("kimi_k31", "kimi_k31_pro")


def _validate_turbo_rollout_payload(args: Any, train_data: Any) -> None:
    if not _requires_text_only_turbo_rollouts(args):
        return
    get_field = train_data.get_non_tensor if isinstance(train_data, TensorDictBase) else train_data.get
    if any(_has_multimodal_payload(get_field(key, None)) for key in ("multimodal_inputs", *MULTIMODAL_PAYLOAD_FIELDS)):
        raise ValueError("fsdp_turbo supports text GRPO only; multimodal rollout payloads are unsupported")


def _flat_sc_tensor(values: np.ndarray) -> torch.Tensor:
    row = values.ravel()
    # from_numpy requires a writable buffer; native rollout arrays already are.
    return torch.from_numpy(row if row.flags.writeable else row.copy())


def convert_samples_to_train_data(args: Any, samples: list[Sample] | list[list[Sample]]):
    """Convert inference generated samples to training data."""
    if _requires_text_only_turbo_rollouts(args):
        for item in samples:
            for sample in item if isinstance(item, list) else [item]:
                if _has_multimodal_payload(sample.multimodal_inputs) or _has_multimodal_payload(
                    sample.multimodal_train_inputs
                ):
                    raise ValueError("fsdp_turbo supports text GRPO only; multimodal rollout payloads are unsupported")
    # Native generative RL emits a lightweight diffusion TQ row (numeric-only)
    # via a declared hook, so the default token converter below is bypassed
    # (design doc 8.3). When unset the standard token path runs unchanged.
    custom_convert_path = args.custom_convert_samples_to_train_data_path
    observation_fields = observation_data_fields(args)
    if custom_convert_path is not None:
        custom_convert_func = load_function(custom_convert_path)
        train_data = custom_convert_func(args, samples)
        _validate_turbo_rollout_payload(args, train_data)
        if args.advantage_estimator == "score_centering":
            from relax.utils.score_centering import SCORE_CENTERING_FIELDS

            missing = [field for field in (*SCORE_CENTERING_FIELDS, "rollout_log_probs") if field not in train_data]
            if missing:
                raise ValueError(
                    f"Score Centering custom converter omitted required behavior probability fields: {missing}"
                )
            if "rollout_topk_support_complete" not in train_data:
                log_probs = train_data["rollout_log_probs"]
                train_data["rollout_topk_support_complete"] = (
                    torch.zeros_like(log_probs, dtype=torch.bool)
                    if isinstance(log_probs, torch.Tensor)
                    else [torch.zeros(len(row), dtype=torch.bool) for row in log_probs]
                )
        if "sample_export_ids" in observation_fields:
            # Output rows may be reordered/expanded. Missing observation IDs
            # degrade to unknown, while the requested TQ columns must still be published.
            rows = (
                int(train_data.batch_size[0])
                if isinstance(train_data, TensorDict)
                else len(
                    next(train_data[key] for key in ("total_lengths", "tokens", "sample_indices") if key in train_data)
                )
            )
            try:
                ids = train_data.get("sample_export_ids")
                if isinstance(ids, torch.Tensor):
                    if ids.device.type != "cpu" or ids.dtype != torch.int64 or ids.ndim != 1:
                        raise ValueError("sample_export_ids must be a one-dimensional CPU int64 column")
                    ids = ids.tolist()
                flat_samples = [sample for item in samples for sample in (item if isinstance(item, list) else [item])]
                by_id = {sample.sample_export_id: sample.agentic_group_id or "" for sample in flat_samples}
                if (
                    ids is None
                    or len(ids) != rows
                    or any(type(value) is not int or not UNASSIGNED_SAMPLE_EXPORT_ID <= value < 2**63 for value in ids)
                ):
                    raise ValueError("missing or misaligned sample_export_ids")
                groups = [by_id[export_id] if export_id >= 0 else "" for export_id in ids]
            except Exception as error:
                logger.warning("agentic_obs: custom converter identities unavailable: %s", error)
                ids, groups = [UNASSIGNED_SAMPLE_EXPORT_ID] * rows, [""] * rows
            train_data["sample_export_ids"] = (
                torch.tensor(ids, dtype=torch.int64) if isinstance(train_data, TensorDict) else ids
            )
            if "agentic_group_ids" in observation_fields:
                encoded = encode_group_ids(groups)
                train_data["agentic_group_ids"] = (
                    group_ids_to_tensor(encoded) if isinstance(train_data, TensorDict) else encoded
                )
        return train_data

    rewards = post_process_rewards(args, samples)

    assert len(rewards) == len(samples)

    if any(isinstance(reward, list) for reward in rewards):
        if args.advantage_estimator not in ("grpo", "gspo", "sapo", "cispo", "m2po", "rloo", "score_centering"):
            raise ValueError(f"dense rewards are not supported for {args.advantage_estimator!r}")
        rewards = [
            reward if isinstance(reward, list) else [reward] * sample.response_length
            for reward, sample in zip(rewards, samples, strict=True)
        ]

    sample_indices = [sample.index for sample in samples]
    train_data = {
        "tokens": [sample.tokens for sample in samples],
        "response_lengths": [sample.response_length for sample in samples],
        # some reward model, e.g. remote rm, may return multiple rewards,
        # we could use key to select the reward.
        "rewards": rewards,
        "group_index": [sample.group_index if sample.group_index is not None else 0 for sample in samples],
        "truncated": [1 if sample.status == Sample.Status.TRUNCATED else 0 for sample in samples],
        "sample_indices": sample_indices,
    }

    if getattr(args, "use_rollout_sampling_replay", False):
        for sample in samples:
            mask = sample.rollout_sampling_mask
            if mask is None:
                raise ValueError(f"Sample {sample.index}: missing rollout_sampling_mask with sampling replay enabled")
            if len(mask) != sample.response_length:
                raise ValueError(f"Sample {sample.index}: sampling mask length must match response_length")
            behavior_log_probs = np.asarray(sample.rollout_log_probs, dtype=np.float64)
            if (
                behavior_log_probs.shape != (len(mask),)
                or not np.isfinite(behavior_log_probs).all()
                or (behavior_log_probs > 1e-6).any()
            ):
                raise ValueError(f"Sample {sample.index}: expected one finite behavior logprob per response token")
            singleton = np.diff(mask.offsets.numpy()) == 1
            if not np.allclose(np.exp(behavior_log_probs[singleton]), 1.0, rtol=1e-5, atol=1e-5):
                raise ValueError(f"Sample {sample.index}: singleton support must have unit behavior probability")
        if not replay_data_manager.uses_references:
            train_data["rollout_sampling_mask_ids"] = [sample.rollout_sampling_mask.ids for sample in samples]
            train_data["rollout_sampling_mask_offsets"] = [sample.rollout_sampling_mask.offsets for sample in samples]

    # loss mask
    # TODO: compress the loss mask
    loss_masks = []
    for sample in samples:
        # always instantiate loss_mask if not provided
        if sample.loss_mask is None:
            sample.loss_mask = [1] * sample.response_length
        else:
            # NOTE(jiajia): loss_mask is not None only if args.mask_offpolicy_in_partial_rollout is True, so we need to pad it to response_length.
            sample.loss_mask += [1] * (sample.response_length - len(sample.loss_mask))

        assert len(sample.loss_mask) == sample.response_length, (
            f"loss mask length {len(sample.loss_mask)} != response length {sample.response_length}"
        )
        if sample.remove_sample:
            sample.loss_mask = [0] * sample.response_length
        loss_masks.append(sample.loss_mask)
    train_data["loss_masks"] = loss_masks
    mask_sums_by_sample_index: dict[Any, int] = {}
    for sample_index, loss_mask in zip(sample_indices, loss_masks, strict=True):
        mask_sums_by_sample_index[sample_index] = mask_sums_by_sample_index.get(sample_index, 0) + int(sum(loss_mask))
    train_data["sample_index_mask_sums"] = [mask_sums_by_sample_index[sample_index] for sample_index in sample_indices]

    # For rollout buffer
    if samples[0].metadata and "round_number" in samples[0].metadata:
        train_data["round_number"] = [sample.metadata["round_number"] for sample in samples]

    # Add rollout log probabilities for off-policy correction
    if samples[0].rollout_log_probs is not None:
        train_data["rollout_log_probs"] = [sample.rollout_log_probs for sample in samples]

    if args.advantage_estimator == "score_centering":
        from relax.utils.score_centering import (
            SCORE_CENTERING_FIELDS,
            resolve_score_centering_vocab_size,
            validate_score_centering_sample,
        )

        sc_vocab_size = resolve_score_centering_vocab_size(args)
        for sample in samples:
            validate_score_centering_sample(sample, args.rollout_top_logprobs_num, vocab_size=sc_vocab_size)
        # Keep candidate IDs int32 in transit. The training reader converts them to torch.long for indexing.
        for field in SCORE_CENTERING_FIELDS:
            train_data[field] = [_flat_sc_tensor(getattr(sample, field)) for sample in samples]
        train_data["rollout_topk_support_complete"] = [
            _flat_sc_tensor(sample.rollout_topk_support_complete)
            if sample.rollout_topk_support_complete is not None
            else torch.zeros(sample.response_length, dtype=torch.bool)
            for sample in samples
        ]

    producer = replay_data_manager.register_producer(rollout_kinds(args))
    train_data.update(producer.build_tq_fields(samples, model_args=args))

    if args.use_rollout_indexer_replay:
        indexer_topk = [getattr(sample, "rollout_indexer_topk", None) for sample in samples]
        if any(value is None for value in indexer_topk):
            raise RuntimeError("Every training sample must contain rollout_indexer_topk when replay is enabled")
        widths = set()
        for sample, value in zip(samples, indexer_topk, strict=False):
            if not isinstance(value, np.ndarray):
                raise TypeError(f"rollout_indexer_topk must be a numpy array, got {type(value)}")
            if value.ndim != 2 or value.shape[0] != len(sample.tokens) - 1:
                raise RuntimeError(
                    "rollout_indexer_topk must be a 2-D array with one row per input token except the last, "
                    f"got replay={value.shape}, tokens={len(sample.tokens)}"
                )
            if value.dtype != np.int32:
                raise RuntimeError(f"rollout_indexer_topk must use int32, got {value.dtype}")
            widths.add(value.shape[1])
        if len(widths) != 1:
            raise RuntimeError(f"Inconsistent rollout_indexer_topk widths in one batch: {sorted(widths)}")
        train_data["rollout_indexer_topk"] = indexer_topk

    if samples[0].train_metadata is not None:
        train_data["metadata"] = [sample.train_metadata for sample in samples]

    if args.multimodal_keys is not None:
        train_data["multimodal_train_inputs"] = [sample.multimodal_train_inputs for sample in samples]

    if args.use_opd:
        from relax.engine.rollout.on_policy_distillation import produce_opd_transfer_data

        produce_opd_transfer_data(args, samples, train_data)

    if "sample_export_ids" in observation_fields:
        train_data["sample_export_ids"] = [sample.sample_export_id for sample in samples]
    if "agentic_group_ids" in observation_fields:
        train_data["agentic_group_ids"] = encode_group_ids([sample.agentic_group_id or "" for sample in samples])

    total_lengths = [len(t) for t in train_data["tokens"]]
    train_data["total_lengths"] = total_lengths
    _validate_turbo_rollout_payload(args, train_data)
    if args.debug_train_only:
        return train_data
    rollout_batch = dict_to_tensordict(train_data, len(total_lengths))
    return rollout_batch


def build_rollout_custom_meta(rollout_batch: Any) -> list[dict[str, int]]:
    return [
        {"total_lengths": int(total_length), "sample_index": int(sample_index)}
        for total_length, sample_index in zip(
            rollout_batch["total_lengths"], rollout_batch["sample_indices"], strict=True
        )
    ]


def post_process_rewards(args: Any, samples: list[Sample] | list[list[Sample]]):
    """Return post-processed rewards consumed by training.

    Returns:
        List[float | List[float]]
    """
    # NOTE(wulumeng): Keep this single-return contract. This function previously returned
    # (raw_rewards, post_processed_rewards); it now intentionally returns only
    # post_processed_rewards.
    if args.custom_reward_post_process_path is not None:
        custom_reward_post_process_func = load_function(args.custom_reward_post_process_path)
        return custom_reward_post_process_func(args, samples)

    if args.agentic_custom_advantage_path is not None:
        return [sample.custom_advantage for sample in samples]

    raw_rewards = [sample.get_reward_value(args) for sample in samples]

    if not args.rewards_normalization:
        return raw_rewards

    # Which normalization to apply is declared by the algorithm registry rather
    # than by a whitelist of estimator names maintained here.
    spec = get_algorithm(args.advantage_estimator)
    normalizer = REWARD_NORMALIZERS[spec.reward_normalizer]
    if args.advantage_estimator == "grpo" and any(getattr(s, "_multirow_request", False) for s in samples):
        # A native generator can export several training rows for one request.
        first_rows = {}
        row_slots = []
        for i, sample in enumerate(samples):
            key = (sample.group_index, sample.index) if getattr(sample, "_multirow_request", False) else i
            slot, first = first_rows.setdefault(key, (len(first_rows), i))
            if first != i and raw_rewards[i] != raw_rewards[first]:
                raise ValueError(
                    f"Reward group {sample.group_index}, request {sample.index} exported rows with different rewards. "
                    "Use --custom-reward-post-process-path to define how per-row rewards should be normalized."
                )
            row_slots.append(slot)
        representatives = [i for _, i in first_rows.values()]
        normalized = normalizer(args, [samples[i] for i in representatives], [raw_rewards[i] for i in representatives])
        return [normalized[slot] for slot in row_slots]
    return normalizer(args, samples, raw_rewards)


def dict_to_tensordict(
    data: Dict[str, List],
    batch_size: Union[int, torch.Size, None] = None,
    device: Optional[torch.device] = None,
) -> TensorDict:
    """Convert a nested-list / tensor-list dictionary to a TensorDict.

    Args:
        data: Mapping of keys to nested lists (supports depth 1 or 2) or
            lists of per-sample tensors.
        batch_size: Optional batch size. If None, caller may set an appropriate
            batch size (TensorDict accepts None or an int/torch.Size).
        device: Optional target torch.device for created tensors.

    Returns:
        A TensorDict built from the input nested lists.
    """
    if not data:
        return TensorDict({}, batch_size=0 if batch_size is None else batch_size, device=device)

    def _nesting_depth(x):
        if isinstance(x, list):
            return 1 + (_nesting_depth(x[0]) if x else 0)
        return 0

    def _scalar_dtype(sample) -> Optional[torch.dtype]:
        """Return an explicit dtype only for bool/float; None lets torch.tensor
        infer."""
        if isinstance(sample, bool):
            return torch.bool
        if isinstance(sample, float):
            return torch.float32
        # int or mixed int/float: let torch.tensor auto-promote (C++ level, zero overhead)
        return None

    def _to_tensor_1d(lst):
        dtype = _scalar_dtype(lst[0])
        return torch.tensor(lst, dtype=dtype, device=device)

    def _to_tensor_2d(lst):
        # Empty responses still need the same dtype as nonempty rows.
        first_row = next((seq for seq in lst if seq), [])
        dtype = _scalar_dtype(first_row[0]) if first_row else None
        tensors = [torch.tensor(seq, dtype=dtype, device=device) for seq in lst]
        if dtype is None and first_row and any(not seq for seq in lst):
            row_dtype = next(t.dtype for t in tensors if t.numel())
            tensors = [t if t.numel() else t.to(row_dtype) for t in tensors]
        return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)

    def _to_nested_tensor_from_tensor_list(lst):
        if not all(isinstance(item, torch.Tensor) for item in lst):
            raise TypeError("Mixed tensor and non-tensor values are not supported")
        tensors = [tensor.to(device=device) for tensor in lst] if device is not None else lst
        return torch.nested.as_nested_tensor(tensors, layout=torch.jagged)

    result = {}

    for key, value in data.items():
        if not isinstance(value, list):
            raise TypeError(f"Value for key '{key}' must be a list, got {type(value)}")
        if key == "classification_labels":
            depth = _nesting_depth(value)
            if depth == 1:
                result[key] = torch.tensor(value, dtype=torch.long, device=device)
            elif depth == 2:
                result[key] = torch.tensor(value, dtype=torch.float32, device=device)
            else:
                raise ValueError(
                    "classification_labels must be scalar class ids or fixed-width multi-hot vectors; "
                    f"got nesting depth {depth}"
                )
            continue
        if replay_data_manager.handles(key):
            result[key] = replay_data_manager.pack(key, value)
            continue
        if key == "agentic_group_ids":
            result[key] = group_ids_to_tensor(value, device=device)
            continue
        if key == "rollout_indexer_topk":
            # Normalize each replay payload to 2-D (seq_i, flattened replay width)
            # so NestedTensor jagged layout can handle variable seq_len efficiently.
            # This avoids NonTensorStack wrapping which forces slow pickle serialization
            # during dist.broadcast_object_list (~377 MB pickle -> ~14s overhead).
            tensors = [
                torch.from_numpy(np.ascontiguousarray(arr.reshape(arr.shape[0], -1))).to(torch.int32) for arr in value
            ]
            result[key] = torch.nested.as_nested_tensor(tensors, layout=torch.jagged)
            continue

        if key == "trajectory_refs":
            # Serialized Ray ObjectRefs are padded to a fixed width per batch.
            # Keep them as dense uint8 so TransferQueue and the rank-0 broadcast
            # do not pay NestedTensor metadata/serialization overhead.
            result[key] = torch.tensor(value, dtype=torch.uint8, device=device)
            continue

        if value and isinstance(value[0], torch.Tensor):
            result[key] = _to_nested_tensor_from_tensor_list(value)
            continue

        depth = _nesting_depth(value)
        if not value:
            tensor = torch.empty(0)
        elif depth == 1:
            if key in MULTIMODAL_PAYLOAD_FIELDS:
                # Per-sample dicts (or image-ref descriptors) must stay Python
                # objects; tensorizing them would lose the nested structure.
                tensor = value
            else:
                tensor = _to_tensor_1d(
                    value,
                )
        elif depth == 2:
            tensor = _to_tensor_2d(
                value,
            )
        else:
            raise ValueError(f"Unsupported nesting depth {depth} for key '{key}'. Max supported: 2.")

        result[key] = tensor

    return TensorDict(result, batch_size=batch_size, device=device)


def _resolve_to_ip(addr: str) -> str:
    """Resolve *addr* to an IPv4/IPv6 address string.

    If *addr* is already a valid IP literal, return it unchanged. Otherwise,
    treat it as a hostname and resolve it via DNS. Falls back to
    ``"127.0.0.1"`` if resolution fails.
    """
    import ipaddress as _ipaddress

    # Fast path: addr is already an IP literal
    try:
        _ipaddress.ip_address(addr)
        return addr
    except ValueError:
        pass

    # addr is a hostname — resolve it
    try:
        return socket.gethostbyname(addr)
    except socket.gaierror:
        logger.warning("Failed to resolve hostname %r to IP; falling back to 127.0.0.1", addr)
        return "127.0.0.1"


def post_process_env(args, env):
    """Set and return environment variables required for rollout workers.

    Populates common env keys used by the rollout processes.
    """
    cur_dir = Path(__file__).resolve().parent
    repo_dir = cur_dir.parent.parent

    if "env_vars" not in env or not isinstance(env["env_vars"], dict):
        env["env_vars"] = {}

    from relax.utils import tracing

    env["env_vars"].update(tracing.get_runtime_envs())

    # Dynamic-batch streaming ends via the producer's is_last signal, not a
    # pre-allocated partition, so pre-allocate the minimum (1) and let it grow.
    # The non-dynamic path still pre-allocates the exact count for its .all() check.
    if args.fully_async and args.use_dynamic_batch_size:
        env["env_vars"]["TQ_PRE_ALLOC_SAMPLE_NUM"] = str(
            args.rollout_batch_size * args.n_samples_per_prompt
        )  ## * args.max_num_agents
    else:
        batch_size_for_capacity = (
            args.over_sampling_batch_size
            if args.partial_rollout and args.use_dynamic_global_batch_size
            else args.rollout_batch_size
        )
        from relax.engine.sft.runtime import sft_tq_num_shards

        samples_per_partition = batch_size_for_capacity * args.n_samples_per_prompt
        sft_shards = sft_tq_num_shards(args, runtime_env=env["env_vars"])
        if sft_shards > 1:
            # The SFT producer slices the training batch, not the rollout batch.
            samples_per_partition = max(1, args.global_batch_size // sft_shards)
        env["env_vars"]["TQ_PRE_ALLOC_SAMPLE_NUM"] = str(samples_per_partition)
    env["env_vars"]["TQ_ZERO_COPY_SERIALIZATION"] = "true"
    env["env_vars"]["SLIME_HOST_IP"] = _resolve_to_ip(Envs.MASTER_ADDR)

    if Envs.RAY_DEBUG == "1":
        env["env_vars"]["RAY_DEBUG_POST_MORTEM"] = "1"
        env["env_vars"]["RAY_DEBUG"] = "1"

    # Propagate PYTHONPATH to Ray workers so external packages (e.g. Megatron-LM)
    # are available in Serve replicas and remote actors.
    python_paths = [str(repo_dir)]
    if pp := os.environ.get("PYTHONPATH"):
        python_paths += pp.split(":")
    if pp := env["env_vars"].get("PYTHONPATH"):
        python_paths += pp.split(":")

    # deduplicate with order
    python_paths = list(dict.fromkeys(python_paths))

    env["env_vars"]["PYTHONPATH"] = ":".join(python_paths)

    for name, value in propagated_env_vars().items():
        env["env_vars"].setdefault(name, value)

    # Serve replicas are created before the engine/train worker envs. Carry
    # the replay mode and store identity across this first process boundary.
    from relax.distributed.replay_manager import reference_environment

    for name, value in reference_environment().items():
        if Envs.RELAX_REPLAY_REFERENCES and rollout_kinds(args):
            env["env_vars"][name] = value
        else:
            env["env_vars"].setdefault(name, value)

    # Generic env-var passthrough for overlay packages. Comma-separated list
    # of env-var names the driver wants forwarded to every Ray actor. Each
    # name is copied from the driver's os.environ; missing names are
    # silently skipped.
    propagate_list = Envs.RELAX_PROPAGATE_ENV_VARS
    for var in propagate_list.split(","):
        var = var.strip()
        if not var or var in env["env_vars"]:
            continue
        val = os.environ.get(var)
        if val is not None:
            env["env_vars"][var] = val

    logger.info("Ray runtime env variable names: %s", sorted(env["env_vars"]))

    # Last point where both env sources are merged and still on the driver:
    # reject unparseable declared variables here, where a single traceback is
    # readable, rather than letting every worker fail independently later. Also
    # warns about unregistered RELAX_*/SLIME_* names, which have no effect.
    validate_env(env["env_vars"])

    return env


def merge_dict_list(dict_list):
    """Merge a list of (dict, something) pairs into a single dict of lists.

    Each input item is expected to be a (dict, <unused>) tuple. For each key,
    values that are list/tuple are extended, otherwise appended.

    Args:
        dict_list: Iterable of (dict, any) pairs.

    Returns:
        A dict mapping keys to lists of aggregated values.
    """
    merged: Dict[str, List[Any]] = {}
    for d, _ in dict_list:
        for key, value in d.items():
            # ensure target key maps to a list
            if key not in merged:
                merged[key] = []
            # extend if iterable (list/tuple) and not a string/bytes, else append
            if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
                merged[key].extend(value)
            else:
                merged[key].append(value)
    return merged


def get_debug_data(
    args, rollout_id: int, batch_size, dp_rank: int, *, rl_packing=None, dp_size=None
) -> Dict[str, Any]:
    """Fetch debug data for a given rollout_id from the data system.

    Parameters:
        rollout_id: The rollout ID for which to fetch debug data.
    Returns:
        A dictionary containing the debug data for the specified rollout ID.
    """
    from relax.utils.training.train_dump_utils import load_debug_rollout_samples

    data = load_debug_rollout_samples(args.load_debug_rollout_data.format(rollout_id=rollout_id), args)
    if (ratio := args.load_debug_rollout_data_subsample) is not None:
        original_num_rows = len(data)
        if (
            args.custom_reward_post_process_path is None
            and get_algorithm(args.advantage_estimator).requires_complete_reward_groups
            and args.rewards_normalization
        ):
            group_ids = list(dict.fromkeys(sample.group_index for sample in data))
            if None in group_ids:
                raise ValueError("Sample.group_index is required for group-aware debug subsampling.")
            subsample_group_count = min(max(int(len(group_ids) * ratio), 1), len(group_ids))
            front_group_count = subsample_group_count // 2
            selected_group_ids = set(group_ids[:front_group_count])
            selected_group_ids.update(group_ids[-(subsample_group_count - front_group_count) :])
            data = [sample for sample in data if sample.group_index in selected_group_ids]
        else:
            rough_subsample_num_rows = int(original_num_rows * ratio)
            data = data[: rough_subsample_num_rows // 2] + data[-rough_subsample_num_rows // 2 :]
        logger.info(
            f"Subsample loaded debug rollout data using {ratio=} and change num rows {original_num_rows} -> {len(data)}"
        )
    rows_by_sample_index: dict[int, list[Sample]] = {}
    for sample in data:
        rows_by_sample_index.setdefault(sample.index, []).append(sample)
    sample_indices = list(rows_by_sample_index)
    if rl_packing is not None:
        from relax.utils.data.packed_length_rounds import PLAN_KEY, packed_assignments

        # Preserve the original debug shards for reward conversion. Reorder complete
        # rows only after rewards and per-identity weights have been computed.
        shards = []
        locations = []
        lengths = {}
        for rank in range(dp_size):
            identities = sample_indices[rank * batch_size : (rank + 1) * batch_size]
            rows = [row for identity in identities for row in rows_by_sample_index[identity]]
            if rows:
                shard = convert_samples_to_train_data(args, rows)
                for j, length in enumerate(shard["total_lengths"]):
                    lengths[len(locations)] = int(length)
                    locations.append((len(shards), j))
                shards.append(shard)
        assignments, updates = packed_assignments(
            lengths, dp_size=dp_size, identity_count=batch_size * dp_size, **rl_packing, greedy=True, sort_rounds=True
        )
        ids = assignments[dp_rank]
        columns = set().union(*(shard.keys() for shard in shards))
        result = {key: [] for key in columns}
        for i in ids:
            source, j = locations[i]
            for key in columns:
                column = shards[source].get(key)
                result[key].append(None if column is None else column[j])
        result[PLAN_KEY] = [{"ids": ids, "metadata": [updates[i] for i in ids]}]
        return result

    selected_sample_indices = sample_indices[dp_rank * batch_size : (dp_rank + 1) * batch_size]
    selected_rows = [
        sample for sample_index in selected_sample_indices for sample in rows_by_sample_index[sample_index]
    ]
    return convert_samples_to_train_data(args, selected_rows)


async def put_rollout_batch(
    args: Namespace,
    client: Any,
    partition: str,
    samples: list[Sample],
    batch: TensorDict | None = None,
    is_last: bool = False,
    on_put_started: Callable[[], None] | None = None,
) -> None:
    """Attach replay holds before sending samples and sampler metadata to
    TQ."""
    if batch is None:
        if replay_data_manager.uses_references and getattr(args, "use_rollout_sampling_replay", False):
            producer = replay_data_manager.register_producer({"sampling"})
            from relax.utils.async_utils import finish_before_cancellation

            await finish_before_cancellation(
                asyncio.to_thread(producer.publish_sampling_batch, samples), "publish-sampling"
            )
        batch = convert_samples_to_train_data(args, samples)
    custom_meta = build_rollout_custom_meta(batch)
    if args.save_debug_rollout_data and replay_data_manager.uses_references:
        from relax.distributed.replay_manager.consumer import read_debug_routes

        # Actor may retire the partition as soon as the write becomes visible.
        for sample in samples:
            if "moe" in (sample.rollout_replay_refs or {}):
                sample.rollout_routed_experts = read_debug_routes(sample.tokens, sample.rollout_replay_refs["moe"])

    async def write() -> None:
        if on_put_started is not None:
            on_put_started()
        await client.async_put(data=batch, partition_id=partition, custom_meta=custom_meta, is_last=is_last)

    if replay_data_manager.uses_references:
        from transfer_queue.client import AsyncTransferQueueClient

        # The native client rejects this before any controller or storage RPC.
        if isinstance(client, AsyncTransferQueueClient) and getattr(client, "storage_manager", None) is None:
            raise RuntimeError("TransferQueue storage manager is not initialized")
        await replay_data_manager.region(partition).put(samples, write)
    else:
        await write()


@trace_transfer(samples_arg="batch_samples", partition_arg="rollout_id")
async def transfer_batch_to_data_system(
    args: Namespace,
    batch_samples: List,
    batch_count: int,
    rollout_id: int,
    data_system_client: Any,
    is_last: bool = False,
) -> None:
    """Helper function to transfer a batch of samples to the data system
    client.

    Args:
        batch_samples: List of sample groups
        batch_count: Batch sequence number
        rollout_id: Rollout identifier
        data_system_client: Client for async data transfer
        is_last: Mark this as the final batch of the partition train_{rollout_id}
            so the data system can detect streaming end-of-stream without a preset
            global batch size. See the is_last bookkeeping in generate_rollout.
    """
    try:
        # Guard against empty batch_samples
        if not batch_samples:
            logger.warning(
                f"transfer_batch_to_data_system called with empty batch_samples for rollout_id={rollout_id}, batch_count={batch_count}"
            )
            return
        batch_samples = sorted(
            batch_samples, key=lambda group: group[0][0].index if isinstance(group[0], list) else group[0].index
        )
        # Flatten nested groups of samples into a single list
        while isinstance(batch_samples[0], list):
            batch_samples = sum(batch_samples, [])
        global CURRENT_ROLLOUT_BATCH
        CURRENT_ROLLOUT_BATCH.extend(batch_samples)
        handoff = PendingSampleWrite(replay_data_manager, batch_samples)
        try:
            await put_rollout_batch(
                args,
                data_system_client,
                f"train_{rollout_id}",
                batch_samples,
                is_last=is_last,
                on_put_started=handoff.mark_started,
            )
        except BaseException as error:
            await handoff.discard_if_unsent(error, native=True)
            raise
        logger.info(f"Batch {batch_count} transferred successfully for rollout_id: {rollout_id}")
    except Exception as e:
        logger.error(f"Error transferring batch {batch_count}: {e}")
        raise


def process_args(args: Namespace, role: str) -> None:
    """Process args for reference actor and actor fwd."""
    # Adjust max tokens per GPU for reference actor and actor fwd
    if args.ref_actor_config is not None:
        for key in args.ref_actor_config:
            setattr(args, key, args.ref_actor_config[key])
    args.max_tokens_per_gpu = args.log_probs_max_tokens_per_gpu
    args.only_load_weight = True
    if role == "reference":
        args.load = args.ref_load
    if role == "actor_fwd":
        args.load = args.ref_load


def get_serve_url(route_prefix: str = "") -> str:
    """Return an accessible HTTP URL for the current Ray Serve deployment.

    Notes:
        - Call after `serve.run()` from a client that can reach the Ray
          cluster (typically the head node).
        - Returns a URL like: http://<head-node-ip>:<http-port><route_prefix>

    Args:
        route_prefix: Optional route prefix to append to the base URL.
    """
    # 1. Determine head node IP. Prefer Ray cluster state; fall back to
    #    local hostname resolution for client-on-head scenarios.
    try:
        # ray.nodes() returns info for all nodes. Ray 2.x auto-registers
        # "node:__internal_head__" on the head node; some legacy setups also
        # mark it with a custom "head" resource. Accept either.
        for node in ray.nodes():
            if not node["Alive"]:
                continue
            resources = node.get("Resources", {})
            if "node:__internal_head__" in resources or resources.get("head"):
                head_ip = node["NodeManagerAddress"]
                break
        else:
            # If no head marker, fall back to the first alive node
            head_ip = ray.nodes()[0]["NodeManagerAddress"]
    except Exception:
        # Fallback: resolve local hostname (works when client runs on head)
        head_ip = socket.gethostbyname(socket.gethostname())

    # 2. 格式化 route_prefix
    if route_prefix and not route_prefix.startswith("/"):
        route_prefix = "/" + route_prefix

    serve_url = f"http://{head_ip}:{8000}{route_prefix}"
    logger.info("Serve URL: %s", serve_url)
    return serve_url


def checkpoint_resume_step(path: str, ckpt_step: Optional[int] = None) -> int:
    """Return the next rollout ID from the committed native checkpoint
    tracker."""
    root = Path(path)
    tracker = (root / "latest_checkpointed_iteration.txt").read_text().strip()
    if not tracker.isdecimal():
        raise ValueError(f"Resuming training requires a numeric checkpoint tracker: {root}")
    iteration = ckpt_step if ckpt_step is not None and ckpt_step > 0 else int(tracker)
    if not (root / f"iter_{iteration:07d}").is_dir():
        raise ValueError(f"Committed checkpoint directory is missing: {root}/iter_{iteration:07d}")
    return iteration + 1


def recovery_load_path(args: Namespace) -> Optional[str]:
    """Determine the checkpoint path to load for recovery, if applicable."""
    load_path = None
    if args.save is not None:
        if os.path.exists(os.path.join(args.save, "latest_checkpointed_iteration.txt")):
            load_path = args.save
        if args.train_backend == "fsdp_turbo":
            from relax.backends.fsdp_turbo.checkpoint_metadata import find_latest_complete_checkpoint

            if load_path is None and find_latest_complete_checkpoint(args.save) is not None:
                load_path = args.save
    if load_path is not None:
        args.no_load_optim = args.no_save_optim
        if args.train_backend == "fsdp_turbo":
            from relax.backends.fsdp_turbo.checkpoint_metadata import checkpoint_recovery_load_policy

            args._turbo_recovery_load_path, args.no_load_optim = checkpoint_recovery_load_policy(args, load_path)
        args.no_load_rng = args.no_save_rng
        args.finetune = False
        # A save may finish before teardown; use the backend's actual loaded step.
        args.start_rollout_id = None
        args._start_rollout_id_explicit = False
        args.load = load_path


def compute_dp_size(config) -> int:
    """Compute data-parallel size from config for the actor role.

    For Megatron backend: dp_size = total_actor_gpus / (tp * pp * cp)
    """
    _, actor_total_gpus = config.resource.get("actor", (1, 1))
    tp = getattr(config, "tensor_model_parallel_size", 1)
    pp = getattr(config, "pipeline_model_parallel_size", 1)
    cp = getattr(config, "context_parallel_size", 1)
    dp_size = actor_total_gpus // (tp * pp * cp)
    if dp_size <= 0:
        raise ValueError(
            f"Computed dp_size={dp_size} is invalid. actor_total_gpus={actor_total_gpus}, tp={tp}, pp={pp}, cp={cp}"
        )
    return dp_size


def get_ray_accelerator_kwargs(num_accelerator: int | float) -> Dict:
    accelerator_kwargs = {}
    accelerator_name = get_ray_accelerator_name()
    if accelerator_name == "GPU":
        accelerator_kwargs["num_gpus"] = num_accelerator
    else:
        accelerator_kwargs["resources"] = {"NPU": num_accelerator}
    return accelerator_kwargs
