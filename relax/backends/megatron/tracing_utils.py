# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Read Megatron topology, training identities and CP-local advantage
statistics for tracing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Callable, Iterator

    from relax.utils.types import RolloutBatch


def process_attributes(rank: int, world_size: int) -> dict[str, str | int]:
    """Read the fixed topology after Megatron model parallel initialization."""
    from megatron.core import mpu

    return {
        "rl.backend.name": "megatron",
        "rl.parallel.global.rank": rank,
        "rl.parallel.global.world_size": world_size,
        "rl.parallel.dp.rank": mpu.get_data_parallel_rank(with_context_parallel=False),
        "rl.parallel.dp.world_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
        "rl.parallel.cp.rank": mpu.get_context_parallel_rank(),
        "rl.parallel.cp.world_size": mpu.get_context_parallel_world_size(),
        "rl.parallel.tp.rank": mpu.get_tensor_model_parallel_rank(),
        "rl.parallel.tp.world_size": mpu.get_tensor_model_parallel_world_size(),
        "rl.parallel.pp.rank": mpu.get_pipeline_model_parallel_rank(),
        "rl.parallel.pp.world_size": mpu.get_pipeline_model_parallel_world_size(),
        "rl.parallel.ep.rank": mpu.get_expert_model_parallel_rank(),
        "rl.parallel.ep.world_size": mpu.get_expert_model_parallel_world_size(),
    }


def sample_identities(batch: Any) -> Iterator[dict[str, str]]:
    """Yield CPU identities on TP0, the last PP stage and CP0, before
    packing."""
    if batch.get("__is_dummy__", False):
        return
    from megatron.core import mpu

    if not (
        mpu.get_tensor_model_parallel_rank() == 0
        and mpu.is_pipeline_last_stage()
        and mpu.get_context_parallel_rank() == 0
    ):
        return
    ids, identity_key = batch.get("sample_export_ids"), "export_id"
    if ids is None:
        ids, identity_key = batch.get("sample_indices"), "sample_index"
    if ids is None:
        return
    for identity in _cpu_list(ids):
        if identity < 0:
            raise ValueError("Missing sample identity in training batch")
        yield {identity_key: str(identity)}


def _cpu_list(value: Any) -> list:
    import torch

    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("RL observation identities must remain on CPU")
        return value.tolist()
    result = []
    for item in value:
        if isinstance(item, torch.Tensor) and item.device.type != "cpu":
            raise ValueError("RL observation identities must remain on CPU")
        result.append(int(item))
    return result


def prepare_advantage_results(
    args: Namespace, rollout_data: RolloutBatch, padded_total_lengths: list[int] | None
) -> tuple[Callable[[], list[dict[str, Any]]], int] | None:
    """Collect CP-local summaries on TP0 of the last PP stage.

    Reduce and copy on the producer stream. The reader only waits for the copy
    and formats CPU values; it never consults live parallel state.
    """
    import torch
    from megatron.core import mpu

    from relax.backends.megatron.cp_utils import slice_log_prob_with_cp

    if mpu.get_tensor_model_parallel_rank() != 0 or not mpu.is_pipeline_last_stage(ignore_virtual=True):
        return None
    if rollout_data.get("__is_dummy__", False) or rollout_data.get("advantages") is None:
        return None
    ids, identity_key = rollout_data.get("sample_export_ids"), "export_id"
    if ids is None:
        ids, identity_key = rollout_data.get("sample_indices"), "sample_index"
    if ids is None:
        return None

    identities, statistics = [], []
    cp = {
        "dynamic_cp_size": rollout_data.get("dynamic_cp_size"),
        "dynamic_cp_rank": rollout_data.get("dynamic_cp_rank"),
    }
    for index, (identity, advantage, mask) in enumerate(
        zip(ids, rollout_data["advantages"], rollout_data["loss_masks"], strict=True)
    ):
        if isinstance(identity, torch.Tensor) and identity.device.type != "cpu":
            raise ValueError("Advantage identities must remain on CPU")
        identity = int(identity)
        if identity < 0:
            raise ValueError("Missing advantage sample identity")
        layout = (
            int(rollout_data["total_lengths"][index]),
            int(rollout_data["response_lengths"][index]),
            args.qkv_format,
            rollout_data["max_seq_lens"][index] if rollout_data.get("max_seq_lens") is not None else None,
            padded_total_lengths[index] if padded_total_lengths is not None else None,
        )
        local_mask = slice_log_prob_with_cp(mask.detach().float(), *layout, **cp)
        advantage = advantage.detach()
        if advantage.numel() == mask.numel() and advantage.numel() != local_mask.numel():
            advantage = slice_log_prob_with_cp(advantage, *layout, **cp)
        mean = local_mask.new_full((), float("nan"))
        if advantage.numel() == local_mask.numel():
            mean = (torch.where(local_mask != 0, advantage, 0.0) * local_mask).sum() / local_mask.sum()
        token_count = (local_mask != 0).sum().float()
        statistics.append(torch.stack((token_count, mean)))
        identities.append(str(identity))
    if not statistics:
        return None
    source = torch.stack(statistics).detach()
    event = None
    if source.is_cuda:
        values = torch.empty_like(source, device="cpu", pin_memory=True)
        values.copy_(source, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(source.device))
    else:
        values = source.clone()

    # Keep both copy buffers alive while the background reader waits for the event.
    def read(_source: torch.Tensor = source) -> list[dict[str, Any]]:
        if event is not None:
            event.synchronize()
        rows = []
        for identity, (count, mean) in zip(identities, values.tolist(), strict=True):
            row = {identity_key: identity, "token_count": int(count)}
            if count and math.isfinite(mean):
                row["mean"] = mean
            rows.append(row)
        return rows

    return read, source.nbytes + values.nbytes
