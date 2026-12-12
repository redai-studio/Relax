# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission checks and factory for Megatron BF16 sharded delta weight sync."""

from __future__ import annotations

from copy import copy
from typing import Any

from relax.distributed.delta_weight_sync.config import DeltaSyncConfig
from relax.distributed.delta_weight_sync.driver import ShardDeltaExporter
from relax.utils.logging_utils import get_logger

from .source import BridgeShardSource


logger = get_logger(__name__)


def delta_sync_config(args: Any, quantization_config: Any) -> DeltaSyncConfig | None:
    """Return validated ``DeltaSyncConfig`` when eligible, else ``None`` for
    native FULL."""
    raw_cfg = getattr(args, "memory_weight_sync_config", None)
    if (
        not raw_cfg
        or not getattr(args, "fully_async", False)
        or getattr(args, "hybrid", False)
        or getattr(args, "use_megatron_fsdp", False)
        or not getattr(args, "bf16", False)
        or getattr(args, "sglang_dtype", None) not in (None, "auto", "bfloat16", "bf16")
    ):
        return None
    config = DeltaSyncConfig.load(raw_cfg)
    if getattr(args, "megatron_to_hf_mode", "bridge") != "bridge":
        logger.info("Delta weight sync requires --megatron-to-hf-mode bridge; retaining native FULL")
        return None
    if quantization_config:
        logger.info("Quantized checkpoint/inference retains native FULL weight sync")
        return None
    incompatible = bool(
        getattr(args, "use_lora", False)
        or getattr(args, "lora_rank", 0)
        or getattr(args, "sglang_speculative_algorithm", None)
        or getattr(args, "mtp_num_layers", 0)
        or getattr(args, "rollout_external", False)
        or getattr(args, "sglang_pp_size", 1) != 1
        or getattr(args, "sglang_dp_size", 1) != 1
    )
    if incompatible:
        logger.info("Delta weight sync retains native FULL for LoRA/MTP/speculative/external/inference-PP-or-DP")
        return None
    if getattr(args, "sglang_config", None):
        from relax.distributed.ray.rollout import _resolve_sglang_config

        if len(_resolve_sglang_config(args).models) > 1:
            logger.info("Multi-model sglang_config retains native FULL weight sync")
            return None
    return config


def create_delta_exporter(
    args: Any,
    model: Any,
    *,
    model_name: str,
    quantization_config: Any,
    param_filter: Any,
) -> ShardDeltaExporter | None:
    config = delta_sync_config(args, quantization_config)
    if config is None:
        return None
    snapshot_budget = config.host_budget_bytes - (16 << 20)
    if snapshot_budget <= 0:
        raise ValueError("Delta host_budget_bytes must exceed 16 MiB control reserve")

    from ..hf_weight_iterator_base import HfWeightIteratorBase

    iter_args = copy(args)
    iter_args.update_weight_buffer_size = min(iter_args.update_weight_buffer_size, config.bucket_bytes)
    iterator = HfWeightIteratorBase.create(
        iter_args, model, model_name=model_name, quantization_config=quantization_config
    )
    return ShardDeltaExporter(
        BridgeShardSource(iterator, param_filter=param_filter),
        snapshot_budget_bytes=snapshot_budget,
        config=config,
    )
