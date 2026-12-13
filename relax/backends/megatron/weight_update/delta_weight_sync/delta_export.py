# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Megatron admission and iterator construction for delta publication."""

from __future__ import annotations

from copy import copy
from typing import Any

from relax.distributed.delta_weight_sync.config import RETAINED_DIRECTORY_BYTES, DeltaSyncConfig
from relax.distributed.delta_weight_sync.sync import ShardDeltaExporter
from relax.utils.logging_utils import get_logger

from .sharded_source import BridgeShardSource


logger = get_logger(__name__)


def delta_sync_config(args: Any, quantization_config: Any) -> DeltaSyncConfig | None:
    path = getattr(args, "memory_weight_sync_config", None)
    if (
        not path
        or not getattr(args, "fully_async", False)
        or getattr(args, "hybrid", False)
        or getattr(args, "use_megatron_fsdp", False)
        or not getattr(args, "bf16", False)
        or getattr(args, "sglang_dtype", None) not in (None, "auto", "bfloat16", "bf16")
    ):
        return None
    config = DeltaSyncConfig.load(path)
    if getattr(args, "megatron_to_hf_mode", "bridge") != "bridge":
        logger.info("The selected converter uses its native FULL publication")
        return None
    if quantization_config:
        logger.info(
            "Native FULL fallback: unsupported checkpoint/receiver quantization method=%s format=%s",
            quantization_config.get("quant_method"),
            quantization_config.get("format"),
        )
        return None
    engine_size = getattr(args, "rollout_num_gpus_per_engine", 1)
    local_size = getattr(args, "num_gpus_per_node", 8)
    cross_node_broadcast = (
        not getattr(args, "offload_rollout", False)
        and getattr(args, "sglang_pp_size", 1) == 1
        and getattr(args, "sglang_dp_size", 1) == 1
        and config.transport == "nccl_socket"
        and local_size > 0
        and engine_size % local_size == 0
    )
    incompatible = bool(
        getattr(args, "use_lora", False)
        or getattr(args, "lora_rank", 0)
        or getattr(args, "sglang_speculative_algorithm", None)
        or getattr(args, "mtp_num_layers", 0)
        or getattr(args, "rollout_external", False)
        or getattr(args, "sglang_dp_size", 1) != 1
        or (engine_size > local_size and not cross_node_broadcast)
    )
    if incompatible:
        logger.info("Delta export retains original FULL for adapter, draft or external/multinode/inference-DP state")
        return None
    if getattr(args, "sglang_config", None):
        from relax.distributed.ray.rollout import _resolve_sglang_config

        # DCS publishes to all registered models. The delta handle lookup
        # addresses the first model, so keep native DCS for multi-model YAML.
        if len(_resolve_sglang_config(args).models) > 1:
            logger.info("Multi-model DCS publication retains original FULL transport")
            return None
    return config


def create_delta_exporter(
    args: Any, model: Any, *, model_name: str, quantization_config: Any, param_filter: Any
) -> ShardDeltaExporter | None:
    config = delta_sync_config(args, quantization_config)
    if config is None:
        return None
    # Rank zero may hold two pipelined host slots or a CPU tensor and its
    # immutable bytes on the mixed NCCL/TCP fallback.
    # Leave bounded control metadata room as well; do not spend this same host
    # budget in full independently in snapshots and delivery.
    snapshots = config.host_budget_bytes - 2 * config.staging_budget_bytes - (16 << 20)
    if config.receive_overlap:
        snapshots -= RETAINED_DIRECTORY_BYTES
    if snapshots <= 0:
        if config.auto_select:
            logger.info("Auto retains native FULL: no host budget remains for Delta snapshots")
            return None
        raise ValueError("Delta host budget must cover snapshots, TCP staging copies and bounded control metadata")
    from ..hf_weight_iterator_base import HfWeightIteratorBase

    args = copy(args)
    args.update_weight_buffer_size = min(args.update_weight_buffer_size, config.bucket_bytes)
    current = HfWeightIteratorBase.create(args, model, model_name=model_name, quantization_config=quantization_config)
    return ShardDeltaExporter(
        BridgeShardSource(current, param_filter=param_filter),
        snapshot_budget_bytes=snapshots,
        config=config,
        supports_live_shards=(
            getattr(args, "fully_async", False)
            and not getattr(args, "hybrid", False)
            and args.megatron_to_hf_mode == "bridge"
        ),
    )
