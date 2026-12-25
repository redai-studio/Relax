# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admission checks and factory for Megatron BF16 sharded delta weight sync."""

from __future__ import annotations

from copy import copy
from types import SimpleNamespace
from typing import Any

from relax.distributed.delta_weight_sync.config import DeltaSyncConfig, delta_sync_static_eligible
from relax.distributed.delta_weight_sync.driver import ShardDeltaExporter
from relax.utils.logging_utils import get_logger

from .source import BridgeShardSource


logger = get_logger(__name__)


def _active_engine_groups(args: Any, resolved_cfg: Any = None) -> tuple[Any, list[Any]]:
    if resolved_cfg is None and getattr(args, "sglang_config", None):
        from relax.distributed.ray.rollout import _resolve_sglang_config

        resolved_cfg = _resolve_sglang_config(args)
    if resolved_cfg is None or not resolved_cfg.models:
        return resolved_cfg, []
    groups = []
    for model_cfg in resolved_cfg.models:
        model_cfg.resolve(args)
        groups.extend(
            g
            for g in getattr(model_cfg, "engine_groups", ())
            if getattr(g, "worker_type", None) != "placeholder" and not getattr(g, "skip_dcs_registration", False)
        )
    return resolved_cfg, groups


def _validate_topology(args: Any, resolved_cfg: Any = None) -> tuple[Any, list[Any]]:
    if (
        not getattr(args, "memory_weight_sync_config", None)
        or not getattr(args, "fully_async", False)
        or getattr(args, "hybrid", False)
        or getattr(args, "use_shard_p2p_weight_sync", False)
    ):
        return resolved_cfg, []
    resolved_cfg, groups = _active_engine_groups(args, resolved_cfg)
    cli_pp = int(getattr(args, "sglang_pp_size", 1) or 1)
    if not groups:
        if cli_pp != 1:
            raise ValueError(
                "Fully-async BF16 delta weight sync and its native distributed fallback do not support "
                "inference pipeline parallelism (sglang_pp_size > 1)"
            )
        return resolved_cfg, []
    for group in groups:
        overrides = getattr(group, "overrides", {}) or {}
        pp_val = int(overrides.get("pp_size", cli_pp) or 1)
        if pp_val != 1:
            raise ValueError(
                "Fully-async BF16 delta weight sync and its native distributed fallback do not support "
                f"inference pipeline parallelism (sglang_config pp_size={pp_val})"
            )
        num_gpus = int(getattr(group, "num_gpus_per_engine", 1) or 1)
        dp_val = int(overrides.get("dp_size", getattr(args, "sglang_dp_size", 1)) or 1)
        raw_tp = overrides["tp_size"] if "tp_size" in overrides else num_gpus // max(1, pp_val)
        if dp_val == 1 and (raw_tp is None or int(raw_tp) != num_gpus):
            raise ValueError(
                "Fully-async BF16 delta weight sync and its native distributed fallback require "
                f"sglang_config engine group tp_size ({raw_tp}) == num_gpus_per_engine ({num_gpus})"
            )
    return resolved_cfg, groups


def validate_fully_async_inference_topology(args: Any, resolved_cfg: Any = None) -> Any:
    """Reject unsupported fully-async inference PP / TP-vs-GPU topologies
    before any Delta or native FULL admission decision."""
    return _validate_topology(args, resolved_cfg)[0]


def delta_sync_config(args: Any, quantization_config: Any) -> DeltaSyncConfig | None:
    """Return validated ``DeltaSyncConfig`` when eligible, else ``None`` for
    native FULL."""
    raw_cfg = getattr(args, "memory_weight_sync_config", None)
    if (
        not raw_cfg
        or not getattr(args, "fully_async", False)
        or getattr(args, "hybrid", False)
        or getattr(args, "use_shard_p2p_weight_sync", False)
    ):
        return None
    resolved_cfg, active_groups = _validate_topology(args)
    if (
        not delta_sync_static_eligible(args)
        or quantization_config
        or (resolved_cfg is not None and len(resolved_cfg.models) > 1)
    ):
        logger.info("Delta weight sync retains native FULL for unsupported runtime/model configuration")
        return None

    config = DeltaSyncConfig.load(raw_cfg)
    check_groups = active_groups or [SimpleNamespace(overrides={}, num_gpus_per_engine=None)]
    cli_pp = int(getattr(args, "sglang_pp_size", 1) or 1)
    for group in check_groups:
        overrides = getattr(group, "overrides", {}) or {}
        if overrides.get("dtype", getattr(args, "sglang_dtype", None)) not in (None, "auto", "bfloat16", "bf16"):
            return None
        if overrides.get("quantization", getattr(args, "sglang_quantization", None)):
            return None
        if overrides.get("speculative_algorithm", getattr(args, "sglang_speculative_algorithm", None)):
            return None
        if any(int(overrides.get(f, getattr(args, f"sglang_{f}", 1)) or 1) != 1 for f in ("dp_size", "attn_dp_size")):
            logger.info("Delta weight sync retains native FULL when inference dp_size/attn_dp_size > 1")
            return None
        if group.num_gpus_per_engine is not None:
            num_gpus = int(group.num_gpus_per_engine or 1)
            eff_pp = int(overrides.get("pp_size", cli_pp) or 1)
            raw_tp = overrides["tp_size"] if "tp_size" in overrides else num_gpus // max(1, eff_pp)
            if raw_tp is None or int(raw_tp) != num_gpus:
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
        logger.warning(
            "Delta host_budget_bytes (%d) does not exceed 16 MiB control reserve; retaining native FULL",
            config.host_budget_bytes,
        )
        return None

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
