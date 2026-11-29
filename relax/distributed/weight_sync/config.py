# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Opt-in verl sharded delta settings; execution lifecycle belongs to
Actor/DCS."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path


RETAINED_DIRECTORY_BYTES = 16 << 20


def checkpoint_native_layout(checkpoint, receiver_config: dict | None) -> str | None:
    """Match the selected receiver format to the native asset's architecture
    and format."""
    if not checkpoint or not receiver_config:
        return None
    path = Path(checkpoint) / "config.json"
    if not path.is_file():
        return None
    from relax.utils.quant_cast import (
        _get_checkpoint_quantization_config,
        _normalize_quantization_format,
        augment_compressed_tensors_ignore,
    )

    model = json.loads(path.read_bytes())
    source = _get_checkpoint_quantization_config(model) or {}
    if _normalize_quantization_format(receiver_config) != _normalize_quantization_format(source):
        if _normalize_quantization_format(receiver_config) != _normalize_quantization_format(
            augment_compressed_tensors_ignore(source, checkpoint)
        ):
            return None
    architectures = model.get("architectures", [])
    if "DeepseekV4ForCausalLM" in architectures and all(
        cfg.get("quant_method") == "fp8"
        and cfg.get("activation_scheme") == "dynamic"
        and cfg.get("fmt") == "e4m3"
        and cfg.get("weight_block_size") == [128, 128]
        and cfg.get("scale_fmt") == "ue8m0"
        for cfg in (receiver_config, source)
    ):
        return "deepseek_v4_fp8"
    if "KimiK3ForConditionalGeneration" in architectures and all(
        cfg.get("quant_method") == "compressed-tensors" and cfg.get("format") == "mxfp4-pack-quantized"
        for cfg in (receiver_config, source)
    ):
        return "kimi_k3_mxfp4"
    return None


def supports_multinode_tp(layout: Mapping) -> bool:
    """Eligible native target mesh for a distributed, broadcast-only
    receiver."""
    tp, nodes = layout.get("tp_size"), layout.get("nnodes")
    return (
        type(nodes) is int
        and nodes > 1
        and type(tp) is int
        and tp >= nodes
        and tp % nodes == 0
        and layout.get("pp_size") == 1
        and layout.get("dp_size") == 1
        and not layout.get("speculative_algorithm")
    )


def supports_delta_layout(layout: Mapping, gpu_count: int) -> bool:
    """An ordinary single-node stream addresses one physical worker per TP/PP
    coordinate."""
    tp = layout.get("tp_size")
    pp = layout.get("pp_size")
    return (
        layout.get("nnodes") == 1
        and (
            layout.get("dp_size") == 1
            or (
                layout.get("enable_dp_attention") is True
                and layout.get("native_delta_layout") == "deepseek_v4_fp8"
                and pp == 1
                and layout.get("dp_size") == tp
            )
        )
        and not layout.get("speculative_algorithm")
        and type(tp) is int
        and tp > 0
        and type(pp) is int
        and pp > 0
        and tp * pp == gpu_count
    )


@dataclass(frozen=True)
class DeltaSyncConfig:
    stream: str
    bucket_bytes: int = 512 << 20
    gpu_budget_bytes: int = 16 << 30
    host_budget_bytes: int = 8 << 30
    receiver_gpu_budget_bytes: int = 12 << 30
    staging_budget_bytes: int = 512 << 20
    sync_timeout_s: int = 120
    anchor_interval: int = 0
    full_only: bool = False
    transport: str = "tcp"
    sender_pipeline: bool = False
    receive_overlap: bool = False
    verify_every: int = 0
    direct_expert_delta: bool = True
    # Combine encoded NCCL socket frames on ordinary deltas when source memory permits.
    coalesce_delta_frames: bool = True

    @classmethod
    def load(cls, path: str | Path) -> DeltaSyncConfig:
        def unique(pairs: list[tuple]) -> dict:
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate delta configuration key: {key}")
                result[key] = value
            return result

        raw = Path(path).read_bytes()
        if len(raw) > 65536:
            raise ValueError("Delta configuration exceeds its bounded control size")
        value = json.loads(raw, object_pairs_hook=unique)
        if isinstance(value, dict) and value.get("target_shard_delta") is False:
            del value["target_shard_delta"]
            value.setdefault("direct_expert_delta", False)
        if not isinstance(value, dict) or set(value) - {field.name for field in fields(cls)}:
            raise ValueError("Unknown delta settings; model layout selection is owned by the existing converter")
        config = cls(**value)
        if not isinstance(config.stream, str) or not 0 < len(config.stream) <= 256:
            raise ValueError("Delta configuration requires a bounded nonempty stream identity")
        for name in (
            "bucket_bytes",
            "gpu_budget_bytes",
            "host_budget_bytes",
            "receiver_gpu_budget_bytes",
            "staging_budget_bytes",
            "sync_timeout_s",
        ):
            if type(getattr(config, name)) is not int or getattr(config, name) <= 0:
                raise ValueError(f"Delta setting {name} must be a positive integer")
        for name in ("anchor_interval", "verify_every"):
            if type(getattr(config, name)) is not int or getattr(config, name) < 0:
                raise ValueError(f"Delta setting {name} must be a nonnegative integer")
        if config.staging_budget_bytes > config.receiver_gpu_budget_bytes:
            raise ValueError("Delta staging_budget_bytes exceeds receiver_gpu_budget_bytes")
        if (
            type(config.full_only) is not bool
            or type(config.sender_pipeline) is not bool
            or type(config.receive_overlap) is not bool
            or type(config.direct_expert_delta) is not bool
            or type(config.coalesce_delta_frames) is not bool
            or config.transport not in ("tcp", "nccl", "nccl_socket")
        ):
            raise ValueError("Delta mode flags must be boolean and transport must be tcp, nccl or nccl_socket")
        return config
