# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Configuration for BF16 sharded delta weight synchronization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DeltaSyncConfig:
    """Opt-in delta weight synchronization settings.

    Injected via ``--custom-config-path`` YAML (either as an inline mapping
    under ``memory_weight_sync_config`` or as a path to a JSON config file).
    """

    bucket_bytes: int = 512 << 20
    gpu_budget_bytes: int = 16 << 30
    host_budget_bytes: int = 8 << 30
    receiver_gpu_budget_bytes: int = 12 << 30
    staging_budget_bytes: int = 512 << 20
    sync_timeout_s: int = 120
    anchor_interval: int = 0
    full_only: bool = False
    transport: str = "nccl_socket"
    sender_pipeline: bool = True
    coalesce_delta_frames: bool = True
    verify_every: int = 0
    auto_select: bool = True

    @classmethod
    def load(cls, source: str | Path | Mapping[str, Any]) -> DeltaSyncConfig:
        if isinstance(source, Mapping):
            raw_dict = dict(source)
        else:
            raw = Path(source).read_bytes()
            if len(raw) > 65536:
                raise ValueError("Delta configuration exceeds 64 KiB control limit")

            def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for k, v in pairs:
                    if k in out:
                        raise ValueError(f"Duplicate delta configuration key: {k}")
                    out[k] = v
                return out

            raw_dict = json.loads(raw, object_pairs_hook=_unique)

        allowed = {f.name for f in fields(cls)}
        if not isinstance(raw_dict, dict):
            raise ValueError("Delta configuration must be a mapping")
        unknown = set(raw_dict) - allowed
        if unknown:
            raise ValueError(f"Unknown delta configuration keys: {sorted(unknown)}")

        config = cls(**raw_dict)
        config._validate()
        return config

    def _validate(self) -> None:
        for name in (
            "bucket_bytes",
            "gpu_budget_bytes",
            "host_budget_bytes",
            "receiver_gpu_budget_bytes",
            "staging_budget_bytes",
            "sync_timeout_s",
        ):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(f"Delta setting {name} must be a positive integer")
        for name in ("anchor_interval", "verify_every"):
            val = getattr(self, name)
            if type(val) is not int or val < 0:
                raise ValueError(f"Delta setting {name} must be a nonnegative integer")
        if self.staging_budget_bytes > self.receiver_gpu_budget_bytes:
            raise ValueError("staging_budget_bytes exceeds receiver_gpu_budget_bytes")
        for name in ("full_only", "sender_pipeline", "coalesce_delta_frames", "auto_select"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"Delta setting {name} must be boolean")
        if self.transport not in ("nccl_socket", "nccl", "gloo"):
            raise ValueError(f"Unsupported delta transport: {self.transport!r}")


def delta_sync_static_eligible(args: Any) -> bool:
    """Shared static eligibility gate for BF16 sharded delta weight sync."""
    if not getattr(args, "memory_weight_sync_config", None):
        return False
    from relax.utils import device as device_utils

    return bool(
        getattr(args, "fully_async", False)
        and not getattr(args, "hybrid", False)
        and not getattr(args, "use_shard_p2p_weight_sync", False)
        and not getattr(device_utils, "is_npu_available", False)
        and not getattr(args, "use_megatron_fsdp", False)
        and getattr(args, "bf16", False)
        and getattr(args, "megatron_to_hf_mode", "bridge") == "bridge"
        and not getattr(args, "lora_rank", 0)
        and not getattr(args, "mtp_num_layers", 0)
        and not getattr(args, "rollout_external", False)
    )
