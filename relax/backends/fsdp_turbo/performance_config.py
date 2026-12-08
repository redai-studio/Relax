# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in AdamW execution options; model fusion adapters are independent."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceConfig:
    adamw_fused: bool = False

    @classmethod
    def from_dict(cls, payload):
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise ValueError("relax_performance must be a mapping")
        unknown = set(payload) - {"adamw_fused"}
        if unknown:
            raise ValueError(f"Unknown relax_performance options: {sorted(unknown)}")
        options = cls(**payload)
        if type(options.adamw_fused) is not bool:
            raise ValueError("adamw_fused must be a boolean")
        return options


def optimizer_options(config):
    result = {}
    options = config.relax_performance
    if options.adamw_fused:
        if config.optimizer.optimizer_type.lower() != "adamw":
            raise ValueError("relax_performance optimizer options require AdamW")
        # Torch 2.10 supports fused AdamW on CPU as well as accelerator devices.
        # Keep this opt-in: the old Torch 2.9 NPU environment is not validated.
        result["fused"] = True
    if config.optimizer.optimizer_type == "AdamWSwap":
        state_keys = getattr(config.optimizer, "state_keys", None)
        if state_keys is not None:
            result["state_keys"] = state_keys
    return result
