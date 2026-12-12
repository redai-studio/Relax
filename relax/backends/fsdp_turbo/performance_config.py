# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in AdamW execution options; model fusion adapters are independent."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerformanceConfig:
    adamw_fused: bool = False
    use_packing: bool = False
    sft_length_sorted_rounds: bool = False
    sft_greedy_packing: bool = False

    @property
    def uses_global_sft_plan(self) -> bool:
        return self.sft_length_sorted_rounds or self.sft_greedy_packing

    @classmethod
    def from_dict(cls, payload):
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise ValueError("relax_performance must be a mapping")
        unknown = set(payload) - {"adamw_fused", "use_packing", "sft_length_sorted_rounds", "sft_greedy_packing"}
        if unknown:
            raise ValueError(f"Unknown relax_performance options: {sorted(unknown)}")
        options = cls(**payload)
        if type(options.adamw_fused) is not bool:
            raise ValueError("adamw_fused must be a boolean")
        if type(options.use_packing) is not bool:
            raise ValueError("use_packing must be a boolean")
        for name in ("sft_length_sorted_rounds", "sft_greedy_packing"):
            if type(getattr(options, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if options.sft_greedy_packing and not options.use_packing:
            raise ValueError("sft_greedy_packing requires use_packing")
        return options


def optimizer_options(config):
    options = config.relax_performance
    if not options.adamw_fused:
        return {}
    if config.optimizer.optimizer_type.lower() != "adamw":
        raise ValueError("relax_performance optimizer options require AdamW")
    # Torch 2.10 supports fused AdamW on CPU as well as accelerator devices.
    # Keep this opt-in: the old Torch 2.9 NPU environment is not validated.
    return {"fused": True}
