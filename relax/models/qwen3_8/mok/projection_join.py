# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""FP8 attention projections.

Materialize the contiguous QKV or Q prefix for the next kernel. Combine dY and
E5M2 packing on the way back.
"""

import os
from collections import Counter
from typing import Any

from ..ops.projection_join import install as install_packing


class ProjectionStats:
    def __init__(self, decoder_numbers: tuple[int, ...]) -> None:
        self.decoder_numbers = decoder_numbers
        self.gdn_indices = tuple(i for i, number in enumerate(decoder_numbers) if number % 4 != 0)
        self.attached = Counter()
        self.completed = Counter()
        self.split_gemms = Counter()
        self.mtp_calls = Counter()

    def observe_mtp(self, name: str, layer: Any) -> None:
        """Count TE's actual execution mode, independent of the requested
        recipe."""

        def record(module: Any, inputs: tuple, output: Any) -> None:
            mode = "fp8" if module.fp8 else "bf16"
            self.mtp_calls[f"{name}.{mode}"] += 1

        layer.register_forward_hook(record)

    def take_counts(self) -> dict:
        report = dict(attached=dict(self.attached), completed=dict(self.completed), split_gemms=dict(self.split_gemms))
        report["mtp_calls"] = dict(self.mtp_calls)
        self.mtp_calls.clear()
        self.completed.clear()
        self.split_gemms.clear()
        return report


def install(model: Any, plan: dict, decoder_numbers: tuple[int, ...], expected: dict[str, int]) -> None:
    targets = {}
    stats = ProjectionStats(decoder_numbers)
    modules = dict(model.named_modules())
    for name, precision in plan.items():
        if "mtp" in name.split(".") and name.rsplit(".", 1)[-1] in ("linear_qkv", "linear_proj", "h_proj", "e_proj"):
            stats.observe_mtp(name.rsplit(".", 1)[-1], modules[name])
        if precision != "fp8_tensorwise_hybrid":
            continue
        parent, key = name.rsplit(".", 1)
        layer = modules[name]
        targets[name] = layer
        if key in ("linear_proj", "in_proj", "linear_qkv"):
            stats.attached[key] += 1
        if key in ("in_proj", "linear_qkv"):
            modules[parent]._q38_projection_stats = stats
            if os.environ.get("Q38_TE_FP8_CACHE_X") == "1":
                layer.save_original_input = False
    install_packing(modules, targets, stats=stats)
    if stats.attached != {key: expected[key] for key in ("linear_proj", "in_proj", "linear_qkv")}:
        raise RuntimeError(f"Unexpected TP2 PP2 plan {stats.attached}")
