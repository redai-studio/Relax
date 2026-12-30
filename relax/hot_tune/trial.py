# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import math
from typing import Any


class TrialRejected(RuntimeError):
    """A trial exceeded its numerical bounds before optimizer mutation."""


SFTTrialRejected = TrialRejected


def validate_trial(value: Any) -> None:
    required = {"steps", "loss_bounds", "grad_norm_bounds"}
    optional = {"artifact_sha256", "warmup_steps"}
    memory_policy = {"min_peak_memory_reduction_bytes", "max_throughput_drop"}
    if not isinstance(value, dict) or set(value) - optional not in (
        required | {"min_speedup"},
        required | {"measure_only"},
        required | memory_policy,
    ):
        raise ValueError(
            "Expected trial steps, numerical bounds and one throughput, peak memory or measurement objective"
        )

    def finite(number: Any) -> bool:
        return type(number) in (int, float) and math.isfinite(number)

    for name in ("loss_bounds", "grad_norm_bounds"):
        bounds = value[name]
        if not isinstance(bounds, list) or len(bounds) != 2 or not all(map(finite, bounds)) or bounds[0] > bounds[1]:
            raise ValueError(f"Invalid {name}")
    if "min_speedup" in value:
        if not finite(value["min_speedup"]) or value["min_speedup"] <= 0:
            raise ValueError("min_speedup must be positive")
    elif "measure_only" in value:
        if value["measure_only"] is not True:
            raise ValueError("measure_only must be true")
    else:
        reduction = value["min_peak_memory_reduction_bytes"]
        slowdown = value["max_throughput_drop"]
        if type(reduction) is not int or reduction <= 0:
            raise ValueError("min_peak_memory_reduction_bytes must be a positive integer")
        if not finite(slowdown) or not 0 <= slowdown < 1:
            raise ValueError("max_throughput_drop must be a fraction between zero and one")
    warmup = value.get("warmup_steps", 1)
    if type(warmup) is not int or not 0 <= warmup <= 20:
        raise ValueError("Trial warmup_steps must be between 0 and 20")
    if type(value["steps"]) is not int or not 2 <= value["steps"] <= 50:
        raise ValueError("Trial requires 2 to 50 measured steps")


def evaluate_trial(trial: dict[str, Any]) -> str | None:
    """Publish the trial metrics and return the first failed objective."""
    policy = trial["policy"]
    samples = trial["samples"]
    baseline = trial["baseline"]
    speed = sum(row["tokens"] for row in samples) / sum(row["seconds"] for row in samples)
    baseline_speed = sum(row["tokens"] for row in baseline) / sum(row["seconds"] for row in baseline)
    trial.update(
        tokens_per_second=speed, baseline_tokens_per_second=baseline_speed, speedup=speed / baseline_speed - 1
    )
    if policy.get("measure_only"):
        return None
    if "min_speedup" in policy:
        if speed < baseline_speed * (1 + policy["min_speedup"]):
            return "Candidate did not meet the throughput requirement"
        return None

    baseline_peak = max(row["peak_allocated_bytes"] for row in baseline)
    candidate_peak = max(row["peak_allocated_bytes"] for row in samples)
    reduction = baseline_peak - candidate_peak
    trial.update(
        peak_allocated_bytes=candidate_peak,
        baseline_peak_allocated_bytes=baseline_peak,
        peak_memory_reduction_bytes=reduction,
    )
    if reduction < policy["min_peak_memory_reduction_bytes"]:
        return "Candidate did not meet the peak memory reduction requirement"
    if speed < baseline_speed * (1 - policy["max_throughput_drop"]):
        return "Candidate exceeded the allowed throughput drop"
    return None
