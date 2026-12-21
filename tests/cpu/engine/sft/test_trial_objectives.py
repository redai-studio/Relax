# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.hot_tune.sft.trial import evaluate_trial, validate_trial


_COMMON = {"steps": 2, "loss_bounds": [0, 20], "grad_norm_bounds": [0, 1000]}
_MEMORY_OBJECTIVE = {"min_peak_memory_reduction_bytes": 100, "max_throughput_drop": 0.10}


@pytest.mark.parametrize(
    ("objective", "candidate_seconds", "candidate_peak", "failure"),
    [
        ({"min_speedup": 0.01}, 1.05, 800, "throughput requirement"),
        ({"measure_only": True}, 1.20, 800, None),
        (_MEMORY_OBJECTIVE, 1.05, 800, None),
        (_MEMORY_OBJECTIVE, 1.05, 901, "peak memory reduction requirement"),
        (_MEMORY_OBJECTIVE, 1.20, 800, "allowed throughput drop"),
    ],
)
def test_trial_objective_applies_to_measured_peak_and_throughput(
    objective, candidate_seconds, candidate_peak, failure
):
    policy = {**_COMMON, **objective}
    validate_trial(policy)
    trial = {
        "policy": policy,
        "baseline": [{"seconds": 1, "tokens": 100, "peak_allocated_bytes": peak} for peak in (1000, 990)],
        "samples": [
            {"seconds": candidate_seconds, "tokens": 100, "peak_allocated_bytes": peak}
            for peak in (candidate_peak, candidate_peak - 20)
        ],
    }
    reason = evaluate_trial(trial)
    if failure:
        assert failure in reason
    else:
        assert reason is None
    if "min_peak_memory_reduction_bytes" in objective:
        assert trial["peak_memory_reduction_bytes"] == 1000 - candidate_peak


@pytest.mark.parametrize(
    "objective",
    [
        {"min_speedup": 0.01, **_MEMORY_OBJECTIVE},
        {"measure_only": False},
        {"measure_only": True, "min_speedup": 0.01},
        {"min_peak_memory_reduction_bytes": 100},
        {**_MEMORY_OBJECTIVE, "min_peak_memory_reduction_bytes": True},
        {**_MEMORY_OBJECTIVE, "max_throughput_drop": 1},
    ],
)
def test_trial_rejects_ambiguous_or_invalid_objective(objective):
    with pytest.raises(ValueError):
        validate_trial({**_COMMON, **objective})
