# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Explicit tensor comparisons for offline training-correctness reports."""

import math
from typing import Any, Literal

import torch


def compare_tensors(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    zero_floor: float = 1e-12,
    metric: Literal["elementwise", "rms"] = "elementwise",
) -> dict[str, Any]:
    """Apply finite/shape/tolerance checks and report L2 error.

    Call only in an explicit validation/export path, never a training hot loop.
    """
    if any(not math.isfinite(value) or value < 0 for value in (atol, rtol)):
        raise ValueError("atol and rtol must be finite and non-negative")
    if not math.isfinite(zero_floor) or zero_floor <= 0:
        raise ValueError("zero_floor must be finite and positive")
    if metric not in ("elementwise", "rms"):
        raise ValueError("metric must be elementwise or rms")
    if reference.shape != candidate.shape:
        return {
            "passed": False,
            "reason": "shape mismatch",
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
        }
    ref = reference.detach().to(device="cpu", dtype=torch.float64)
    value = candidate.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(ref).all()) or not bool(torch.isfinite(value).all()):
        return {"passed": False, "reason": "non-finite value"}
    diff = value - ref
    norm = float(torch.linalg.vector_norm(ref))
    error = float(torch.linalg.vector_norm(diff))
    maximum = float(diff.abs().max()) if diff.numel() else 0.0
    count = ref.numel()
    if metric == "rms":
        denominator = math.sqrt(count) if count else 1.0
        reference_rms = norm / denominator
        difference_rms = error / denominator
        tolerance_rms = atol + rtol * reference_rms
        passed = difference_rms <= tolerance_rms
    else:
        passed = bool((diff.abs() <= atol + rtol * ref.abs()).all())
    report = {
        "passed": passed,
        "metric": metric,
        "max_abs": maximum,
        "relative_l2": error / max(norm, zero_floor),
        "reference_l2": norm,
        "difference_l2": error,
        "elements": count,
    }
    if metric == "rms":
        report.update(reference_rms=reference_rms, difference_rms=difference_rms, tolerance_rms=tolerance_rms)
    return report


def compare_named_tensors(
    reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor], *, atol: float, rtol: float
) -> dict[str, Any]:
    if reference.keys() != candidate.keys():
        return {
            "passed": False,
            "reason": "tensor keys differ",
            "missing": sorted(reference.keys() - candidate.keys()),
            "extra": sorted(candidate.keys() - reference.keys()),
        }
    results = {key: compare_tensors(value, candidate[key], atol=atol, rtol=rtol) for key, value in reference.items()}
    return {"passed": all(result["passed"] for result in results.values()), "tensors": results}
