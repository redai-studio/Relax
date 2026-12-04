# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch

from examples.flops_balancing.compare_step_captures import compare_captures
from relax.utils.training.numerical_comparison import compare_named_tensors, compare_tensors


def test_comparison_uses_elementwise_tolerance_including_near_zero():
    reference = torch.tensor([0.0, 100.0], dtype=torch.float64)
    assert compare_tensors(reference, torch.tensor([1e-7, 100.01]), atol=1e-6, rtol=1e-3)["passed"]
    report = compare_tensors(reference, torch.tensor([1e-4, 100.0]), atol=1e-6, rtol=1e-3)
    assert not report["passed"]
    assert report["relative_l2"] < 1e-5


@pytest.mark.parametrize("candidate", [torch.zeros(3), torch.tensor([float("nan")]), torch.tensor([float("inf")])])
def test_comparison_rejects_shape_changes_and_nonfinite(candidate):
    assert not compare_tensors(torch.zeros(1), candidate, atol=1e-6, rtol=1e-3)["passed"]


def test_comparison_requires_full_matching_parameter_keys():
    result = compare_named_tensors({"expert0": torch.zeros(1)}, {"expert1": torch.zeros(1)}, atol=0, rtol=0)
    assert not result["passed"] and result["missing"] == ["expert0"] and result["extra"] == ["expert1"]
    assert compare_tensors(torch.empty(0), torch.empty(0), atol=0, rtol=0)["passed"]


def test_rms_criterion_can_accept_a_sparse_difference():
    reference = torch.zeros(100)
    candidate = torch.zeros(100)
    candidate[0] = 5e-5
    assert not compare_tensors(reference, candidate, atol=1e-5, rtol=0)["passed"]
    report = compare_tensors(reference, candidate, atol=1e-5, rtol=0, metric="rms")
    assert report["passed"]
    assert report["metric"] == "rms"
    assert report["difference_rms"] == pytest.approx(5e-6)
    assert report["tolerance_rms"] == pytest.approx(1e-5)


def test_rms_criterion_accepts_boundary_and_rejects_larger_error():
    reference = torch.full((4,), 4.0)
    options = dict(atol=0, rtol=0.125, metric="rms")
    boundary = compare_tensors(reference, torch.full((4,), 4.5), **options)
    assert boundary["passed"] and boundary["tolerance_rms"] == pytest.approx(0.5)
    exceeded = compare_tensors(reference, torch.full((4,), 4.75), **options)
    assert not exceeded["passed"] and exceeded["difference_rms"] == pytest.approx(0.75)


def test_capture_comparison_applies_rms_to_complete_gradient_and_update(tmp_path):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    for directory in (reference, candidate):
        rank = directory / "rank-00000"
        rank.mkdir(parents=True)
        (directory / "inputs-rank-00000.json").write_text(
            '{"topology":{"dp":0},"samples":[0],"normalization":"token","global_batch_size":1,"world_size":1}'
        )
        (rank / "manifest.json").write_text(
            '{"format":1,"successful":true,"gradient_stage":"unscaled_reduced_before_clipping",'
            '"parameters":[{"file":"weight.pt","shape":[100],"elements":100}],"loss":{"train":1.0}}'
        )
        tensor = torch.zeros(100)
        changed = tensor.clone()
        if directory == candidate:
            changed[0] = 5e-5
        torch.save({"initial": tensor, "gradient": changed, "update": changed}, rank / "weight.pt")
    tolerances = dict(loss_atol=0, loss_rtol=0, grad_atol=1e-5, grad_rtol=0, update_atol=1e-5, update_rtol=0)
    assert not compare_captures(reference, candidate, **tolerances)["passed"]
    assert compare_captures(reference, candidate, **tolerances, grad_metric="rms", update_metric="rms")["passed"]


@pytest.mark.parametrize("kwargs", [{"atol": -1}, {"rtol": float("nan")}, {"zero_floor": 0}, {"metric": "unknown"}])
def test_comparison_rejects_invalid_tolerance(kwargs):
    options = dict(atol=0, rtol=0)
    options.update(kwargs)
    with pytest.raises(ValueError):
        compare_tensors(torch.zeros(1), torch.zeros(1), **options)
