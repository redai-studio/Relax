# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the score guard with faults that averaged KL can miss."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def guard(monkeypatch):
    hooks = Path(__file__).resolve().parents[4] / "examples/models/qwen4/observation"
    monkeypatch.syspath_prepend(str(hooks))
    return import_module("qwen4_native_boundaries")


def test_guard_detects_a_single_bit_in_grad_after_warmup(guard):
    guard._guard_step(SimpleNamespace(actor_step_id=(199, 0)), 199)
    old = torch.tensor([-1.0, -0.0], dtype=torch.float32)
    grad = old.clone()
    grad.view(torch.int32)[0] ^= 1
    grad[1] = 0.0
    comparison = guard._compare_scores(old, grad, torch.tensor([1, 0]))
    assert comparison["bit_mismatches"] == 1
    assert comparison["all_response_bit_mismatches"] == 2
    with pytest.raises(ValueError, match="current"):
        guard._guard_step(SimpleNamespace(actor_step_id=(198, 0)), 199)


def test_guard_rejects_lossy_scores_and_missing_coverage(guard):
    values = torch.ones(2)
    with pytest.raises(ValueError, match="original F32"):
        guard._compare_scores(values.bfloat16(), values, values)
    with pytest.raises(ValueError, match="coverage"):
        guard._compare_scores(values, values[:1], values)
    with pytest.raises(ValueError, match="nonfinite"):
        guard._compare_scores(values, torch.tensor([float("nan"), 0.0]), values)
    empty = values[:0]
    with pytest.raises(ValueError, match="coverage"):
        guard._compare_scores(empty, empty, empty)
    assert guard._compare_scores(empty, empty, empty, allow_empty_shard=True)["valid_tokens"] == 0
