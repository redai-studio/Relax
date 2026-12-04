# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validate compiled position arithmetic against the installed eager path."""

import pytest
import torch
from megatron.core.fusions import framework_position_fusion as fusion
from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Position fusion requires one CUDA GPU")


@pytest.mark.parametrize(
    "interleaved,inverse,mla",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
)
def test_partial_rope_preserves_output_and_input_gradient(monkeypatch, interleaved, inverse, mla):
    torch.manual_seed(21)
    eager = torch.randn(11, 1, 16, 3, device="cuda", dtype=torch.bfloat16).transpose(-1, -2).detach().requires_grad_()
    candidate = eager.detach().clone().requires_grad_()
    frequencies = torch.randn(11, 1, 1, 8, device="cuda")
    options = dict(
        rotary_interleaved=interleaved,
        inverse=inverse,
        mla_rotary_interleaved=mla,
        mla_output_remove_interleaving=mla,
    )
    monkeypatch.setattr(fusion, "ENABLED", False)
    expected = _apply_rotary_pos_emb_bshd(eager, frequencies, **options)
    monkeypatch.setattr(fusion, "ENABLED", True)
    actual = _apply_rotary_pos_emb_bshd(candidate, frequencies, **options)
    gradient = torch.randn_like(expected)
    expected.backward(gradient)
    actual.backward(gradient)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(candidate.grad, eager.grad, rtol=0, atol=0)


def test_full_rope_keeps_native_path(monkeypatch):
    value = torch.randn(13, 1, 2, 72, device="cuda", dtype=torch.bfloat16)
    frequencies = torch.randn(13, 1, 1, 72, device="cuda")
    monkeypatch.setattr(fusion, "ENABLED", False)
    expected = _apply_rotary_pos_emb_bshd(value, frequencies)

    def unexpected(*args, **kwargs):
        raise AssertionError("Full rotary must retain the native path")

    monkeypatch.setattr(fusion, "rotary_pointwise", unexpected)
    monkeypatch.setattr(fusion, "ENABLED", True)
    torch.testing.assert_close(_apply_rotary_pos_emb_bshd(value, frequencies), expected, rtol=0, atol=0)


def test_compiled_interpolation_preserves_low_precision_rounding_and_gradient():
    torch.manual_seed(42)
    values = torch.randn(4, 37, 12, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(4, 37, device="cuda", dtype=torch.bfloat16)
    candidate = values.detach().clone().requires_grad_()
    reference = fusion._interpolate(values, weights)
    actual = fusion.interpolate(candidate, weights)
    gradient = torch.randn_like(reference)
    reference.backward(gradient)
    actual.backward(gradient)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(candidate.grad, values.grad, rtol=0, atol=0)
