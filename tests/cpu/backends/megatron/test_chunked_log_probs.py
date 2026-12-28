# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Independent numerical references for the shared token-block scorer."""

import pytest
import torch
import torch.nn.functional as F

from tests.cpu.backends.megatron.test_score_centering_loss import _args, _backend


@pytest.mark.parametrize(
    "recompute,unfused_wgrad,entropy_grad,frozen_hidden",
    [
        (False, False, False, False),
        (True, False, False, False),
        (True, False, True, False),
        (True, True, True, False),
        (True, False, True, True),
    ],
)
def test_chunked_log_probs_matches_dense_values_and_gradients(
    monkeypatch, recompute, unfused_wgrad, entropy_grad, frozen_hidden
):
    backend, _ = _backend(monkeypatch)
    generator = torch.Generator().manual_seed(213)
    hidden = torch.randn(11, 5, generator=generator).requires_grad_(not frozen_hidden)
    weight = torch.randn(17, 5, generator=generator).requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_(not frozen_hidden)
    reference_weight = weight.detach().clone().requires_grad_()
    labels = torch.arange(11) % 17
    mask = torch.linspace(0.2, 1.0, 11)
    temperature = 0.7
    dense_log_probs = F.log_softmax(F.linear(reference_hidden, reference_weight) / temperature, dim=-1)
    expected_log_probs = dense_log_probs.gather(-1, labels[:, None]).squeeze(-1)
    expected_entropy = -(dense_log_probs.exp() * dense_log_probs).sum(-1)
    if not entropy_grad:
        expected_entropy = expected_entropy.detach()

    actual_log_probs, actual_entropy = backend._chunked_log_probs(
        hidden,
        labels,
        args=_args(rollout_temperature=temperature),
        lm_head_forward=lambda values: (F.linear(values, weight), None),
        tp_group=None,
        chunk_size=4,
        recompute=recompute,
        unfused_wgrad=unfused_wgrad,
        with_entropy=True,
        with_entropy_grad=entropy_grad,
    )
    torch.testing.assert_close(actual_log_probs, expected_log_probs)
    torch.testing.assert_close(actual_entropy, expected_entropy)
    assert actual_entropy.requires_grad is entropy_grad

    actual_loss = -(actual_log_probs * mask).sum() - 0.13 * actual_entropy.sum()
    expected_loss = -(expected_log_probs * mask).sum() - 0.13 * expected_entropy.sum()
    params = (weight,) if frozen_hidden else (hidden, weight)
    reference_params = (reference_weight,) if frozen_hidden else (reference_hidden, reference_weight)
    actual_loss.backward()
    actual_grads = tuple(param.grad for param in params)
    expected_grads = torch.autograd.grad(expected_loss, reference_params)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


def test_chunked_log_probs_entropy_avoids_cross_entropy_only_backends(monkeypatch):
    backend, _ = _backend(monkeypatch)
    monkeypatch.setenv("RELAX_SFT_FUSED_LINEAR_CE", "1")
    monkeypatch.setattr(backend, "ce_implementation", lambda _: "te")

    def unexpected_ce(*_):
        raise AssertionError("A cross-entropy-only backend cannot supply entropy")

    monkeypatch.setattr(backend, "te_cross_entropy", unexpected_ce)
    hidden = torch.tensor([[1.0, 0.5], [-0.5, 2.0], [0.2, -0.1]], requires_grad=True)
    weight = torch.tensor([[0.2, -0.5], [0.7, 0.1], [-0.3, 0.4]], requires_grad=True)
    labels = torch.tensor([0, 2, 1])

    def head(values):
        return F.linear(values, weight), None

    head._relax_fused_linear_ce = unexpected_ce
    log_probs, entropy = backend._chunked_log_probs(
        hidden,
        labels,
        args=_args(rollout_temperature=1.0),
        lm_head_forward=head,
        tp_group=None,
        chunk_size=2,
        recompute=True,
        with_entropy=True,
        with_entropy_grad=True,
    )
    reference = F.log_softmax(F.linear(hidden, weight), dim=-1)
    expected_log_probs = reference.gather(-1, labels[:, None]).squeeze(-1)
    expected_entropy = -(reference.exp() * reference).sum(-1)
    torch.testing.assert_close(log_probs, expected_log_probs)
    torch.testing.assert_close(entropy, expected_entropy)
    (log_probs + entropy).sum().backward()
    actual_grads = (hidden.grad, weight.grad)
    expected_grads = torch.autograd.grad((expected_log_probs + expected_entropy).sum(), (hidden, weight))
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)
