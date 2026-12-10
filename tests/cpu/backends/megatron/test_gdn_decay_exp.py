# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Eager-autograd reference for the installed first-order GDN BF16 exp path."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _inputs(device):
    return [
        torch.linspace(-2.9, 1.4, 12, device=device, dtype=torch.float32).requires_grad_(),
        torch.linspace(-6, 4, 96, device=device, dtype=torch.bfloat16).reshape(8, 12).requires_grad_(),
        torch.linspace(-0.7, 0.3, 12, device=device, dtype=torch.bfloat16).requires_grad_(),
        torch.linspace(-8, 8, 96, device=device, dtype=torch.bfloat16).reshape(8, 12).requires_grad_(),
    ]


def _clone(inputs):
    return [t.detach().clone().requires_grad_() for t in inputs]


def _reference(a_log, alpha, dt_bias, beta, enabled=True):
    # Independent native eager autograd, including its BF16 cast/ExpBackward boundaries.
    exp = a_log.bfloat16().exp().float() if enabled else a_log.exp()
    return -exp * F.softplus(alpha.float() + dt_bias), beta.sigmoid()


def _run(fn, inputs):
    g, beta = fn(*inputs)
    wg = torch.linspace(-0.7, 0.9, g.numel(), device=g.device).reshape_as(g)
    wb = torch.linspace(2.0, -1.1, beta.numel(), device=beta.device).reshape_as(beta).to(beta.dtype)
    torch.autograd.backward((g, beta), (wg, wb))
    return [g.detach(), beta.detach()], [x.grad.detach().clone() for x in inputs]


def _metrics(actual, expected):
    difference = (actual.detach().double() - expected.detach().double()).abs()
    return {
        "actual_dtype": str(actual.dtype),
        "reference_dtype": str(expected.dtype),
        "finite": bool(torch.isfinite(actual).all()),
        "bitwise_equal": actual.dtype == expected.dtype
        and torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)),
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
    }


def check_exp_boundary(device="cpu"):
    from megatron.core.ssm.gated_delta_net.gate_precision import bf16_exp

    a = _inputs(device)[0]
    b = a.detach().clone().requires_grad_()
    actual = bf16_exp(a)
    reference = b.bfloat16().exp().float()
    grad = torch.linspace(-0.731, 0.943, a.numel(), device=device)
    actual.backward(grad)
    reference.backward(grad)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    # Omitting either BF16 gradient boundary is a real, detectable implementation error.
    wrong = grad * reference.detach()
    assert not torch.equal(a.grad, wrong)
    assert a.dtype == a.grad.dtype == torch.float32
    return {
        "value": _metrics(actual, reference),
        "a_log_gradient": _metrics(a.grad, b.grad),
        "unrounded_backward_negative_control_differs": True,
    }


def check_full_gate(device="cpu", actual_inputs=None, mcore_checkpoint=False):
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    inputs = _inputs(device) if actual_inputs is None else actual_inputs
    outcomes = {}
    for enabled in (False, True):
        model = SimpleNamespace(
            config=SimpleNamespace(linear_attention_beta_in_fp32=False), _gdn_bf16_exp_enabled=enabled
        )

        def gate(a_log, alpha, dt_bias, beta):
            g, features = GatedDeltaNet._compute_gates(model, a_log, dt_bias, 1, alpha.shape[0], beta, alpha)
            return g, features["beta"]

        reference_fn = lambda a, x, d, b: _reference(a, x, d, b, enabled)
        reference = _run(reference_fn, _clone(inputs))
        actual = _run(gate, _clone(inputs))
        name = "enabled" if enabled else "disabled"
        metrics = {
            key: _metrics(a, b)
            for key, a, b in zip(
                ("g", "beta", "grad_A_log", "grad_alpha", "grad_dt_bias", "grad_beta"),
                actual[0] + actual[1],
                reference[0] + reference[1],
                strict=True,
            )
        }
        for item in metrics.values():
            assert item["finite"]
        # FP32 softplus in the unchanged compiled outer gate can differ by libdevice ULPs.
        # These CPU fixtures retain exact BF16 boundaries; GPU compiled beta gradients use native controls.
        for a, b in zip(actual[0] + actual[1], reference[0] + reference[1], strict=True):
            if a.dtype == torch.bfloat16 or (enabled and a is actual[1][0]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            else:
                torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
        outcomes[name] = {"compiled_vs_eager": metrics}
        if enabled:
            for reentrant in (False, True):

                def recomputed(*xs):
                    return checkpoint(gate, *xs, use_reentrant=reentrant)

                recompute = _run(recomputed, _clone(inputs))
                for a, b in zip(recompute[0] + recompute[1], actual[0] + actual[1], strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                outcomes[name]["checkpoint_reentrant_" + str(reentrant)] = {
                    "all_values_and_gradients_bitwise_equal": all(
                        _metrics(a, b)["bitwise_equal"]
                        for a, b in zip(recompute[0] + recompute[1], actual[0] + actual[1], strict=True)
                    )
                }
            if mcore_checkpoint:
                from megatron.core.tensor_parallel.random import checkpoint as mc_checkpoint

                def mc_recomputed(*xs):
                    return mc_checkpoint(gate, False, *xs)

                recompute = _run(mc_recomputed, _clone(inputs))
                for a, b in zip(recompute[0] + recompute[1], actual[0] + actual[1], strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                outcomes[name]["actual_mcore_checkpoint"] = {"values_and_gradients_exact": True}
    return outcomes


def test_gdn_bf16_exp_preserves_eager_first_order_gradient_boundaries():
    check_exp_boundary()


def test_gdn_bf16_gate_compiled_and_checkpoint_match_eager_reference():
    check_full_gate()
