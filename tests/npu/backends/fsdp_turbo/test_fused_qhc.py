# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check the shared QHC training bindings against a PyTorch reference."""

import pytest
import torch
import torch.nn.functional as F


def _reference(x, down, up, gate, gamma, channels, eps):
    grouped = x.unflatten(-1, (channels, -1))
    norm = F.rms_norm(grouped, (grouped.size(-1),), eps=eps).flatten(-2) * (1 + gamma)
    gains = F.linear(F.silu(F.linear(norm, down) / channels), up).sigmoid()
    mixed = (norm * gains).reshape_as(grouped).mean(-2)
    inject = None if gate is None else 2 * (F.linear(norm, gate) / channels).sigmoid()
    return mixed, inject


def _check(actual, expected):
    assert actual.shape == expected.shape
    value = actual.detach().float().cpu()
    target = expected.detach()
    assert torch.isfinite(value).all()
    # BF16 activations and gradients use different reduction orders on device.
    assert (value - target).norm() <= 0.04 * target.norm().clamp_min(1e-9)


@pytest.mark.xdist_group("npu")
@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
@pytest.mark.parametrize("with_gate", [True, False])
def test_qhc_shared_forward_and_backward(with_gate):
    from relax.backends.fsdp_turbo.performance_ops.qhc_ascendc import text_gated_residual

    torch.manual_seed(20261229)
    channels, width, rank, eps = 4, 10240, 320, 1e-6
    tensors = (
        torch.randn(2, 8, width),
        torch.randn(rank, width) * 0.009,
        torch.randn(width, rank) * 0.013,
        torch.randn(channels, width) * 0.009 if with_gate else None,
        torch.randn(width) * 0.03,
    )
    # Both paths start with identical, BF16-representable values.
    cpu = [t.bfloat16().float().requires_grad_() if t is not None else None for t in tensors]
    npu = [t.detach().bfloat16().npu().requires_grad_() if t is not None else None for t in cpu]
    expected = _reference(*cpu, channels, eps)
    actual = text_gated_residual(*npu, channels, eps)
    with torch.no_grad():
        inference = text_gated_residual(*npu, channels, eps)

    for output in (actual, inference):
        assert (output[1] is not None) == with_gate
        for value, target in zip(output, expected, strict=True):
            if target is not None:
                _check(value, target)

    gradients = [torch.randn_like(t).bfloat16() for t in expected if t is not None]
    torch.autograd.backward([t for t in expected if t is not None], [g.float() for g in gradients])
    torch.autograd.backward([t for t in actual if t is not None], [g.npu() for g in gradients])
    for device_tensor, reference_tensor in zip(npu, cpu, strict=True):
        if reference_tensor is not None:
            assert device_tensor.grad.dtype == device_tensor.dtype
            _check(device_tensor.grad, reference_tensor.grad)
