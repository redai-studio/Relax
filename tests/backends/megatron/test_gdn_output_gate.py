# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the output gate independently of the short convolution activation."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GDN fused output norm requires CUDA")
@pytest.mark.parametrize("activation", [torch.sigmoid, F.silu])
def test_gdn_fused_output_gate_matches_rmsnorm_and_activation(activation) -> None:
    from megatron.core.ssm.gated_delta_net.gdn import GatedDeltaNet

    torch.manual_seed(211)
    norm = torch.nn.RMSNorm(128, eps=1e-6, device="cuda")
    norm.zero_centered_gamma = False
    model = SimpleNamespace(
        config=SimpleNamespace(gdn_gated_output_norm_fusion=True, deterministic_mode=False),
        activation="silu",
        gate_act_fn=activation,
        out_norm=norm,
    )
    x = torch.randn(1, 123, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(1, 123, 8, 128, device="cuda", dtype=x.dtype)[:, :, :4].requires_grad_()
    actual = GatedDeltaNet._apply_gated_norm(model, x, gate)
    # Round the normalized state to the activation dtype before applying the FP32 gate.
    expected = (norm(x.float()).to(x.dtype).float() * activation(gate.float())).to(x.dtype)
    grad = torch.randn_like(x)
    params = (x, gate, norm.weight)
    actual_grads = torch.autograd.grad(actual, params, grad)
    expected_grads = torch.autograd.grad(expected, params, grad)
    for got, want in zip((actual, *actual_grads), (expected, *expected_grads), strict=True):
        assert (got.float() - want.float()).norm() <= 0.01 * want.float().norm()
