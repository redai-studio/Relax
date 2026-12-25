# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CUDA Triton forward/backward parity tests for DeepSeek V4.1 Engram gate."""

from __future__ import annotations

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton Engram gate tests")


def _eager_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
) -> torch.Tensor:
    hc_mult, dim = x.shape[-2:]
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    hidden = x.float()
    rstd = torch.rsqrt(hidden.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (hidden * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    return (hidden + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


@pytest.mark.parametrize("shape", [(37, 2, 32), (17, 2, 128), (13, 1, 1536), (11, 1, 5120)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_engram_gate_matches_eager_forward_and_backward(shape: tuple[int, int, int], dtype: torch.dtype) -> None:
    pytest.importorskip("triton")
    from relax.models.deepseekv41.ops.kernels.engram import fused_engram_gate

    seq, batch, dim = shape
    torch.manual_seed(42)
    x_base = torch.randn((seq, batch, 4, dim), device="cuda", dtype=dtype)
    kv_base = torch.randn((seq, batch, 5 * dim), device="cuda", dtype=dtype)
    qw_base = torch.randn((4, dim), device="cuda", dtype=torch.float32)
    kw_base = torch.randn((4, dim), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        x_base[:2].mul_(1e-5)  # exercise clamp_value derivative zeroing near 0
    dy = torch.randn_like(x_base)

    xr, kvr = x_base.clone().requires_grad_(), kv_base.clone().requires_grad_()
    qwr, kwr = qw_base.clone().requires_grad_(), kw_base.clone().requires_grad_()
    y_ref = _eager_gate(xr, kvr, qwr, kwr, 1e-6, 1e-6)
    g_ref = torch.autograd.grad(y_ref, (xr, kvr, qwr, kwr), dy)

    xo, kvo = x_base.clone().requires_grad_(), kv_base.clone().requires_grad_()
    qwo, kwo = qw_base.clone().requires_grad_(), kw_base.clone().requires_grad_()
    y_opt = fused_engram_gate(xo, kvo, qwo, kwo, 1e-6, 1e-6)
    g_opt = torch.autograd.grad(y_opt, (xo, kvo, qwo, kwo), dy)

    atol = 5e-5 if dtype == torch.float32 else 0.02
    rtol = 5e-4 if dtype == torch.float32 else 0.02
    torch.testing.assert_close(y_opt, y_ref, atol=atol, rtol=rtol)
    for name, opt, ref in zip(("dx", "dkv", "dqw", "dkw"), g_opt, g_ref, strict=True):
        if dtype == torch.float32:
            torch.testing.assert_close(opt, ref, atol=atol, rtol=rtol, msg=lambda m: f"{name}: {m}")
        else:
            rel = (opt.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
            assert rel < 0.005, f"{name} rel={rel.item():.6f}"


def test_fused_engram_gate_edge_cases() -> None:
    pytest.importorskip("triton")
    from relax.models.deepseekv41.ops.kernels.engram import fused_engram_gate, is_fused_engram_gate_supported

    device = torch.device("cuda")
    # Empty sequence and frozen weights
    x0 = torch.empty((0, 2, 4, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    kv0 = torch.empty((0, 2, 320), device=device, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones((4, 64), device=device, dtype=torch.float32)
    kw = torch.ones((4, 64), device=device, dtype=torch.float32)
    y0 = fused_engram_gate(x0, kv0, qw, kw, 1e-6, 1e-6)
    assert y0.shape == (0, 2, 4, 64)
    dx0, dkv0 = torch.autograd.grad(y0, (x0, kv0), torch.empty_like(y0))
    assert dx0.shape == x0.shape and dkv0.shape == kv0.shape

    # Non-contiguous x and frozen q_weight/k_weight + partial input grads
    x_noncontig = torch.randn((8, 2, 4, 64), device=device, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    kv = torch.randn((2, 8, 320), device=device, dtype=torch.bfloat16, requires_grad=True)
    y = fused_engram_gate(x_noncontig, kv, qw, kw, 1e-6, 1e-6)
    dx, dkv = torch.autograd.grad(y, (x_noncontig, kv), torch.randn_like(y))
    assert dx.shape == x_noncontig.shape and dkv.shape == kv.shape

    assert not is_fused_engram_gate_supported(
        torch.randn((2, 1, 2, 64), device=device), kv[:, :1, :192], qw[:2], kw[:2]
    )
