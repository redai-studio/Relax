# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit and CUDA bit-exact parity tests for HyperConnection Triton fusions."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from relax.utils.env import Envs


def test_hc_triton_fusion_env_defaults(monkeypatch):
    for key in (
        "RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD",
        "RELAX_QWEN38_HC_FUSED_RESIDUAL_ADD",
        "RELAX_QWEN38_HC_FUSED_COMBINE_NORM",
    ):
        monkeypatch.delenv(key, raising=False)
    assert Envs.RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD is False
    assert Envs.RELAX_QWEN38_HC_FUSED_RESIDUAL_ADD is False
    assert Envs.RELAX_QWEN38_HC_FUSED_COMBINE_NORM is False
    from relax.models.qwen3_8.ops.hc_triton_mix import install_qwen38_hc_fusions

    assert callable(install_qwen38_hc_fusions)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hc_combine_single_pass_bit_exact_fwd_and_bwd():
    from relax.models.qwen3_8.ops import hc_combine

    torch.manual_seed(31)
    device = torch.device("cuda")
    m, n, c = 256, 4, 2048
    r = torch.randn(m, 1, n * c, dtype=torch.bfloat16, device=device, requires_grad=True)
    y = torch.randn(m, 1, c, dtype=torch.bfloat16, device=device, requires_grad=True)
    a = torch.rand(m, 1, n, dtype=torch.float32, device=device, requires_grad=True)
    go = torch.randn(m, 1, n * c, dtype=torch.bfloat16, device=device)

    out = hc_combine.combine(r, y, a, n)
    out.backward(go)

    r_ref = r.detach().clone().requires_grad_()
    y_ref = y.detach().clone().requires_grad_()
    a_ref = a.detach().clone().requires_grad_()
    out_ref = (r_ref.float().unflatten(-1, (n, c)) + a_ref.unsqueeze(-1) * y_ref.float().unsqueeze(-2)).flatten(-2)
    out_ref = out_ref.to(r.dtype)
    assert torch.equal(out, out_ref)

    out_ref.backward(go)
    torch.testing.assert_close(r.grad, r_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(y.grad.float(), y_ref.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a.grad, a_ref.grad, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("with_inject", [True, False], ids=["with_inject", "no_inject"])
def test_hc_triton_fused_autograd_cuda_parity(monkeypatch, with_inject: bool):
    from relax.models.qwen3_8.ops import hc_triton_mix

    torch.manual_seed(47 + int(with_inject))
    device = torch.device("cuda")
    m, n, c, rank = 256, 4, 2048, 256
    width = n * c

    x_base = torch.randn(m, 1, width, dtype=torch.bfloat16, device=device) * 0.25
    nw_base = torch.randn(width, dtype=torch.bfloat16, device=device) * 0.1
    dw_base = torch.randn(rank, width, dtype=torch.bfloat16, device=device) * 0.02
    uw_base = torch.randn(width, rank, dtype=torch.bfloat16, device=device) * 0.02
    iw_base = (torch.randn(n, width, dtype=torch.bfloat16, device=device) * 0.02) if with_inject else None
    g_bi = torch.randn(m, 1, c, dtype=torch.bfloat16, device=device) * 0.25
    g_inj = (torch.randn(m, 1, n, dtype=torch.float32, device=device) * 0.25) if with_inject else None

    x1 = x_base.clone().requires_grad_()
    nw1 = nw_base.clone().requires_grad_()
    dw1 = dw_base.clone().requires_grad_()
    uw1 = uw_base.clone().requires_grad_()
    iw1 = iw_base.clone().requires_grad_() if iw_base is not None else None

    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD", "0")
    bi1, inj1 = hc_triton_mix.triton_mix(x1, nw1, dw1, uw1, iw1, n, 1e-6)
    if with_inject:
        torch.autograd.backward((bi1, inj1), (g_bi, g_inj))
    else:
        bi1.backward(g_bi)

    x2 = x_base.clone().requires_grad_()
    nw2 = nw_base.clone().requires_grad_()
    dw2 = dw_base.clone().requires_grad_()
    uw2 = uw_base.clone().requires_grad_()
    iw2 = iw_base.clone().requires_grad_() if iw_base is not None else None

    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD", "1")
    bi2, inj2 = hc_triton_mix.triton_mix(x2, nw2, dw2, uw2, iw2, n, 1e-6)
    if with_inject:
        torch.autograd.backward((bi2, inj2), (g_bi, g_inj))
    else:
        bi2.backward(g_bi)

    torch.testing.assert_close(bi2, bi1, rtol=0.0, atol=0.0)
    if with_inject:
        torch.testing.assert_close(inj2, inj1, rtol=1e-3, atol=1e-3)
    else:
        assert inj2 is None

    pairs = [
        ("x", x2.grad, x1.grad),
        ("nw", nw2.grad, nw1.grad),
        ("dw", dw2.grad, dw1.grad),
        ("uw", uw2.grad, uw1.grad),
    ]
    if with_inject:
        pairs.append(("iw", iw2.grad, iw1.grad))
    for name, actual, expected in pairs:
        cos = F.cosine_similarity(actual.flatten().float(), expected.flatten().float(), dim=0).item()
        assert cos > 0.9999, f"Gradient {name} cosine similarity too low: {cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hc_fused_residual_add_and_combine_norm_bit_exact_cuda(monkeypatch):
    from relax.models.qwen3_8.ops.hc_combine import combine, combine_with_next_norm
    from relax.models.qwen3_8.ops.hc_triton_mix import triton_mix, triton_mix_with_residual

    monkeypatch.setenv("RELAX_QWEN38_HC_TRITON_FUSED_AUTOGRAD", "1")
    torch.manual_seed(4002)
    m, n, c, r = 512, 4, 2048, 256
    nc = n * c
    eps = 1e-6

    x_ref = torch.randn((m, 1, nc), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nw_ref = (torch.randn((nc,), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    dw_ref = (torch.randn((r, nc), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    uw_ref = (torch.randn((nc, r), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    iw_ref = (torch.randn((n, nc), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    sub_ref = torch.randn((m, 1, c), device="cuda", dtype=torch.bfloat16, requires_grad=True)

    x_got = x_ref.detach().clone().requires_grad_(True)
    nw_got = nw_ref.detach().clone().requires_grad_(True)
    dw_got = dw_ref.detach().clone().requires_grad_(True)
    uw_got = uw_ref.detach().clone().requires_grad_(True)
    iw_got = iw_ref.detach().clone().requires_grad_(True)
    sub_got = sub_ref.detach().clone().requires_grad_(True)

    # 1. _FusedTritonMixWithResidual + _Combine matches _FusedTritonMix + _Combine bit-exact.
    y_ref, inj_ref = triton_mix(x_ref, nw_ref, dw_ref, uw_ref, iw_ref, n, eps)
    out_ref = combine(x_ref, sub_ref + y_ref, inj_ref, n)

    y_got, inj_got, res_view = triton_mix_with_residual(x_got, nw_got, dw_got, uw_got, iw_got, n, eps)
    out_got = combine(res_view, sub_got + y_got, inj_got, n)
    assert torch.equal(y_got, y_ref)
    assert torch.equal(inj_got, inj_ref)
    assert torch.equal(out_got, out_ref)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_got.backward(grad_out)
    assert torch.equal(x_got.grad, x_ref.grad)
    assert torch.equal(nw_got.grad, nw_ref.grad)
    assert torch.equal(dw_got.grad, dw_ref.grad)
    assert torch.equal(uw_got.grad, uw_ref.grad)
    assert torch.equal(iw_got.grad, iw_ref.grad)
    assert torch.equal(sub_got.grad, sub_ref.grad)

    # 2. combine_with_next_norm -> triton_mix_with_residual handoff is 100% bit-exact
    #    and never attaches a spurious AccumulateGrad edge on nw2_got.
    nw2_ref = (torch.randn((nc,), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    dw2_ref = (torch.randn((r, nc), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    uw2_ref = (torch.randn((nc, r), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    iw2_ref = (torch.randn((n, nc), device="cuda", dtype=torch.bfloat16) * 0.02).detach().requires_grad_(True)
    nw2_got = nw2_ref.detach().clone().requires_grad_(True)
    dw2_got = dw2_ref.detach().clone().requires_grad_(True)
    uw2_got = uw2_ref.detach().clone().requires_grad_(True)
    iw2_got = iw2_ref.detach().clone().requires_grad_(True)

    r_in_ref = torch.randn((m, 1, nc), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s_in_ref = torch.randn((m, 1, c), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a_in_ref = torch.rand((m, 1, n), device="cuda", dtype=torch.float32, requires_grad=True)
    r_in_got = r_in_ref.detach().clone().requires_grad_(True)
    s_in_got = s_in_ref.detach().clone().requires_grad_(True)
    a_in_got = a_in_ref.detach().clone().requires_grad_(True)

    mid_ref = combine(r_in_ref, s_in_ref, a_in_ref, n)
    y2_ref, inj2_ref = triton_mix(mid_ref, nw2_ref, dw2_ref, uw2_ref, iw2_ref, n, eps)
    mid_got = combine_with_next_norm(r_in_got, s_in_got, a_in_got, nw2_got, n, eps)
    y2_got, inj2_got, res2_got = triton_mix_with_residual(mid_got, nw2_got, dw2_got, uw2_got, iw2_got, n, eps)

    assert torch.equal(mid_got, mid_ref)
    assert torch.equal(y2_got, y2_ref)
    assert torch.equal(inj2_got, inj2_ref)

    gy2 = torch.randn_like(y2_ref)
    ginj2 = torch.randn_like(inj2_ref)
    gres2 = torch.randn_like(mid_ref)
    (y2_ref * gy2).sum().add((inj2_ref * ginj2).sum()).add((mid_ref * gres2).sum()).backward()
    (y2_got * gy2).sum().add((inj2_got * ginj2).sum()).add((res2_got * gres2).sum()).backward()
    assert torch.equal(r_in_got.grad, r_in_ref.grad)
    assert torch.equal(s_in_got.grad, s_in_ref.grad)
    assert torch.equal(a_in_got.grad, a_in_ref.grad)
    assert torch.equal(nw2_got.grad, nw2_ref.grad)
