# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Single-GPU CUDA parity tests for HyperConnection Triton fusions."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _assert_bf16_close(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert torch.isfinite(actual).all(), f"{name} contains non-finite values"
    a, b = actual.float(), expected.float()
    rel_l2 = (a - b).norm() / b.norm().clamp_min(1e-12)
    assert rel_l2 < 5e-3, f"{name} relative L2 error too high: {rel_l2:.6f}"
    torch.testing.assert_close(a, b, atol=8e-3, rtol=4e-2)


def _autograd_graph_contains_tensor(root_fn, target: torch.Tensor) -> bool:
    seen: set[int] = set()
    stack = [root_fn] if root_fn is not None else []
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        if getattr(fn, "variable", None) is target:
            return True
        for nxt, _ in getattr(fn, "next_functions", ()):
            if nxt is not None:
                stack.append(nxt)
    return False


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
    torch.testing.assert_close(out, out_ref, rtol=0.0, atol=0.0)

    out_ref.backward(go)
    torch.testing.assert_close(r.grad, r_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(y.grad.float(), y_ref.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a.grad, a_ref.grad, rtol=1e-2, atol=1e-2)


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

    # Build the unfused reference explicitly, independent of triton_mix dispatch.
    normed = hc_triton_mix.grouped_rms_norm(x1, nw1, c, 1e-6)
    down = hc_triton_mix.hc_scale_silu(F.linear(normed, dw1), 1.0 / n)
    bi1 = hc_triton_mix.hc_mix_and_reduce(F.linear(down, uw1), normed, n)
    inj1 = 2.0 * torch.sigmoid(F.linear(normed, iw1).float() / n) if with_inject else None
    if with_inject:
        torch.autograd.backward((bi1, inj1), (g_bi, g_inj))
    else:
        bi1.backward(g_bi)

    x2 = x_base.clone().requires_grad_()
    nw2 = nw_base.clone().requires_grad_()
    dw2 = dw_base.clone().requires_grad_()
    uw2 = uw_base.clone().requires_grad_()
    iw2 = iw_base.clone().requires_grad_() if iw_base is not None else None

    orig_fused = hc_triton_mix._FusedTritonMix
    fused_calls = 0

    class _TrackFused:
        @staticmethod
        def apply(*args, **kwargs):
            nonlocal fused_calls
            fused_calls += 1
            return orig_fused.apply(*args, **kwargs)

    with monkeypatch.context() as ctx_patch:
        ctx_patch.setattr(hc_triton_mix, "_FusedTritonMix", _TrackFused)
        bi2, inj2 = hc_triton_mix.triton_mix(x2, nw2, dw2, uw2, iw2, n, 1e-6)
    assert fused_calls == 1
    if with_inject:
        torch.autograd.backward((bi2, inj2), (g_bi, g_inj))
    else:
        bi2.backward(g_bi)

    if with_inject:
        _assert_bf16_close(bi2, bi1, "block_input")
        _assert_bf16_close(inj2, inj1, "inject")
    else:
        torch.testing.assert_close(bi2, bi1, rtol=0.0, atol=0.0)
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
        _assert_bf16_close(actual, expected, f"grad_{name}")


@pytest.mark.parametrize("trainable", ["inject", "up"])
def test_hc_triton_mix_inject_only_backward_cuda(trainable: str):
    from relax.models.qwen3_8.ops import hc_triton_mix
    from relax.models.qwen3_8.ops.hc_fused_mix import gated_residual_mix

    torch.manual_seed(67)
    m, n, c, rank = 16, 4, 64, 16
    width = n * c
    x = torch.randn(m, 1, width, device="cuda", dtype=torch.bfloat16)
    nw = torch.randn(width, device="cuda", dtype=x.dtype) * 0.1
    dw = torch.randn(rank, width, device="cuda", dtype=x.dtype) * 0.02
    uw = torch.randn(width, rank, device="cuda", dtype=x.dtype) * 0.02
    iw = torch.randn(n, width, device="cuda", dtype=x.dtype) * 0.02
    weight = (iw if trainable == "inject" else uw).requires_grad_()
    args = (x, nw, dw, uw, iw, n, 1e-6)
    ref_y, ref_inj = gated_residual_mix(*args)
    grad = torch.randn_like(ref_inj)
    # The eager injection has no edge to up_weight. Give that edge a zero cotangent.
    (expected,) = torch.autograd.grad((ref_inj * grad).sum() + 0.0 * ref_y.sum(), weight)

    _, inj = hc_triton_mix.triton_mix(*args)
    with patch.object(
        hc_triton_mix, "_fused_triton_mix_backward_impl", wraps=hc_triton_mix._fused_triton_mix_backward_impl
    ) as backward:
        (actual,) = torch.autograd.grad(inj, weight, grad)
    assert backward.call_args.args[1] is None
    assert backward.call_args.args[2] is not None
    _assert_bf16_close(actual, expected, f"grad_{trainable}")


def test_hc_triton_mix_empty_residual_backward_cuda():
    from relax.models.qwen3_8.ops.hc_triton_mix import triton_mix_with_residual

    n, width, rank = 4, 256, 16
    inputs = [
        torch.zeros(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for shape in ((0, 1, width), (width,), (rank, width), (width, rank), (n, width))
    ]
    y, inj, residual = triton_mix_with_residual(*inputs, n, 1e-6)
    grads = torch.autograd.grad(y.sum() + inj.sum() + residual.sum(), inputs)
    for actual, value in zip(grads, inputs):
        torch.testing.assert_close(actual, torch.zeros_like(value), rtol=0, atol=0)


def test_hc_combine_with_next_norm_masked_width_cuda():
    from relax.models.qwen3_8.ops.hc_combine import combine_with_next_norm
    from relax.models.qwen3_8.ops.hc_triton_mix import consume_prefused_norm

    torch.manual_seed(73)
    m, n, c, eps = 16, 4, 2560, 1e-6
    residual = torch.randn(m, 1, n * c, device="cuda", dtype=torch.bfloat16)
    output = torch.randn(m, 1, c, device="cuda", dtype=residual.dtype)
    inject = torch.rand(m, 1, n, device="cuda", dtype=torch.float32)
    weight = torch.randn(n * c, device="cuda", dtype=residual.dtype) * 0.1
    combined = combine_with_next_norm(residual, output, inject, weight, n, eps)
    prefused = consume_prefused_norm(combined, weight, eps)
    assert prefused is not None
    normed, rstd = prefused

    streams = residual.float().reshape(m, n, c) + inject.reshape(m, n, 1) * output.float()
    rounded = streams.to(residual.dtype)
    expected_rstd = torch.rsqrt(rounded.float().square().mean(-1) + eps)
    expected_norm = rounded.float() * expected_rstd.unsqueeze(-1) * (1.0 + weight.float().reshape(n, c))
    assert torch.isfinite(combined).all() and torch.isfinite(rstd).all()
    torch.testing.assert_close(combined, rounded.reshape_as(residual), rtol=0, atol=0)
    torch.testing.assert_close(rstd, expected_rstd, rtol=1e-5, atol=1e-6)
    _assert_bf16_close(normed, expected_norm.reshape(m, n * c).to(residual.dtype), "prefused norm")


def test_hc_fused_residual_add_and_combine_norm_bit_exact_cuda(monkeypatch):
    from relax.models.qwen3_8.ops import hc_triton_mix
    from relax.models.qwen3_8.ops.hc_combine import combine, combine_with_next_norm
    from relax.models.qwen3_8.ops.hc_triton_mix import triton_mix, triton_mix_with_residual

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
    torch.testing.assert_close(y_got, y_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(inj_got, inj_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_got, out_ref, rtol=0.0, atol=0.0)

    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_got.backward(grad_out)
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(nw_got.grad, nw_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(dw_got.grad, dw_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(uw_got.grad, uw_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(iw_got.grad, iw_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(sub_got.grad, sub_ref.grad, rtol=0.0, atol=0.0)

    # 2. combine_with_next_norm -> triton_mix_with_residual handoff actually hits
    #    the prefused cache (no _grouped_rms_norm_fwd fallback), is bit-exact,
    #    and triggers nw2_got's AccumulateGrad hook strictly once.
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

    acc_hook_calls = 0

    def _count_accumulate(_tensor: torch.Tensor) -> None:
        nonlocal acc_hook_calls
        acc_hook_calls += 1

    hook_handle = nw2_got.register_post_accumulate_grad_hook(_count_accumulate)
    try:
        mid_got = combine_with_next_norm(r_in_got, s_in_got, a_in_got, nw2_got, n, eps)
        assert hc_triton_mix._prefused_norm_slot.get() is not None
        assert not _autograd_graph_contains_tensor(mid_got.grad_fn, nw2_got)

        def _forbid_norm_fwd(*_args, **_kwargs):
            pytest.fail("Prefused combine+RMSNorm cache missed and fell back to _grouped_rms_norm_fwd")

        with monkeypatch.context() as ctx_patch:
            ctx_patch.setattr(hc_triton_mix, "_grouped_rms_norm_fwd", _forbid_norm_fwd)
            y2_got, inj2_got, res2_got = triton_mix_with_residual(mid_got, nw2_got, dw2_got, uw2_got, iw2_got, n, eps)
        assert hc_triton_mix._prefused_norm_slot.get() is None

        torch.testing.assert_close(mid_got, mid_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(y2_got, y2_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(inj2_got, inj2_ref, rtol=0.0, atol=0.0)

        gy2 = torch.randn_like(y2_ref)
        ginj2 = torch.randn_like(inj2_ref)
        gres2 = torch.randn_like(mid_ref)
        (y2_ref * gy2).sum().add((inj2_ref * ginj2).sum()).add((mid_ref * gres2).sum()).backward()
        (y2_got * gy2).sum().add((inj2_got * ginj2).sum()).add((res2_got * gres2).sum()).backward()
    finally:
        hook_handle.remove()

    assert acc_hook_calls == 1
    torch.testing.assert_close(r_in_got.grad, r_in_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_in_got.grad, s_in_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(a_in_got.grad, a_in_ref.grad, rtol=0.0, atol=0.0)
    torch.testing.assert_close(nw2_got.grad, nw2_ref.grad, rtol=0.0, atol=0.0)
