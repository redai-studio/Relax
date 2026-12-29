# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Verify compiled CUDA FLA causal_conv1d Triton kernels preserve outputs and
gradients across NB values."""

from __future__ import annotations

import importlib
import importlib.util
import os

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Compiled FLA causal_conv1d Triton kernels require CUDA",
)


def _reference_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    dy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    width = weight.shape[1]
    dim = weight.shape[0]
    x_ref = x.detach().cpu().float().requires_grad_()
    w_ref = weight.detach().cpu().float().requires_grad_()
    b_ref = bias.detach().cpu().float().requires_grad_()
    padded = F.pad(x_ref.transpose(1, 2), (width - 1, 0))
    y_ref = F.conv1d(padded, w_ref[:, None, :], b_ref, groups=dim).transpose(1, 2)
    dx_ref, dw_ref, db_ref = torch.autograd.grad(y_ref, (x_ref, w_ref, b_ref), dy.detach().cpu().float())
    return y_ref.detach(), dx_ref, dw_ref, db_ref


@pytest.mark.parametrize("length", [7, 65, 129])
def test_installed_fla_cuda_nb_preserves_forward_and_gradients(length: int) -> None:
    """Run the real compiled CUDA Triton kernels rather than CPU
    TRITON_INTERPRET."""
    assert os.environ.get("TRITON_INTERPRET") != "1", "Expected compiled CUDA Triton execution, not TRITON_INTERPRET"
    if importlib.util.find_spec("fla") is None:
        pytest.skip("fla is not installed")
    kernels = importlib.import_module("fla.modules.conv.triton.kernels")
    fwd = kernels.causal_conv1d_fwd_kernel.fn.fn
    bwd = kernels.causal_conv1d_bwd_kernel.fn.fn
    device = torch.device("cuda")
    torch.manual_seed(1)
    dim, width, block = 16, 4, 32
    chunks = (length + block - 1) // block
    x = torch.randn(1, length, dim, device=device)
    weight = torch.randn(dim, width, device=device)
    bias = torch.randn(dim, device=device)
    dy = torch.randn_like(x)
    results = []
    for nb in (1, 125, 128):
        y = torch.empty_like(x)
        shared = dict(
            x=x,
            weight=weight,
            cu_seqlens=None,
            initial_state=None,
            chunk_indices=None,
            B=1,
            T=length,
            stride_x_n=length * dim,
            stride_x_t=dim,
            stride_x_d=1,
            D=dim,
            W=width,
            BT=block,
            BW=4,
            BD=16,
            NB=nb,
            HAS_WEIGHT=True,
            HAS_BIAS=True,
            USE_INITIAL_STATE=False,
            IS_VARLEN=False,
        )
        fwd[(1, chunks, 1)](y=y, bias=bias, residual=None, ACTIVATION=None, HAS_RESIDUAL=False, **shared)
        dx = torch.empty_like(x)
        dw = torch.empty(chunks, dim, width, device=device)
        db = torch.empty(chunks, dim, device=device)
        bwd[(1, chunks, 1)](
            y=y,
            dht=None,
            dy=dy,
            dx=dx,
            dw=dw,
            db=db,
            stride_dy_n=length * dim,
            stride_dy_t=dim,
            stride_dy_d=1,
            stride_dx_n=length * dim,
            stride_dx_t=dim,
            stride_dx_d=1,
            ACTIVATION=None,
            USE_FINAL_STATE=False,
            **shared,
        )
        results.append((y, dx, dw, db))
    torch.cuda.synchronize()

    y_ref, dx_ref, dw_ref, db_ref = _reference_causal_conv1d(x, weight, bias, dy)
    y0, dx0, dw0, db0 = results[0]
    torch.testing.assert_close(y0.cpu(), y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dx0.cpu(), dx_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dw0.sum(dim=0).cpu(), dw_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(db0.sum(dim=0).cpu(), db_ref, rtol=1e-4, atol=1e-4)

    for result in results[1:]:
        for reference, actual in zip(results[0], result, strict=True):
            torch.testing.assert_close(reference, actual, rtol=0, atol=0)
