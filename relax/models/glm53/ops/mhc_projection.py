# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Backward for the mHC projection on checkpoint replay."""

import torch
import triton
import triton.language as tl


@triton.jit
def _projection_grad(
    X, W, R, DP, DR, A, B, DX, M, N: tl.constexpr, P: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr
):
    i = tl.program_id(0) * TM + tl.arange(0, TM)
    j = tl.program_id(1) * TN + tl.arange(0, TN)
    mask = (i[:, None] < M) & (j[None, :] < N)
    # P = streams * (streams + 2). Small projections fit in a single dot.
    dx = tl.zeros((TM, TN), dtype=tl.float32)
    for start in range(0, P, 32):
        k = start + tl.arange(0, 32)
        dp = tl.load(DP + i[:, None] * P + k[None, :], (i[:, None] < M) & (k[None, :] < P), 0.0)
        w = tl.load(W + k[:, None] * N + j[None, :], (k[:, None] < P) & (j[None, :] < N), 0.0)
        dx = tl.dot(dp, w, dx, input_precision="ieee")
    inv = tl.load(R + i, i < M, 0.0)
    dr = tl.load(DR + i, i < M, 0.0)
    off = i[:, None] * N + j[None, :]
    x = tl.load(X + off, mask, 0.0).to(tl.float32)
    result = dx - x * (dr * inv * inv * inv / N)[:, None]
    # Match the BF16 projection gradient before adding the two other branches.
    a = tl.load(A + off, mask, 0.0).to(tl.float32)
    b = tl.load(B + off, mask, 0.0).to(tl.float32)
    result = result.to(tl.bfloat16).to(tl.float32) + a + b
    tl.store(DX + off, result, mask)


class ReplayMHCProjection(torch.autograd.Function):
    """Reattach the saved projection and inverse RMS to the replayed inputs."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        proj, inv = cache
        ctx.save_for_backward(x, weight, inv)
        return proj, inv, x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(
        ctx, dp: torch.Tensor, dr: torch.Tensor, aggregate: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, weight, inv = ctx.saved_tensors
        m, n = x.shape
        dp = dp.contiguous()
        with torch.autocast(device_type="cuda", enabled=False):
            dw = torch.mm(dp.t(), x.float())
        dx = torch.empty_like(x)
        _projection_grad[(triton.cdiv(m, 16), triton.cdiv(n, 128))](
            x,
            weight,
            inv,
            dp,
            dr.contiguous(),
            aggregate.contiguous(),
            residual.contiguous(),
            dx,
            m,
            n,
            weight.shape[0],
            16,
            128,
            num_warps=4,
        )
        return dx, dw, None
