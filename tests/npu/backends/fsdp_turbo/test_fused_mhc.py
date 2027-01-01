# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend NPU")
def test_mhc_premix_sinkhorn_forward_and_backward() -> None:
    from fsdp_turbo.ops.mhc.mhc_ascendc import mhc_pre_sinkhorn_premix

    # Duplicate mHC tiling registrations in the 910C image corrupted the mixing matrix at this V4.1 shape.
    torch.manual_seed(40410)
    batch, length, streams, width = 4, 1344, 4, 5120
    channels = 2 * streams + streams**2
    x = torch.randn(batch, length, streams, width, device="npu", dtype=torch.bfloat16)
    phi = torch.randn(channels, streams * width, device="npu") * 0.006
    alpha = torch.randn(3, device="npu") * 0.2
    bias = torch.randn(channels, device="npu") * 0.1
    premix = torch.randn(batch, length, streams, device="npu").sigmoid()
    inputs = [t.requires_grad_() for t in (x, phi, alpha, bias, premix)]
    mixed, post, residual, pre = mhc_pre_sinkhorn_premix(*inputs, sequence_tile_size=0)

    # Sinkhorn ends with column normalization, with epsilon 1e-6 in the denominator.
    column_sums = residual.detach().sum(dim=-2).cpu()
    torch.testing.assert_close(column_sums, torch.ones_like(column_sums), atol=1e-5, rtol=0)
    loss = mixed[..., 0].float().sum() + post[..., 0].sum() + residual[..., 0, 0].sum() + pre[..., 0].sum()
    grads = torch.autograd.grad(loss, inputs)
    for value in (mixed, post, residual, pre, *grads):
        assert torch.isfinite(value).all()

    # Only mixed depends on premix. Selecting channel zero makes its derivative exactly that input channel.
    torch.testing.assert_close(grads[-1].cpu(), x.detach()[..., 0].float().cpu(), atol=0, rtol=0)
