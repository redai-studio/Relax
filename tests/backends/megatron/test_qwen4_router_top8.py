# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and Triton")
@pytest.mark.parametrize(("experts", "sorted", "sparse"), [(256, False, False), (256, True, False), (272, True, True)])
def test_top8_order_and_gradient(experts: int, sorted: bool, sparse: bool) -> None:
    """Ties at the cutoff and empty physical routes must retain CUDA topk's order."""
    from relax.models.qwen3_8.ops.router_top8 import select_top8

    generator = torch.Generator(device="cuda").manual_seed(166)
    x = torch.randn(4096, experts, device="cuda", generator=generator)
    if sparse:
        x = torch.zeros_like(x).scatter_(1, x.topk(8).indices, 0.125)
        x[1, :200] = 0
    else:
        x[1].round_()
    x[0].zero_()
    x.requires_grad_()
    values, indices = select_top8(x, sorted=sorted, sparse=sparse)
    expected, expected_indices = torch.topk(x, 8, dim=1, sorted=sorted)
    assert torch.equal(indices, expected_indices)
    assert torch.equal(values, expected)
    grad = torch.randn(values.shape, device=x.device, generator=generator)
    assert torch.equal(torch.autograd.grad(values, x, grad)[0], torch.autograd.grad(expected, x, grad)[0])
