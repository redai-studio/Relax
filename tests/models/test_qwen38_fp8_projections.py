# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU checks for packed Qwen3.8 projections and FP8 gradient order."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires one CUDA GPU with FP8 support")
@pytest.mark.parametrize("head2", [False, True], ids=["prefix-copy", "two-plane"])
@pytest.mark.parametrize(
    "sizes,axes",
    [
        pytest.param((5120, 3072, 24, 24), (1, 32), id="gdn"),
        pytest.param((3072, 3072, 256, 256), (32, 1, 1), id="qsa"),
    ],
)
def test_qwen38_fp8_projections_preserve_logical_order(
    sizes: tuple[int, ...], axes: tuple[int, ...], head2: bool
) -> None:
    from transformer_engine.common.recipe import Float8CurrentScaling, Format
    from transformer_engine.pytorch.quantization import get_fp8_te_dtype, is_fp8_available
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer, Float8Tensor

    from relax.models.qwen3_8.fp8.projection_join import _ProjectionSplit

    if not is_fp8_available():
        pytest.skip("Transformer Engine requires an FP8-capable GPU")

    recipe = Float8CurrentScaling(fp8_format=Format.HYBRID)
    dtype = get_fp8_te_dtype(recipe, fprop_tensor=False)
    logical = torch.arange(32 * sum(sizes), device="cuda").remainder(251).to(torch.bfloat16).view(32, 1, -1)
    quantizer = Float8CurrentScalingQuantizer(dtype, device=logical.device)
    expected = logical.view(*axes, -1).split(sizes, dim=-1)
    if head2:
        # The first plane holds every row of QKV (GDN) or Q (QSA) before the remaining columns.
        first, rest = logical[..., : sizes[0]], logical[..., sizes[0] :]
        mixed = torch.cat((first.flatten(), rest.flatten())).view_as(logical)
    else:
        mixed = logical.detach()
    mixed.requires_grad_()
    parts = _ProjectionSplit.apply(mixed, sizes, quantizer, head2)
    assert parts[0].is_contiguous()
    for actual, reference in zip(parts, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    # The fourth branch sets the joint amax to 56, making the E5M2 scale exactly 1024.
    gradients = tuple(
        ((torch.arange(part.numel(), device="cuda") % 15 - 7) * (2**i)).to(torch.bfloat16).view_as(part)
        for i, part in enumerate(expected)
    )
    (actual_grad,) = torch.autograd.grad(parts, mixed, gradients)
    reference_grad = quantizer(torch.cat(gradients, dim=-1).reshape_as(logical))
    assert isinstance(actual_grad, Float8Tensor)
    torch.testing.assert_close(
        actual_grad.get_metadata()["fp8_scale_inv"].reshape(()),
        reference_grad.get_metadata()["fp8_scale_inv"].reshape(()),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(actual_grad.dequantize(), reference_grad.dequantize(), rtol=0, atol=0)
