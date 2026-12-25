# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CUDA Triton bitwise parity and edge-case tests for MXFP4 fake-QAT STE."""

from __future__ import annotations

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for Triton MXFP4 verification")


def _bits_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.float32:
        return tensor.contiguous().view(torch.int32)
    return tensor.contiguous().view(torch.int16)


@pytest.mark.parametrize("shape", [(1, 32), (7, 96), (128, 3584), (64, 3072), (0, 32)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_mxfp4_fake_qat_triton_matches_eager_bitwise(shape: tuple[int, int], dtype: torch.dtype) -> None:
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from relax.backends.megatron.fake_qat_mxfp4 import _mxfp4_fake_quantize_eager, mxfp4_fake_quantize_tensor

    torch.manual_seed(17)
    weight = torch.randn(shape, device="cuda", dtype=dtype)
    expected = _mxfp4_fake_quantize_eager(weight, block_size=32)
    actual = mxfp4_fake_quantize_tensor(weight)
    assert actual.dtype == dtype
    assert actual.shape == shape
    assert torch.equal(_bits_view(actual), _bits_view(expected))


def test_mxfp4_fake_qat_triton_strided_extremes_and_ste() -> None:
    pytest.importorskip("triton")
    pytest.importorskip("megatron.core")
    from relax.backends.megatron.fake_qat_mxfp4 import (
        _mxfp4_fake_quantize_eager,
        mxfp4_fake_quant_ste,
        mxfp4_fake_quantize_tensor,
    )

    device = torch.device("cuda")
    # Row-sliced and transposed non-contiguous views.
    base = torch.randn((256, 512), device=device, dtype=torch.bfloat16)
    for view in (base[:, :256], base[:128, :128].T):
        expected = _mxfp4_fake_quantize_eager(view, block_size=32)
        actual = mxfp4_fake_quantize_tensor(view)
        assert torch.equal(_bits_view(actual), _bits_view(expected))

    # Extremes including -0.0, sub-clamped magnitudes, boundaries, and negatives quantized to -0.0.
    extremes = torch.zeros((4, 64), device=device, dtype=torch.bfloat16)
    extremes[0, :] = -0.0
    extremes[1, :5] = torch.tensor([1e-30, 1e30, 6e37, -1e-38, torch.finfo(torch.bfloat16).max], device=device)
    extremes[2, :16] = torch.tensor(
        [-5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, -1e-20, 0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        device=device,
    )
    extremes[3, 0] = -1e-38
    extremes[3, 1] = 1.0
    actual_ext = mxfp4_fake_quantize_tensor(extremes)
    expected_ext = _mxfp4_fake_quantize_eager(extremes, block_size=32)
    # Bitwise identity holds even where BF16 max rounds up past finfo.max to +inf;
    # all non-overflowing entries remain strictly finite.
    assert torch.equal(_bits_view(actual_ext), _bits_view(expected_ext))
    assert torch.isfinite(actual_ext[0]).all()
    assert torch.isfinite(actual_ext[1, :4]).all()
    assert torch.isfinite(actual_ext[2:]).all()

    # Non-32 block_size falls back cleanly to eager.
    fallback_w = torch.randn((4, 64), device=device, dtype=torch.bfloat16)
    assert torch.equal(
        _bits_view(mxfp4_fake_quantize_tensor(fallback_w, block_size=16)),
        _bits_view(_mxfp4_fake_quantize_eager(fallback_w, block_size=16)),
    )

    # STE passes gradient straight through and preserves main_grad attribute.
    param = torch.nn.Parameter(torch.randn((64, 128), device=device, dtype=torch.bfloat16))
    main_grad = torch.zeros_like(param)
    param.main_grad = main_grad
    out = mxfp4_fake_quant_ste(param)
    assert out.main_grad is main_grad
    grad = torch.randn_like(out)
    out.backward(grad)
    assert param.grad is not None
    assert torch.equal(param.grad, grad)
