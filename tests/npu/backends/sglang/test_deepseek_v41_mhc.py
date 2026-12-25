# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import pytest
import torch


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend 910C NPU")
@pytest.mark.parametrize("rows", [4, 8, 16])
def test_deepseek_v41_fused_premix_matches_native(rows: int) -> None:
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_sinkhorn import premix

    generator = torch.Generator().manual_seed(1214)
    x = torch.randn(rows, 4, 5120, generator=generator).bfloat16().to("npu")
    x[0].zero_()
    fn = (torch.randn(24, 4 * 5120, generator=generator) * 0.01).to("npu")
    scale = torch.tensor([0.7, 0.5, 1.3], device="npu")
    base = torch.randn(24, generator=generator).to("npu")
    previous = torch.rand(rows, 4, generator=generator).to("npu")
    eps, rms_eps = 1e-6, 1e-6

    expected = mhc_pre_dpskv4(
        x, fn, scale, base, 4, 20, eps, rms_eps, impl="torch_native", pre_mix=previous, return_pre=True
    )
    actual = premix(x, fn, scale, base, eps, rms_eps, previous)
    # Preserve the previous sublayer's activation mix and the exact reduction order for the next sublayer.
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
