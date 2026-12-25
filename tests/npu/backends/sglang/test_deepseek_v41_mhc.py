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


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend 910C NPU")
@torch.inference_mode()
def test_deepseek_v41_decode_replays_new_residual_and_mixing_weights() -> None:
    from sgl_kernel_npu.operators.hyper_conn import mhc_pre_dpskv4
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post_torch
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_decode import finish, prepare

    generator = torch.Generator().manual_seed(1214)
    x = torch.randn(8, 4, 5120, generator=generator).bfloat16().to("npu")
    fn = (torch.randn(24, 4 * 5120, generator=generator) * 0.01).to("npu")
    scale = torch.tensor([0.7, 0.5, 1.3], device="npu")
    base = torch.randn(24, generator=generator).to("npu")
    previous = torch.rand(8, 4, generator=generator).to("npu")
    output = torch.randn(8, 5120, generator=generator).bfloat16().to("npu")

    def sublayer() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        activation, pending = prepare(x, fn, scale, base, 1e-6, 1e-6, previous)
        return activation, finish(output, pending), pending.pre

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        sublayer()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        captured = sublayer()

    # The auxiliary stream must consume this replay's residual and freshly loaded weights.
    x.neg_()
    fn.mul_(0.5)
    previous[:, 0].zero_()
    graph.replay()
    torch.npu.synchronize()
    activation, post, coupling, pre = mhc_pre_dpskv4(
        x, fn, scale, base, 4, 20, 1e-6, 1e-6, impl="torch_native", pre_mix=previous, return_pre=True
    )
    expected = activation, post_torch(output, x, post, coupling), pre
    for got, want in zip(captured, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
