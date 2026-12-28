# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or not torch.cuda.is_bf16_supported(),
    reason="Requires a CUDA GPU with BF16 support",
)
@pytest.mark.parametrize(("topk", "scale"), [(1, None), (2, 0.9375)])
def test_qwen38_routed_reduction_weights_bf16_slots_in_fp32(monkeypatch, topk, scale):
    """Check the rounding boundary independently of the activation and two
    expert GEMMs."""
    pytest.importorskip("sglang")
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs

    rng = torch.Generator(device="cuda").manual_seed(4543)
    x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
    up = torch.randn(4, 256, 128, device="cuda", dtype=x.dtype, generator=rng) / 16
    down = torch.randn(4, 128, 128, device="cuda", dtype=x.dtype, generator=rng) / 16
    weights, indices = torch.rand(32, 4, device="cuda", generator=rng).softmax(1).topk(topk)
    args = (up, down, weights, indices.int())

    monkeypatch.setenv("RELAX_MOE_MCORE_WEIGHTED_ACTIVATION", "0")
    with use_context(create_context(ServerArgs(model_path="dummy"), role="scheduler")):
        # The no-combine API exposes each expert's unweighted BF16 down projection.
        slots = fused_experts_impl(x, *args, no_combine=True, filter_expert=False)
        expected = (slots.float() * weights.unsqueeze(-1)).sum(1)
        if scale is not None:
            expected *= scale

        monkeypatch.setenv("RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT", "1")
        actual = fused_experts_impl(x.clone(), *args, filter_expert=False, inplace=True, routed_scaling_factor=scale)
        torch.testing.assert_close(actual, expected.to(x.dtype), atol=0, rtol=0)
