# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check SGLang's fused MoE route capture with native CUDA buffers."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("backend", ["mxint4", "bf16"])
def test_fused_kernel_routes_reach_native_cache(
    sglang_cuda: None, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import BypassedTopKOutput, TopKConfig
    from sglang.srt.layers.moe.utils import RoutingMethodType
    from sglang.srt.runtime_context import get_parallel, get_resources
    from sglang.srt.state_capturer.base import BaseDeviceCache

    tokens, topk, layer_id = 3, 2, 1
    cache = BaseDeviceCache(max_batch_size=tokens, num_layers=2, topk_size=topk, device="cuda", name="routes")
    cache.buffer.fill_(-7)
    expected = torch.tensor([[5, 2], [3, 7], [6, 1]], dtype=torch.int16, device="cuda")
    x = torch.arange(tokens * 4, dtype=torch.bfloat16, device="cuda").reshape(tokens, 4)
    events = []

    def publish(*, layer_id: int, topk_indices: torch.Tensor) -> None:
        events.append("capture")
        cache.capture(layer_id=layer_id, topk_indices=topk_indices)

    # Only replace the external GEMM. The SGLang wrapper must supply the scratch
    # buffer and publish its contents to the strided int32 cache after the call.
    def kernel(**kwargs) -> torch.Tensor:
        events.append("kernel")
        output = kwargs["routing_replay_out"]
        assert output.shape == (tokens, topk) and output.device == x.device
        assert output.dtype == torch.int16 and output.is_contiguous()
        output.copy_(expected)
        if "output" in kwargs:
            kwargs["output"].copy_(x + 1)
        return x + 1

    config = TopKConfig(top_k=topk, num_expert_group=1, topk_group=1)
    dispatch = StandardDispatchOutput(
        hidden_states=x, hidden_states_scale=None, topk_output=BypassedTopKOutput(x, x, config)
    )
    layer = SimpleNamespace(
        layer_id=layer_id,
        routing_method_type=RoutingMethodType.Default,
        moe_ep_rank=0,
        w13_weight_packed=None,
        w13_weight_scale=None,
        w2_weight_packed=None,
        w2_weight_scale=None,
    )
    runner = MoeRunnerConfig(
        layer=layer,
        num_local_experts=8,
        num_experts=8,
        layer_id=layer_id,
        routed_scaling_factor=1.0,
        intermediate_size_per_partition=128,
        num_fused_shared_experts=0,
        routing_method_type=layer.routing_method_type,
    )
    with (
        get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
        get_resources().override(experts_capturer=SimpleNamespace(capture=publish)),
    ):
        if backend == "mxint4":
            from sglang.srt.layers.quantization.compressed_tensors.schemes import (
                compressed_tensors_w4a4_mxint4_moe as mxint4,
            )

            monkeypatch.setattr(mxint4, "trtllm_mxint4_block_scale_moe", kernel)
            scheme = SimpleNamespace(moe_runner_config=runner)
            result = mxint4.CompressedTensorsMxInt4MoE.apply_weights(scheme, layer, dispatch)
        else:
            from flashinfer import fused_moe
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmBf16MoeQuantInfo,
                fused_experts_none_to_flashinfer_trtllm_bf16,
            )

            monkeypatch.setattr(fused_moe, "trtllm_bf16_moe", kernel)
            quant = FlashInferTrtllmBf16MoeQuantInfo(
                gemm1_weights=None, gemm2_weights=None, global_num_experts=8, local_expert_offset=0
            )
            result = fused_experts_none_to_flashinfer_trtllm_bf16(dispatch, quant, runner)

    torch.testing.assert_close(result.hidden_states, x + 1)
    assert events == ["kernel", "capture"]
    torch.testing.assert_close(cache.buffer[:, 0], torch.full_like(cache.buffer[:, 0], -7))
    torch.testing.assert_close(cache.buffer[:, layer_id], expected.to(torch.int32))
