# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch

from tests.backends.sglang.weight_loading_utils import (
    load_triton_weights,
    packed_layer,
    reload_packed_weights,
    repack_method,
    triton_experts,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a CUDA GPU")
def test_mxfp4_triton_reload_cuda_graph_observes_updated_weights() -> None:
    with triton_experts("cuda") as (method, layer):
        # v1 stores dequantized BF16 weights in the layer parameters. Capture
        # a read of both allocations so even a stale-but-valid pointer fails.
        def forward() -> tuple[torch.Tensor, torch.Tensor]:
            return layer.w13_weight.float().sum(-1), layer.w2_weight.float().sum(-1)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            up, down = forward()
        for byte, exponent, value in [(0x44, 128, 4), (0x66, 126, 2)]:
            load_triton_weights(method, layer, byte, exponent)
            graph.replay()
            torch.testing.assert_close((up, down), forward(), rtol=0, atol=0)
            assert torch.all(up == value * 256)
            assert torch.all(down == -value * 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a CUDA GPU")
@pytest.mark.parametrize("backend", ["sm90", "deep_gemm", "megamoe"])
def test_mxfp4_reload_cuda_graph_observes_updated_weights(backend: str) -> None:
    method, layer = repack_method(backend), packed_layer("cuda")
    method.process_weights_after_loading(layer)

    def forward() -> torch.Tensor:
        if backend == "megamoe":
            weight, scale = layer.mega_l1_weights
        else:
            weight, scale = layer.w13_weight, layer.w13_weight_scale
        return weight.float().sum() + scale.float().sum() + layer.swiglu_alpha.sum() + layer.workspace.sum()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward()
    graph.replay()
    previous = result.clone()
    for value in (3, 5):
        reload_packed_weights(method, layer, value)
        method.process_weights_after_loading(layer)
        graph.replay()
        torch.testing.assert_close(result, forward())
        assert not torch.equal(result, previous)
        previous = result.clone()
