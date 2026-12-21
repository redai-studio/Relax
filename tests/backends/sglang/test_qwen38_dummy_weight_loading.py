# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the actual Qwen3.8 projection loader across CUDA graph capture."""

from collections.abc import Iterator

import pytest
import torch

from tests.backends.sglang.weight_loading_utils import qwen38_model


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")


@pytest.fixture(autouse=True)
def dummy_load() -> Iterator[None]:
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(load_format="dummy"):
        yield


def test_qwen38_offloaded_weights_remain_unfused_on_cuda_host() -> None:
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights

    # A CUDA-capable process reaches the offload check in the fused projection hook.
    model = qwen38_model("cpu")
    initialize_dummy_weights(model)
    post_load_weights(model)
    gdn = model.gdn
    qkvz = gdn.in_proj_qkvz.weight.detach()
    ba = gdn.in_proj_ba.weight.detach()
    qkvz.fill_(2)
    ba.fill_(3)
    model._finalize_fused_in_proj()

    # SGLang v1 must leave offloaded weights separate. A derived packed
    # buffer on the CPU would not be moved by the offloader.
    assert gdn._fused_in_proj_weight is None
    assert gdn.in_proj_qkvz.weight.data_ptr() == qkvz.data_ptr()
    assert gdn.in_proj_ba.weight.data_ptr() == ba.data_ptr()
    x = torch.ones((2, 4), dtype=torch.bfloat16)
    assert torch.all(gdn.in_proj_qkvz(x) == 8)
    assert torch.all(gdn.in_proj_ba(x) == 12)


def test_qwen38_dummy_graph_reads_reloaded_projection() -> None:
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights

    model = qwen38_model("cuda")
    initialize_dummy_weights(model)
    post_load_weights(model)
    gdn = model.gdn
    x = torch.ones((2, 4), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.nn.functional.linear(x, gdn._fused_in_proj_weight)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = torch.nn.functional.linear(x, gdn._fused_in_proj_weight)
    pointer = gdn._fused_in_proj_weight.data_ptr()
    with torch.no_grad():
        gdn.in_proj_qkvz.weight.fill_(2)
        gdn.in_proj_ba.weight.fill_(3)
    model._finalize_fused_in_proj()
    graph.replay()
    torch.cuda.synchronize()
    assert pointer == gdn._fused_in_proj_weight.data_ptr()
    assert pointer == gdn.in_proj_qkvz.weight.data_ptr()
    assert torch.equal(gdn._fused_in_proj_weight[:8], gdn.in_proj_qkvz.weight)
    assert torch.equal(output[:, :8], torch.full_like(output[:, :8], 8))
    assert torch.equal(output[:, 8:], torch.full_like(output[:, 8:], 12))


def test_qwen38_late_projection_fusion_reproduces_stale_graph() -> None:
    from sglang.srt.model_loader.weight_utils import initialize_dummy_weights

    model = qwen38_model("cuda")
    initialize_dummy_weights(model)
    gdn = model.gdn
    x = torch.ones((2, 4), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            gdn.in_proj_qkvz(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Reproduce the original dummy loader: capture before load_weights first
    # establishes fused storage. Hold the old allocation as a graph would.
    old_storage = gdn.in_proj_qkvz.weight.detach()
    with torch.cuda.graph(graph):
        output = gdn.in_proj_qkvz(x)
    expected_dummy = torch.nn.functional.linear(x, old_storage)
    model._finalize_fused_in_proj()
    with torch.no_grad():
        gdn.in_proj_qkvz.weight.fill_(2)
    graph.replay()
    torch.cuda.synchronize()
    assert old_storage.data_ptr() != gdn.in_proj_qkvz.weight.data_ptr()
    assert torch.equal(output, expected_dummy)
    assert not torch.equal(output, gdn.in_proj_qkvz(x))
