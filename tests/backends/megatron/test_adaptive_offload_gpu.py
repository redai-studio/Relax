# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.backends.megatron.adaptive_offload_ops import offload


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA correctness check")


@pytest.mark.parametrize("chunked", [False, True])
def test_direct_copies_survive_source_release_and_unused_prefetch(chunked):
    from relax.backends.megatron.adaptive_offload_dma import ChunkedDMA

    manager = SimpleNamespace(
        device=torch.device("cuda"),
        arena=SimpleNamespace(pool=torch.empty(16 << 20, pin_memory=True, dtype=torch.uint8)),
        stats=Counter(),
        d2h=torch.cuda.Stream(),
        h2d=torch.cuda.Stream(),
    )

    layers = [torch.nn.Sequential() for _ in range(3)]
    for layer in layers:
        layer.add_module("mlp", torch.nn.SiLU())
    with offload("cpu"):
        s = runtime.AdaptiveOffloadRuntime(manager, layers, 4 << 20, native_mok=True)
    if chunked:
        s.dma = {"d2h": ChunkedDMA(manager.d2h), "h2d": ChunkedDMA(manager.h2d)}
    results = []
    for batch in range(3):
        s.start_micro()
        for key in s.plan:
            x = torch.full((1024, 1024), batch * 10 + key[0], device="cuda", dtype=torch.bfloat16)
            s.finish(key, False, (x,))
            del x
            torch.empty((1024, 1024), device="cuda", dtype=torch.bfloat16).fill_(-1)
        s.prefetch(2)
        # Leave a prefetch unconsumed before reusing the same host storage.
        results.append(s.read((3, "mlp"))[0])
    for i, y in enumerate(results):
        assert (y == 10 * i + 3).all()
    assert manager.stats["d2h_bytes"] == 18 << 20
    assert manager.stats["h2d_bytes"] == 12 << 20


@pytest.mark.parametrize("grouped_experts", [False, True])
def test_saved_tensors_restore_gradients_after_reusing_dma_storage(grouped_experts):
    from relax.backends.megatron.checkpoint_saved_tensors import CheckpointActivationOffload

    class DecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attention = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Tanh())
            if grouped_experts:
                from transformer_engine.pytorch.module.grouped_linear import GroupedLinear

                self.mlp = GroupedLinear(2, 64, 128, bias=False, params_dtype=torch.bfloat16)
            else:
                self.mlp = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.SiLU())

        def forward(self, x):
            x = self.self_attention(x)
            return self.mlp(x, splits) if grouped_experts else self.mlp(x)

    splits = [32, 64]  # TE GroupedLinear passes the per-expert sizes to torch.split.
    layer = DecoderLayer().to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(96, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    params = (x, *layer.parameters())
    expected = layer(x)
    grad = torch.randn_like(expected)
    reference = torch.autograd.grad(expected, params, grad)

    manager = CheckpointActivationOffload(layer, capacity_bytes=2 << 20, layers=[])
    with offload("cpu"):
        s = runtime.AdaptiveOffloadRuntime(manager, [layer], 2 << 20, native_mok=True)
    actual = s.checkpoint(0, layer, (x,), lambda: pytest.fail("selected group unexpectedly recomputed"))
    gradients = torch.autograd.grad(actual, params, grad)
    assert s.count["read", "mlp"] == 1
    assert manager.stats["d2h_bytes"] == manager.stats["h2d_bytes"] > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, ref in zip(gradients, reference, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
