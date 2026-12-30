# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.backends.megatron import sm_metadata
from relax.backends.megatron.adaptive_offload_ops import offload


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA correctness check")


@pytest.mark.parametrize("chunked", [False, True])
def test_direct_copies_survive_source_release_and_unused_prefetch(chunked):
    from relax.backends.megatron.adaptive_offload_dma import ChunkedDMA

    manager = SimpleNamespace(
        device=torch.device("cuda"),
        pool=torch.empty(16 << 20, pin_memory=True, dtype=torch.uint8),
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

    manager = CheckpointActivationOffload(layer, capacity_bytes=2 << 20)
    with offload("cpu"):
        s = runtime.AdaptiveOffloadRuntime(manager, [layer], 2 << 20, native_mok=True)
    actual = s.checkpoint(0, layer, (x,), lambda: pytest.fail("selected group unexpectedly recomputed"))
    gradients = torch.autograd.grad(actual, params, grad)
    assert s.count["read", "mlp"] == 1
    assert manager.stats["d2h_bytes"] == manager.stats["h2d_bytes"] > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, ref in zip(gradients, reference, strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_sm_metadata_concurrent_producers(monkeypatch):
    monkeypatch.setenv("RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY", "0")
    device = torch.cuda.current_device()
    ready = Barrier(2)
    item = torch.Tensor.item

    def host_item(tensor):
        assert not tensor.is_cuda, "SM reads must bypass scalar DMA"
        # If producers share a slot, the second write destroys the first result.
        if tensor.is_pinned():
            ready.wait(timeout=30)
        return item(tensor)

    monkeypatch.setattr(torch.Tensor, "item", host_item)

    def read(start, dtype):
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            value = torch.full((), start, dtype=dtype, device=device)
            return [sm_metadata.read_int(value.add_(1), "qsa") for _ in range(16)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        negative = pool.submit(read, -32, torch.int32)
        large = pool.submit(read, 1 << 40, torch.int64)
        assert negative.result() == list(range(-31, -15))
        assert large.result() == [(1 << 40) + i for i in range(1, 17)]


@pytest.mark.parametrize("dma_only", [False, True])
def test_selected_offsets_on_producer_stream(monkeypatch, dma_only):
    monkeypatch.setenv("RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY", str(int(dma_only)))
    if dma_only:
        monkeypatch.setattr(sm_metadata, "_kernel", lambda: pytest.fail("Unexpected SM transfer"))
    with torch.cuda.stream(torch.cuda.Stream()):
        mask = torch.tensor([[False, True, False], [True, True, False]], device="cuda")
        offsets = sm_metadata.selected_offsets(mask, "deepep")
        torch.testing.assert_close(offsets, torch.tensor([1, 3, 4], device="cuda"))
        assert sm_metadata.selected_offsets(mask.zero_(), "deepep").numel() == 0
