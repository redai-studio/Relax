# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise installed position metadata and Bridge methods on CPU."""

from types import MethodType, SimpleNamespace

import torch
from megatron.core.fusions import framework_position_fusion as fusion


def test_geometry_preserves_merge_order_and_bilinear_corners(monkeypatch):
    # A 2x2 learned grid sampled at the four corners is exactly the identity.
    model = SimpleNamespace(spatial_merge_size=2, num_grid_per_side=2)
    indices, weights = fusion.vision_interpolation_metadata(model, [(1, 2, 2)], torch.device("cpu"), torch.float32)
    embedding = torch.arange(4, dtype=torch.float32).reshape(4, 1).requires_grad_()
    actual = fusion._interpolate(embedding[indices], weights)
    torch.testing.assert_close(actual[:, 0], torch.tensor([0.0, 1.0, 2.0, 3.0]), rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(embedding.grad, torch.ones_like(embedding), rtol=0, atol=0)
    coords = fusion.vision_rotary_positions(model, [(2, 2, 4)], torch.device("cpu"))
    frame = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]])
    torch.testing.assert_close(coords, frame.repeat(2, 1), rtol=0, atol=0)


def test_geometry_cache_evicts_and_recomputes_without_changing_values(monkeypatch):
    # Each grid fits, but their combined geometry exceeds the budget.
    monkeypatch.setattr(fusion, "_CACHE_BYTES", 1024)
    model = SimpleNamespace(spatial_merge_size=2, num_grid_per_side=8)
    linspace = torch.linspace
    calls = []

    def tracked_linspace(*args, **kwargs):
        calls.append(args)
        return linspace(*args, **kwargs)

    monkeypatch.setattr(torch, "linspace", tracked_linspace)
    expected = fusion.vision_interpolation_metadata(model, [(1, 2, 4)], torch.device("cpu"), torch.float32)
    assert len(calls) == 2
    fusion.vision_interpolation_metadata(model, [(1, 2, 4)], torch.device("cpu"), torch.float32)
    assert len(calls) == 2, "Repeated geometry should reuse the cache"
    fusion.vision_interpolation_metadata(model, [(1, 4, 4)], torch.device("cpu"), torch.float32)
    assert len(calls) == 4
    actual = fusion.vision_interpolation_metadata(model, [(1, 2, 4)], torch.device("cpu"), torch.float32)
    assert len(calls) == 6, "Evicted geometry must be recomputed"
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)


def test_geometry_cache_respects_changes_to_default_dtype():
    original_dtype = torch.get_default_dtype()
    model = SimpleNamespace(spatial_merge_size=2, num_grid_per_side=48)
    try:
        torch.set_default_dtype(torch.float32)
        fusion.vision_interpolation_metadata(model, [(1, 44, 44)], torch.device("cpu"), torch.bfloat16)
        torch.set_default_dtype(torch.float64)
        actual = fusion.vision_interpolation_metadata(model, [(1, 44, 44)], torch.device("cpu"), torch.bfloat16)
        fresh_model = SimpleNamespace(spatial_merge_size=2, num_grid_per_side=48)
        expected = fusion.vision_interpolation_metadata(
            fresh_model, [(1, 44, 44)], torch.device("cpu"), torch.bfloat16
        )
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
    finally:
        torch.set_default_dtype(original_dtype)


def test_vision_interpolation_preserves_values_gradients_and_weight_refresh(monkeypatch):
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model import Qwen3VLVisionModel

    torch.manual_seed(12)
    model = SimpleNamespace(
        spatial_merge_size=2,
        config=SimpleNamespace(spatial_merge_size=2),
        num_grid_per_side=8,
        pos_embed=torch.nn.Embedding(64, 4),
    )
    model._framework_pos_embed_interpolate = MethodType(Qwen3VLVisionModel._framework_pos_embed_interpolate, model)
    grid = torch.tensor([[1, 4, 6], [2, 2, 4]])
    grad = torch.randn(40, 4)
    for _ in range(2):
        monkeypatch.setattr(fusion, "ENABLED", False)
        reference = Qwen3VLVisionModel.fast_pos_embed_interpolate(model, grid)
        expected_grad = torch.autograd.grad(reference, model.pos_embed.weight, grad)[0]
        monkeypatch.setattr(fusion, "ENABLED", True)
        actual = Qwen3VLVisionModel.fast_pos_embed_interpolate(model, grid)
        actual_grad = torch.autograd.grad(actual, model.pos_embed.weight, grad)[0]
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        with torch.no_grad():
            model.pos_embed.weight.add_(1)


def test_vision_packed_lengths_are_host_integers():
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model import Qwen3VLVisionModel

    packed = Qwen3VLVisionModel.build_packed_seq_params(None, torch.tensor([[1, 4, 6], [2, 2, 4]]))
    assert type(packed.max_seqlen_q) is int
    assert type(packed.max_seqlen_kv) is int
    assert packed.max_seqlen_q == packed.max_seqlen_kv == 24
    torch.testing.assert_close(packed.cu_seqlens_q, torch.tensor([0, 24, 32, 40], dtype=torch.int32))
