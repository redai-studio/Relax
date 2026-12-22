# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from relax.models.deepseekv41.thd.images import HostImagePatches, pack_image_inputs
from relax.models.deepseekv41.vision import (
    FrozenVisionInput,
    VisionAttention,
    VisionConfig,
    VisionInput,
    plan_vision_batches,
)


def test_bshd_accepts_text_only_batches_and_rejects_image_inputs() -> None:
    # With a multimodal dataset, text-only samples still carry a slot for image inputs.
    assert pack_image_inputs([None, {}], [3, 6], qkv_format="bshd", is_pipeline_first_stage=False) == {}

    image = {"image_grid_hws": torch.tensor([[1, 1]]), "image_spans": torch.tensor([[1, 4]])}
    with pytest.raises(ValueError, match="requires --qkv-format thd"):
        pack_image_inputs([None, image], [3, 6], qkv_format="bshd", is_pipeline_first_stage=False)


@torch.no_grad()
def test_tiled_vision_queries_still_attend_to_every_patch() -> None:
    config = VisionConfig(8, 1, 8, 1, 2, 10000.0, 3)
    attention = VisionAttention(config)
    # Uniform attention with identity value/output projections gives the
    # global image mean on every row, including the first query tile.
    attention.wqkv.weight.zero_()
    attention.wqkv.weight[-8:].copy_(torch.eye(8))
    attention.wqkv.bias.zero_()
    attention.wo.weight.copy_(torch.eye(8))
    attention.wo.bias.zero_()
    patches = torch.zeros(769, 8)
    patches[-1] = len(patches)
    cos = torch.ones(len(patches), 1, 4)
    torch.testing.assert_close(attention(patches, cos, torch.zeros_like(cos)), torch.ones_like(patches))


def test_frozen_image_span_preserves_row_order_and_text_gradients_across_shards(tmp_path: Path) -> None:
    config = VisionConfig(
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=20,
        num_hidden_layers=1,
        patch_size=2,
        rope_theta=10000.0,
        downsample_ratio=3,
    )
    reference = VisionInput(config, language_width=12).eval()
    for value, param in enumerate((reference.image_start, reference.image_end, reference.image_newline), start=1):
        torch.nn.init.constant_(param, value)
    weights = reference.state_dict()
    save_file(weights, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )

    # A 4x5 patch grid produces 2x2 aligned rows. Each output row has its own newline.
    patches = torch.randn(20, 3, 2, 2)
    with torch.no_grad():
        features = reference.aligner(reference.vision(patches, 4, 5), 4, 5)
        expected = torch.stack(
            [
                reference.image_start,
                features[0],
                features[1],
                reference.image_newline,
                features[2],
                features[3],
                reference.image_newline,
                reference.image_end,
            ]
        )

    frozen = FrozenVisionInput(str(tmp_path), asdict(config), 12)
    text = torch.randn(12, 1, 12, requires_grad=True)
    shards = [frozen.merge(text[i : i + 3], patches, [(4, 5)], [(2, 8)], i) for i in range(0, len(text), 3)]
    actual = torch.cat(shards)
    torch.testing.assert_close(actual[2:10, 0], expected)
    torch.testing.assert_close(actual[:2], text[:2])
    torch.testing.assert_close(actual[10:], text[10:])
    actual.sum().backward()
    expected_grad = torch.ones_like(text)
    expected_grad[2:10] = 0
    torch.testing.assert_close(text.grad, expected_grad)
    assert all(not param.requires_grad and param.grad is None for param in frozen.module.parameters())
    # Multiple images retain independent views until their worker is known.
    sample = {"pixel_values": patches, "image_grid_hws": torch.tensor([[4, 5]]), "image_spans": torch.tensor([[2, 8]])}
    first = {**sample, "pixel_values": -patches}
    packed = pack_image_inputs([first, None, sample], [12, 2, 12], qkv_format="thd", is_pipeline_first_stage=True)
    pixels = packed["pixel_values"]
    assert isinstance(pixels, HostImagePatches)
    assert pixels.images[1].data_ptr() == patches.data_ptr()
    other = frozen.merge(text, pixels, packed["image_grid_hws"], packed["image_spans"], 14)
    torch.testing.assert_close(other, actual)
    frozen.release()
    torch.testing.assert_close(frozen.merge(text, patches, [(4, 5)], [(2, 8)], 0), actual)


def test_vision_lookahead_keeps_same_grid_images_separate_across_microbatches() -> None:
    config = VisionConfig(16, 2, 20, 1, 2, 10000.0, 3)
    frozen = FrozenVisionInput("", asdict(config), language_width=12)
    frozen.module = VisionInput(config, language_width=12).eval().requires_grad_(False)
    for marker in (frozen.module.image_start, frozen.module.image_end, frozen.module.image_newline):
        marker.zero_()

    # The two images have the same shape but distinct pixels and reside on different shards.
    patches = torch.randn(20, 3, 2, 2)
    grid = torch.tensor([[4, 5]])
    samples = [
        None,
        {"image_grid_hws": grid, "image_spans": torch.tensor([[2, 8]]), "pixel_values": -patches},
        {"image_grid_hws": grid, "image_spans": torch.tensor([[14, 8]]), "pixel_values": patches},
    ]
    data = SimpleNamespace(
        offset=1,
        max_tokens_per_gpu=12,
        micro_batch_indices=[[0], [0], [1], [2]],
        dummy_micro_batch_offsets=set(),
        rollout_data={"total_lengths": [4, 24, 24], "multimodal_train_inputs": samples},
    )
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 1)
    assert not plan_vision_batches(data, 3, group, pp_size=1, patch_size=2)
    plans = plan_vision_batches(data, 3, group, pp_size=2, patch_size=2)
    assert data.offset == 1 and set(plans) == {2, 3}
    data.max_tokens_per_gpu = 7
    assert not plan_vision_batches(data, 3, group, pp_size=2, patch_size=2)
    text = torch.randn(12, 1, 12, requires_grad=True)
    expected = frozen.merge(text, patches, [(4, 5)], [(14, 8)], 12)
    first = frozen.merge(text, -patches, [(4, 5)], [(2, 8)], 12, group, plans.pop(2))
    assert first is text and plans[3].local
    actual = frozen.merge(text, patches, [(4, 5)], [(14, 8)], 12, group, plans.pop(3))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    expected_grad = torch.ones_like(text)
    expected_grad[2:10] = 0
    torch.testing.assert_close(text.grad, expected_grad)


def test_vision_replay_captures_actual_text_and_image_experts(monkeypatch):
    vl_routing = pytest.importorskip("sglang.srt.multimodal.dsv41.vl_routing", exc_type=ImportError)
    from sglang.srt.layers.moe import topk
    from sglang.srt.runtime_context import get_context

    # Exercise the actual CPU gate with opposite text and image selection biases.
    monkeypatch.setattr(vl_routing, "is_cuda", lambda: False)
    moe = SimpleNamespace(
        layer_id=3,
        config=SimpleNamespace(image_token_id=99),
        gate=SimpleNamespace(
            e_score_correction_bias=torch.tensor([4, 3, 2, 1.0]),
            e_score_correction_bias_vl=torch.tensor([1, 2, 3, 4.0]),
        ),
    )
    logits, tokens = torch.ones(2, 4), torch.tensor([7, 99])
    captured = {}
    monkeypatch.setattr(topk, "get_global_experts_capturer", lambda: SimpleNamespace(capture=captured.update))
    with get_context().override_server_args():
        moe.topk = topk.TopK(top_k=2, layer_id=moe.layer_id)
        actual = vl_routing.vision_topk(moe, logits, tokens)
        expected = torch.tensor([[0, 1], [3, 2]], dtype=torch.int32)
        assert captured["layer_id"] == 3
        torch.testing.assert_close(captured["topk_indices"], expected)
        torch.testing.assert_close(actual.topk_ids, expected)
        torch.testing.assert_close(actual.topk_weights, torch.full((2, 2), 0.5))

        moe.topk.topk_config.allow_routed_experts_capture = False
        captured.clear()
        vl_routing.vision_topk(moe, logits, tokens)
        assert not captured
