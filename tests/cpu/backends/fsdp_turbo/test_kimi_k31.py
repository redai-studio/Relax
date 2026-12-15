# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from relax.backends.fsdp_turbo.kimi_k31 import compact_image_tokens
from relax.backends.fsdp_turbo.kimi_k31_weights import load_kimi_shards, unpack_mxfp4
from relax.backends.fsdp_turbo.model_utils import sft_microbatch_loss, sft_microbatch_nll_stats


def test_adjacent_images_keep_one_marker_each() -> None:
    grid = torch.tensor([[1, 2, 4], [1, 6, 2]])
    ids = torch.tensor([1, 9, 9, 9, 9, 9, 2])
    torch.testing.assert_close(compact_image_tokens(ids, grid, 9, (2, 2)), torch.tensor([1, 9, 9, 2]))
    with pytest.raises(ValueError, match="Non-contiguous"):
        compact_image_tokens(torch.tensor([9, 1, 9, 9, 9, 9]), grid, 9, (2, 2))


class _ImageModel(nn.Module):
    """Only substitute the upstream VLM.

    Use a real linear head and Relax's train/eval loss.
    """

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(1, 2, bias=False)
        self.head.weight.data.copy_(torch.tensor([[0.0], [1.0]]))
        config = SimpleNamespace(media_placeholder_token_id=9, vision_config=SimpleNamespace(merge_kernel_size=(2, 2)))
        self.model = SimpleNamespace(
            config=config, language_model=SimpleNamespace(lm_head=self.head), _relax_kimi_sft=True
        )

    def forward(self, input_ids, attention_mask, pixel_values, grid_thws, **kwargs):
        torch.testing.assert_close(input_ids, torch.tensor([[0, 9, 1, 0]]))
        torch.testing.assert_close(grid_thws, torch.tensor([[1, 2, 4]]))
        torch.testing.assert_close(attention_mask, torch.ones_like(input_ids))
        hidden = torch.arange(5.0).reshape(1, 5, 1)
        return SimpleNamespace(logits=self.head(hidden))


def test_kimi_sft_projects_preceding_expanded_hidden_state() -> None:
    model = _ImageModel()
    batch = {
        "tokens": [torch.tensor([0, 9, 9, 1, 0])],
        "total_lengths": [5],
        "loss_masks": [torch.tensor([0, 0, 0, 1, 0])],
        "multimodal_train_inputs": [{"pixel_values": torch.ones(8, 3), "image_grid_thw": torch.tensor([[1, 2, 4]])}],
    }
    cpu = torch.device("cpu")
    loss, _ = sft_microbatch_loss(model, batch, [0], cpu, 1, per_token_loss=True, step_token_count=2)
    # Position 2 predicts class 1 with logits [0, 2]. A second sample contributes one token elsewhere.
    expected = torch.log1p(torch.exp(torch.tensor(-2.0)))
    torch.testing.assert_close(loss, expected / 2)
    loss.backward()
    grad = torch.sigmoid(torch.tensor(-2.0))
    torch.testing.assert_close(model.head.weight.grad, torch.tensor([[grad], [-grad]]))
    nll, count = sft_microbatch_nll_stats(model, batch, [0], cpu)
    assert nll == pytest.approx(float(expected))
    assert count == 1
    assert model.head(torch.ones(1, 5, 1)).shape == (1, 5, 2)


def test_mxfp4_uses_low_nibble_first_and_block_scales() -> None:
    packed = torch.tensor([[0xA1] * 16 + [0x7F] * 16], dtype=torch.uint8)
    decoded = unpack_mxfp4(packed, torch.tensor([[127, 128]], dtype=torch.uint8))
    expected = torch.tensor([[0.5, -1.0] * 16 + [-12.0, 12.0] * 16], dtype=torch.bfloat16)
    torch.testing.assert_close(decoded, expected)


def test_kimi_loads_mixed_expert_shards_and_zero_padded_decay(tmp_path) -> None:
    model = nn.Module()
    model.moe = nn.Module()
    model.moe.experts = nn.Module()
    model.moe.experts.gate_up_proj = nn.Parameter(torch.empty(1, 32, 4))
    model.moe.experts.down_proj = nn.Parameter(torch.empty(1, 2, 32))
    model.moe.A_log = nn.Parameter(torch.empty(96))
    weights = {
        "moe.experts.0.w1.weight_packed": torch.full((2, 16), 0x21, dtype=torch.uint8),
        "moe.experts.0.w1.weight_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        "moe.experts.0.w3.weight": torch.arange(64, dtype=torch.bfloat16).reshape(2, 32),
        "moe.experts.0.w2.weight": torch.arange(64, dtype=torch.bfloat16).reshape(32, 2),
        "moe.A_log": torch.cat((torch.arange(96.0), torch.zeros(32))),
    }
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")})
    )
    load_kimi_shards(model, str(tmp_path))
    gate, up = model.moe.experts.gate_up_proj[0].chunk(2, dim=1)
    torch.testing.assert_close(gate, torch.tensor([[0.5, 0.5], [1.0, 1.0]] * 16))
    torch.testing.assert_close(up, weights["moe.experts.0.w3.weight"].float().T)
    torch.testing.assert_close(model.moe.experts.down_proj[0], weights["moe.experts.0.w2.weight"].float().T)
    torch.testing.assert_close(model.moe.A_log, torch.arange(96.0))
