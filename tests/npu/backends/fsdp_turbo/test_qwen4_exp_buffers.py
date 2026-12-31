# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch
from fsdp_turbo.distributed import parallel_state
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding, Qwen4ExpVisionModel

from relax.backends.fsdp_turbo import data_parallel, model_utils
from relax.backends.fsdp_turbo.performance_ops.vision import install_vision_adapters


@pytest.mark.parametrize("fp32", [False, True])
def test_qwen4_exp_restore_rotary_buffers(monkeypatch, fp32):
    monkeypatch.setattr(parallel_state, "get_parallel_state", lambda: None)
    monkeypatch.setattr(data_parallel, "vision_tensor_parallel_group", lambda state: None)
    monkeypatch.setattr(model_utils, "Envs", SimpleNamespace(RELAX_SFT_ROPE_FP32=fp32))
    config = Qwen4ExpTextConfig(
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}
    )
    reference = Qwen4ExpTextRotaryEmbedding(config)
    with torch.device("meta"):
        rotary = Qwen4ExpTextRotaryEmbedding(config).bfloat16()
    rotary.to_empty(device="cpu")
    for buffer in rotary.buffers():
        buffer.fill_(float("nan"))

    model_utils._restore_qwen4_exp_nonpersistent_buffers(rotary, "cpu")
    dtype = torch.float32 if fp32 else torch.bfloat16
    for name in ("inv_freq", "original_inv_freq"):
        torch.testing.assert_close(getattr(rotary, name), getattr(reference, name).to(dtype), rtol=0, atol=0)


def test_qwen4_exp_restored_vision_frame_outputs(monkeypatch):
    monkeypatch.setattr(parallel_state, "get_parallel_state", lambda: None)
    monkeypatch.setattr(data_parallel, "vision_tensor_parallel_group", lambda state: None)
    config = Qwen4ExpVisionConfig(
        depth=1,
        num_heads=2,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=24,
        num_position_embeddings=16,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=2,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    config._attn_implementation = "eager"
    visual = Qwen4ExpVisionModel(config).eval()
    model_utils._restore_qwen4_exp_nonpersistent_buffers(visual, "cpu")
    frames = [[1, 2, 2], [1, 2, 2]]
    pixels, grid = torch.randn(8, 12), torch.tensor(frames)
    expected = visual(pixels, grid)
    backbone = SimpleNamespace(
        visual=visual, forward=lambda: None, get_image_features=lambda: None, get_input_embeddings=torch.nn.Identity
    )
    install_vision_adapters(SimpleNamespace(model=backbone), chunk_size=4, balance=True)
    actual = visual(pixels, grid, _relax_vision_grid=frames)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
