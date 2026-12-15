# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise HC derived weights across reloads and real SM103 graph replay."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="HC CuTe decode kernels require a Blackwell GPU",
)


def test_qwen38_hc_reload_refreshes_captured_cache_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.layers import hyperconnection as hc_module

    monkeypatch.delenv("RELAX_HC_MATCH_TRAINING", raising=False)
    monkeypatch.delenv("RELAX_HC_MCORE_PRECISION", raising=False)
    monkeypatch.delenv("RELAX_QWEN38_HC_FIXED_DOWN", raising=False)
    config = hc_module.HyperConnectionConfig(hidden_size=2560, hc_count=4, hc_lowrank=320, hc_per_branch_norm=True)
    with torch.device("cuda"):
        model = hc_module.GatedResidual(config, use_combine=False).to(dtype=torch.bfloat16)
    x = torch.randn(8, 10240, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for param in model.parameters():
            param.uniform_(-0.02, 0.02)
        # The model post-load hook runs before graph capture/offload enrollment.
        model.finalize_mix_weights()
        cache = model._mix_up_weight_padded
        pointer = cache.data_ptr()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.mix(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model.mix(x)[0]
        graph.replay()
        before = output.clone()
        param = model.input_mix_weight_up.weight
        updated = torch.randn_like(param) * 0.2
        param.weight_loader(param, updated)
        assert torch.equal(param, updated)
        assert model._mix_up_weight_padded.data_ptr() == pointer
        # Each feature has one row per branch before split-K channel padding.
        expected_rows = updated.reshape(4, 2560, 320).transpose(0, 1).reshape(10240, 320)
        assert torch.equal(cache[:, :320], expected_rows)
        assert torch.count_nonzero(cache[:, 320:]) == 0
        expected = model.mix(x)[0]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, expected)
        assert not torch.equal(output, before)
        # A subsequent synchronization must preserve the same graph storage too.
        param.weight_loader(param, -updated)
        assert torch.equal(cache[:, :320], -expected_rows)
        expected = model.mix(x)[0]
        graph.replay()
        torch.cuda.synchronize()
        assert model._mix_up_weight_padded.data_ptr() == pointer
        assert torch.equal(output, expected)


@torch.no_grad()
def test_qwen38_hc_mcore_mix_reloads_without_split_k_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    monkeypatch.delenv("RELAX_HC_MATCH_TRAINING", raising=False)
    monkeypatch.delenv("RELAX_QWEN38_HC_FIXED_DOWN", raising=False)
    monkeypatch.setenv("RELAX_HC_MCORE_PRECISION", "1")
    monkeypatch.setenv("RELAX_HC_MCORE_PRECISION_SCOPE", "mix")
    config = HyperConnectionConfig(hidden_size=2560, hc_count=4, hc_lowrank=320, hc_per_branch_norm=True)
    with torch.device("cuda"):
        model = GatedResidual(config, use_combine=False)
    model.input_mix_weight_down.weight.fill_(1)
    up = model.input_mix_weight_up.weight
    up.fill_(1)
    model.finalize_mix_weights()
    assert model._mix_up_weight_padded is None

    # All four branches have value one. The positive gate saturates, then
    # replacing the up projection with zeros sets the sigmoid to exactly 1/2.
    x = torch.ones(1, 10240, device="cuda", dtype=torch.bfloat16)
    assert torch.equal(model.mix(x, normalized_input=x)[0], x[:, :2560])
    up.weight_loader(up, torch.zeros_like(up))
    model.finalize_mix_weights()
    assert torch.equal(model.mix(x, normalized_input=x)[0], x[:, :2560] * 0.5)
    assert model._mix_up_weight_padded is None
