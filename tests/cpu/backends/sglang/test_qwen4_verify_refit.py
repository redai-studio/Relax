# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from types import SimpleNamespace

import pytest
import torch


def test_qwen4_preload_reads_host_table_once_before_online_updates(tmp_path, monkeypatch):
    pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from safetensors.torch import save_file

    from relax.models.qwen4.preload import model

    key = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
    rows = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    save_file({key: rows}, tmp_path / "table.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "table.safetensors"}}))
    cfg = SimpleNamespace(quantization="fp8", load_format="dummy", model_path=tmp_path)
    monkeypatch.setattr(model, "get_model", lambda: cfg)
    received = []
    monkeypatch.setattr(model.BaseQwen4, "post_load_weights", lambda _: None)
    monkeypatch.setattr(model.BaseQwen4, "load_weights", lambda _, weights: received.extend(weights))
    receiver = model.EntryClass.__new__(model.EntryClass)
    torch.nn.Module.__init__(receiver)

    receiver.post_load_weights()
    receiver.post_load_weights()
    receiver.load_weights([("lm_head.weight", rows + 1)])
    assert [name for name, _ in received] == [key, "lm_head.weight"]
    torch.testing.assert_close(received[0][1], rows)
    torch.testing.assert_close(received[1][1], rows + 1)


@pytest.mark.parametrize("corruption", ["weight", "scale", "invalid_scale", None])
def test_refit_compares_live_expert_and_scales_on_direct_forward(monkeypatch, corruption):
    pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from relax.models.qwen4.verify_refit import model

    monkeypatch.setattr(model, "get_model", lambda: SimpleNamespace(quantization="fp8"))
    monkeypatch.setattr(model.BaseQwen4, "load_weights", lambda _, weights: list(weights))
    monkeypatch.setattr(model.BaseQwen4, "forward", lambda _: None)
    expert = SimpleNamespace(moe_ep_rank=1, num_local_experts=2)
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=expert))
    probe = model.EntryClass.__new__(model.EntryClass)
    torch.nn.Module.__init__(probe)
    probe.model = SimpleNamespace(layers=[layer])
    weights = []
    for kind, dtype in (("weight", torch.float8_e4m3fn), ("weight_scale_inv", torch.float32)):
        matrices = torch.arange(1, 4).reshape(3, 1, 1).to(dtype)
        setattr(expert, "w13_" + kind, matrices[:2].view(1, 2, 1))
        setattr(expert, "w2_" + kind, matrices[2:])
        for projection, matrix in zip(("gate", "up", "down"), matrices, strict=True):
            weights.append((f"model.language_model.layers.0.mlp.experts.2.{projection}_proj.{kind}", matrix))

    probe.load_weights(weights[:3])
    probe.load_weights(weights[3:])
    probe.forward()
    probe.forward()
    if corruption == "invalid_scale":
        expert.w2_weight_scale_inv.zero_()
    probe.load_weights(weights)
    if corruption == "weight":
        expert.w13_weight.zero_()
    elif corruption == "scale":
        expert.w2_weight_scale_inv.fill_(0.5)
    if corruption is not None:
        with pytest.raises(ValueError, match="refit mismatch at step 1"):
            probe.forward()
    else:
        probe.forward()
        probe.load_weights(weights)
        assert probe._refit == 2 and probe._samples is None
