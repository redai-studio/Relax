# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from relax.backends.sglang import should_preload_qwen4_ple
from relax.utils.model_source import ModelSource
from tests.backends.sglang.weight_loading_utils import empty_module


@pytest.mark.parametrize(
    ("source", "receiver", "load", "ref_load", "expected"),
    [
        (ModelSource("s3://bucket/qwen4"), None, None, None, False),
        (None, "other", None, None, False),
        (None, ".", None, None, True),
        (None, None, "other", None, False),
        (None, None, None, "ref", False),
        (None, None, ".", "ref", True),
    ],
)
def test_qwen4_ple_preload_requires_same_local_checkpoint(tmp_path, source, receiver, load, ref_load, expected):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    args = Namespace(
        hf_checkpoint=str(tmp_path),
        model_source=source,
        load=f"{tmp_path}/{load}" if load else None,
        ref_load=f"{tmp_path}/{ref_load}" if ref_load else None,
        sglang_hf_checkpoint=f"{tmp_path}/{receiver}" if receiver else None,
        sglang_qwen4_preload_ple=True,
        qwen_ple_skip_frozen_sync=True,
        sglang_load_format="dummy",
        rollout_external=False,
    )
    assert should_preload_qwen4_ple(args) is expected


@pytest.mark.parametrize("hf_checkpoint", [None, ""])
def test_qwen4_ple_preload_requires_hf_checkpoint(hf_checkpoint):
    args = Namespace(
        hf_checkpoint=hf_checkpoint,
        sglang_qwen4_preload_ple=True,
        qwen_ple_skip_frozen_sync=True,
        sglang_load_format="dummy",
        rollout_external=False,
    )
    assert not should_preload_qwen4_ple(args)


@pytest.mark.parametrize(
    ("load_format", "enabled", "fp8", "scale"),
    [
        ("dummy", True, True, 0.25),
        ("dummy", True, False, 1),
        ("dummy", False, False, 1),
        ("safetensors", True, False, 3),
    ],
)
def test_qwen4_preload_reads_host_table_once_before_online_updates(tmp_path, load_format, enabled, fp8, scale):
    qwen4 = pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from safetensors.torch import save_file
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.runtime_context import get_context

    from relax.backends.sglang.qwen4.verify_refit import model

    prefix = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    key = f"{prefix}.shard_0.weight"
    rows = torch.arange(6).reshape(2, 3).to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    tensors = {key: rows}
    if fp8:
        tensors[f"{prefix}.weight_scale"] = torch.tensor([0.25], dtype=torch.bfloat16)
    save_file(tensors, tmp_path / "table.safetensors")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {name: "table.safetensors" for name in tensors}}))
    receiver = empty_module(model.EntryClass)
    receiver.config = SimpleNamespace(split_ngram_parts=1)
    receiver.model = torch.nn.Module()
    receiver.model.end_layer = 1
    receiver.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    layer = receiver.model.layers[0]
    layer.ple = torch.nn.Module()
    layer.ple.ple_embedding = empty_module(qwen4.Qwen4ExpNGramEmbedding)
    table = torch.nn.Embedding.from_pretrained(torch.zeros_like(rows))
    table.org_vocab_size = 2
    table.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=2)
    table.register_buffer("weight_scale", torch.tensor([3.0], dtype=torch.bfloat16))
    layer.ple.ple_embedding.ngram_embedding = table

    preloaded = enabled and load_format == "dummy"
    with get_context().override_server_args(
        model_path=str(tmp_path), load_format=load_format, qwen4_preload_ple=enabled
    ):
        post_load_weights(receiver)
        expected = rows if preloaded else torch.zeros_like(rows)
        torch.testing.assert_close(table.weight.view(torch.uint8), expected.view(torch.uint8))
        assert table.weight_scale.item() == scale
        index.unlink()
        table.weight_scale.fill_(2)
        post_load_weights(receiver)
        if preloaded:
            assert table.weight_scale.item() == 2
    if load_format == "dummy":
        receiver.begin_weight_update()
    if preloaded:
        with pytest.raises(ValueError, match="Unexpected frozen PLE"):
            receiver.load_weights([(key, rows)])
    else:
        receiver.load_weights([(key, rows)])
        torch.testing.assert_close(table.weight, rows)


def test_qwen4_ple_scale_alone_is_not_a_table(tmp_path):
    pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from sglang.srt.model_loader.loader import post_load_weights
    from sglang.srt.runtime_context import get_context

    from relax.backends.sglang.qwen4.verify_refit import model

    scale = "model.layers.0.ple.ple_embedding.ngram_embedding.weight_scale"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {scale: "table.safetensors"}}))
    receiver = empty_module(model.EntryClass)
    receiver.config = SimpleNamespace(split_ngram_parts=1)
    with (
        get_context().override_server_args(model_path=str(tmp_path), load_format="dummy", qwen4_preload_ple=True),
        pytest.raises(ValueError, match="Missing Qwen4 n-gram table"),
    ):
        post_load_weights(receiver)


def test_refit_probe_restricts_fp8_only_for_routed_experts(monkeypatch):
    pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from relax.backends.sglang.qwen4.verify_refit import model

    def init(receiver, config):
        torch.nn.Module.__init__(receiver)
        receiver.proj = torch.nn.Linear(1, 1, bias=False).to(torch.float8_e4m3fn)

    monkeypatch.setattr(model.BaseQwen4, "__init__", init)
    model.EntryClass(SimpleNamespace(quantization_config={"quant_method": "fp8"}))
    with pytest.raises(ValueError, match="outside routed experts: proj.weight"):
        model.EntryClass(SimpleNamespace(quantization_config={"quant_method": "fp8", "routed_experts_only": True}))


@pytest.mark.parametrize("corruption", ["weight", "scale", "invalid_scale", "missing_scale", None])
def test_refit_checks_each_update_without_forward(monkeypatch, corruption):
    pytest.importorskip("sglang.srt.models.qwen4_exp", exc_type=ImportError)
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater

    from relax.backends.sglang.qwen4.verify_refit import model

    monkeypatch.setattr(model, "get_model", lambda: SimpleNamespace(quantization="fp8"))
    monkeypatch.setattr(model.BaseQwen4, "load_weights", lambda _, weights: list(weights))
    expert = SimpleNamespace(moe_ep_rank=1, num_local_experts=2)
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=expert))
    probe = empty_module(model.EntryClass)
    probe.model = SimpleNamespace(layers=[layer])
    weights = []
    for kind, dtype in (("weight", torch.float8_e4m3fn), ("weight_scale_inv", torch.float32)):
        matrices = torch.arange(1, 4).reshape(3, 1, 1).to(dtype)
        setattr(expert, "w13_" + kind, matrices[:2].view(1, 2, 1))
        setattr(expert, "w2_" + kind, matrices[2:])
        for projection, matrix in zip(("gate", "up", "down"), matrices, strict=True):
            weights.append((f"model.language_model.layers.0.mlp.experts.2.{projection}_proj.{kind}", matrix))

    updater = SimpleNamespace(get_model=lambda: probe, device="cpu")
    assert probe.load_weights(iter(weights)) == weights
    WeightUpdater.begin_weight_update(updater)
    probe.load_weights(weights[:3])
    probe.load_weights(weights[3:])
    WeightUpdater.end_weight_update(updater, run_post_load=False)

    WeightUpdater.begin_weight_update(updater)
    if corruption == "invalid_scale":
        expert.w2_weight_scale_inv.zero_()
    probe.load_weights(weights[:-1] if corruption == "missing_scale" else weights)
    if corruption == "weight":
        expert.w13_weight.zero_()
    elif corruption == "scale":
        expert.w2_weight_scale_inv.fill_(0.5)
    if corruption is not None:
        reason = "down_proj.weight_scale_inv" if corruption == "missing_scale" else "refit mismatch at step 1"
        with pytest.raises(ValueError, match=reason):
            WeightUpdater.end_weight_update(updater, run_post_load=False)
        # WeightUpdater reopens the failed round with no samples.
        with pytest.raises(ValueError, match="gate_proj.weight"):
            WeightUpdater.end_weight_update(updater, run_post_load=False)
    else:
        WeightUpdater.end_weight_update(updater, run_post_load=False)
        WeightUpdater.begin_weight_update(updater)
        probe.load_weights(weights)
        expert.w13_weight.zero_()
        WeightUpdater.end_weight_update(updater, run_post_load=False)
