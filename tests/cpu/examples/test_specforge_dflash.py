# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from examples.specforge.build_dflash_config import build_config
from examples.specforge.capture import build_compact_capture_plan, load_draft_sliding_window
from examples.specforge.capture.config import capture_engine_options, validate_capture_server
from examples.specforge.config_builder import DeepSeekV4DSparkConfigBuilder
from examples.specforge.draft_config import (
    load_draft_config,
    normalize_dflash_export,
    resolve_draft_config,
    validate_dflash_config,
    validate_draft_compatibility,
)
from examples.specforge.schema import SpecforgeWorkflowConfig
from examples.specforge.workflow import SpecForgeWorkflow


CONFIG_DIR = Path(__file__).resolve().parents[3] / "examples" / "specforge" / "configs"
MODELS = ("qwen3.5-4b", "qwen3.5-9b", "qwen3.5-35b-a3b")
# Independent target metadata from the official Qwen config.json files linked
# in the README; do not derive targets from the draft we are testing.
TARGET_TEXT_DIMENSIONS = {
    "qwen3.5-4b": (2560, 248320, 32),
    "qwen3.5-9b": (4096, 248320, 32),
    "qwen3.5-35b-a3b": (2048, 248320, 40),
}


def make_config(tmp_path, model="qwen3.5-4b"):
    raw = yaml.safe_load((CONFIG_DIR / f"{model}-dflash-offline.yaml").read_text())["specforge_workflow"]
    draft_path = (CONFIG_DIR / f"{model}-dflash.json").resolve()
    target = tmp_path / model
    target.mkdir(exist_ok=True)
    hidden_size, vocab_size, num_hidden_layers = TARGET_TEXT_DIMENSIONS[model]
    text = {
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "num_hidden_layers": num_hidden_layers,
    }
    target_config = {
        "model_type": "qwen3_5_moe" if model == "qwen3.5-35b-a3b" else "qwen3_5",
        "text_config": text,
        "tie_word_embeddings": model == "qwen3.5-4b",
    }
    (target / "config.json").write_text(json.dumps(target_config))
    raw["target"]["model_path"] = str(target)
    raw["draft"]["config_path"] = str(draft_path)
    raw["run"]["output_dir"] = str(tmp_path / "output")
    features = tmp_path / "features"
    features.mkdir(exist_ok=True)
    raw["data"]["hidden_states_path"] = str(features)
    raw["training"]["max_steps"] = 2
    return raw


@pytest.mark.parametrize("model", MODELS)
def test_dflash_recipe_resolves_on_installed_specforge(tmp_path, model):
    pytest.importorskip("specforge")
    from specforge.application.composition import resolve_run
    from specforge.config import Config
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig

    config = SpecforgeWorkflowConfig.model_validate(make_config(tmp_path, model))
    validate_draft_compatibility(config)
    assert config.draft.init == "random" and config.training.strategy == "dflash"
    assert config.target.mask_token_id is None and config.export.format == "hf"
    resolved = DeepSeekV4DSparkConfigBuilder(config).build()
    assert resolved["model"]["use_liger_kernel"] is False
    assert "mask_token_id" not in resolved["model"]
    assert not any(key.startswith("dspark_") for key in resolved["training"])
    backend = Config.model_validate(resolved)
    assert backend.mode == "offline"
    assert resolve_run(backend) is not None
    assert load_draft_sliding_window(config.draft.config_path) is None
    draft_config = AutoDraftModelConfig.from_file(config.draft.config_path)
    with torch.device("meta"):
        draft = AutoDraftModel.from_config(draft_config)
    assert len(draft.layers) == draft_config.num_hidden_layers
    assert draft.fc.in_features == len(config.capture.aux_layer_ids) * draft_config.hidden_size
    if shutil.which("specforge") is None:
        pytest.skip("SpecForge CLI not installed; real launch-plan check requires it")
    workflow = SpecForgeWorkflow(config)
    try:
        workflow.prepare()  # Real installed CLI --plan; no GPU, no target weights.
    finally:
        workflow.stop()


@pytest.mark.parametrize(
    "section,field,value,match",
    [
        ("training", "attention_backend", "native", "attention_backend"),
        ("training", "dspark_ce_loss_alpha", 0.1, "loss weights"),
        ("training", "strategy", "dspark", "must agree"),
        ("draft", "init", "from_target", "init=random"),
        ("export", "format", "official_bundle", "DFlash export"),
    ],
)
def test_dflash_rejects_dspark_options(tmp_path, section, field, value, match):
    raw = make_config(tmp_path)
    raw[section][field] = value
    with pytest.raises(ValueError, match=match):
        SpecforgeWorkflowConfig.model_validate(raw)


def test_dflash_rejects_online_and_conflicting_resume(tmp_path):
    raw = make_config(tmp_path)
    raw["mode"] = "online"
    with pytest.raises(ValueError, match="offline mode only"):
        SpecforgeWorkflowConfig.model_validate(raw)
    raw["mode"] = "offline"
    raw["training"]["resume_from"] = "checkpoint"
    raw["draft"]["checkpoint_path"] = "weights"
    with pytest.raises(ValueError, match="mutually exclusive"):
        SpecforgeWorkflowConfig.model_validate(raw)


@pytest.mark.parametrize("model,depth", [("qwen3.5-4b", 5), ("qwen3.5-9b", 5), ("qwen3.5-35b-a3b", 8)])
def test_dflash_checks_qwen35_nested_config_and_embedding(tmp_path, model, depth):
    raw = make_config(tmp_path, model)
    config = SpecforgeWorkflowConfig.model_validate(raw)
    draft = load_draft_config(config.draft.config_path)
    assert draft["num_hidden_layers"] == depth and len(config.capture.aux_layer_ids) == 5
    validate_draft_compatibility(config)
    config.target.embedding_key = "model.embed_tokens.weight"
    with pytest.raises(ValueError, match="model.language_model.embed_tokens.weight"):
        validate_draft_compatibility(config)
    config.target.embedding_key = raw["target"]["embedding_key"]
    path = Path(config.target.model_path) / "config.json"
    target = json.loads(path.read_text())
    target["text_config"]["hidden_size"] += 1
    path.write_text(json.dumps(target))
    with pytest.raises(ValueError, match="differs from target"):
        validate_draft_compatibility(config)


def test_dflash_qwen35_dense_loads_tied_target_without_head_tensor(tmp_path):
    pytest.importorskip("specforge")
    from safetensors.torch import save_file
    from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead

    raw = make_config(tmp_path, "qwen3.5-4b")
    config = SpecforgeWorkflowConfig.model_validate(raw)
    target = Path(config.target.model_path)
    metadata = json.loads((target / "config.json").read_text())
    metadata["text_config"].update(hidden_size=4, vocab_size=16, tie_word_embeddings=True)
    (target / "config.json").write_text(json.dumps(metadata))
    expected = torch.randn(16, 4)
    # Released 4B checkpoints have only the embedding tensor for this tied pair.
    save_file({config.target.embedding_key: expected}, str(target / "model.safetensors"))
    parts = TargetEmbeddingsAndHead.from_pretrained(
        str(target),
        embed_key=config.target.embedding_key,
        lm_head_key=config.target.lm_head_key,
        device="cpu",
        dtype=torch.float32,
    )
    assert torch.equal(parts.embed_tokens.weight, expected)
    assert parts.lm_head.weight is parts.embed_tokens.weight
    assert not any(parameter.requires_grad for parameter in parts.parameters())


@pytest.mark.parametrize("include_head", [True, False])
def test_dflash_qwen35_9b_loads_independent_target_head(tmp_path, include_head):
    pytest.importorskip("specforge")
    from safetensors.torch import save_file
    from specforge.modeling.target.target_utils import TargetEmbeddingsAndHead

    config = SpecforgeWorkflowConfig.model_validate(make_config(tmp_path, "qwen3.5-9b"))
    validate_draft_compatibility(config)
    target = Path(config.target.model_path)
    metadata = json.loads((target / "config.json").read_text())
    # Preserve the official top-level tie_word_embeddings=false while making
    # a small real checkpoint that can be loaded without CUDA.
    metadata["text_config"].update(hidden_size=4, vocab_size=16, tie_word_embeddings=False)
    (target / "config.json").write_text(json.dumps(metadata))
    embedding = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    head = embedding + 100
    weights = {config.target.embedding_key: embedding}
    if include_head:
        weights[config.target.lm_head_key] = head
    save_file(weights, str(target / "model.safetensors"))

    def load():
        return TargetEmbeddingsAndHead.from_pretrained(
            str(target),
            embed_key=config.target.embedding_key,
            lm_head_key=config.target.lm_head_key,
            device="cpu",
            dtype=torch.float32,
        )

    if not include_head:
        with pytest.raises(RuntimeError, match=r"lm_head\.weight"):
            load()
        return
    parts = load()
    torch.testing.assert_close(parts.embed_tokens.weight, embedding)
    torch.testing.assert_close(parts.lm_head.weight, head)
    assert parts.lm_head.weight is not parts.embed_tokens.weight
    assert not any(parameter.requires_grad for parameter in parts.parameters())


@pytest.mark.parametrize("layers", [[1, 1], [9, 1], [31], [-1], []])
def test_dflash_rejects_ambiguous_capture_layers(layers):
    config = load_draft_config(str(CONFIG_DIR / "qwen3.5-4b-dflash.json"))
    config["dflash_config"]["target_layer_ids"] = layers
    with pytest.raises(ValueError, match="increasing, unique"):
        validate_dflash_config(config)


def test_dflash_overrides_snapshot_and_preserve_capture_layers(tmp_path):
    source = str(CONFIG_DIR / "qwen3.5-35b-a3b-dflash.json")
    options = {"num_hidden_layers": 3, "intermediate_size": 4096, "block_size": 8}
    snapshot = resolve_draft_config(source, str(tmp_path), options)
    assert resolve_draft_config(source, str(tmp_path), options) == snapshot
    config = load_draft_config(snapshot)
    assert config["layer_types"] == ["full_attention"] * 3
    assert config["intermediate_size"] == 4096
    assert config["dflash_config"]["target_layer_ids"] == [1, 10, 19, 28, 37]
    with pytest.raises(ValueError, match="unsupported draft overrides"):
        resolve_draft_config(source, str(tmp_path), {"moe_intermediate_size": 4096})


@pytest.mark.parametrize("model", MODELS)
def test_dflash_factory_derives_layers_embedding_and_ray_topology(tmp_path, model):
    raw = make_config(tmp_path, model)
    argv = [
        "--run-id",
        "test",
        "--output-dir",
        str(tmp_path / "run"),
        "--stages",
        "train",
        "export",
        "--hf-checkpoint",
        raw["target"]["model_path"],
        "--draft-config",
        raw["draft"]["config_path"],
        "--hidden-states-path",
        raw["data"]["hidden_states_path"],
        "--seed",
        "42",
        "--max-length",
        "4096",
        "--chat-template",
        "qwen",
        "--num-epochs",
        "1",
        "--batch-size",
        "1",
        "--accumulation-steps",
        "4",
        "--lr",
        "0.0001",
        "--max-grad-norm",
        "1",
        "--lr-warmup-ratio",
        "0.03",
        "--save-interval",
        "100",
        "--log-interval",
        "1",
        "--max-checkpoints",
        "2",
        "--dataloader-num-workers",
        "2",
        "--fsdp-sharding",
        "FULL_SHARD",
        "--context-length",
        "4104",
        "--draft-intermediate-size",
        "4096",
        "--resume-from",
        str(tmp_path / "prior-latest"),
    ]
    block = build_config(argv, role_args=argparse.Namespace(resource={"draft": [1, 16]}))["specforge_workflow"]
    assert block["topology"] == {"nnodes": 2, "nproc_per_node": 8}
    config = SpecforgeWorkflowConfig.model_validate(block, context={"ray_managed": True})
    assert config.target.embedding_key == raw["target"]["embedding_key"]
    assert config.capture.aux_layer_ids == raw["capture"]["aux_layer_ids"]
    validate_draft_compatibility(config)
    resolved = DeepSeekV4DSparkConfigBuilder(config).build()
    assert resolved["training"]["resume_from"] == str(tmp_path / "prior-latest")
    assert "draft_checkpoint_path" not in resolved["model"]
    assert load_draft_config(config.draft.config_path)["intermediate_size"] == 4096


def test_dflash_preserves_full_context_and_dspark_compacts():
    mask = torch.zeros(1024, dtype=torch.long)
    mask[400:410] = 1
    mask[900:915] = 1
    mask[950] = 1
    ranges, selected = build_compact_capture_plan(mask, None)
    assert ranges == [(0, 1024)] and torch.equal(selected, mask)
    ranges, selected = build_compact_capture_plan(mask, 128)
    assert ranges == [(272, 410), (772, 915)] and selected[950] == 0
    assert build_compact_capture_plan(torch.tensor([0, 1, 0, 1]), None)[0] == []


def test_dflash_engine_budgets_do_not_apply_dsv4_kernel_constraints():
    options = capture_engine_options(8192, 2, 1025, algorithm="dflash")
    assert "max_total_tokens" not in options
    assert options["context_length"] == 8200
    validate_capture_server(options, 8192, algorithm="dflash")
    with pytest.raises(ValueError, match="multiple of 256"):
        capture_engine_options(8192, 2, 1025)
    options["disable_radix_cache"] = False
    with pytest.raises(ValueError, match="disable_radix_cache"):
        validate_capture_server(options, 8192, algorithm="dflash")


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
def test_dflash_hook_captures_multiple_requests_chunks_once(tmp_path, monkeypatch, model_type):
    from examples.specforge.capture import chunks as capture_chunks
    from examples.specforge.capture import dflash_patch as hook
    from examples.specforge.capture.staging import assemble_record

    layers = [1, 8, 15, 22, 29] if model_type == "qwen3_5" else [1, 10, 19, 28, 37]
    captured = []

    class Inner:
        def forward(self, input_ids, positions, forward_batch, input_embeds=None):
            hidden = input_ids[:, None].expand(-1, 2).to(torch.float32) if input_embeds is None else input_embeds
            return hidden + 50, [hidden + index * 10 for index in range(5)]

    class Outer:
        def __init__(self):
            self.model = Inner()

        def set_dflash_layers_to_capture(self, ids):
            captured.append(ids)

        def forward(self, *args, **kwargs):
            return self.model.forward(*args, **kwargs)

    # Qwen3.5 inherits its forwards: patching this subclass must not also
    # wrap the base implementation and write each chunk twice.
    class InheritedInner(Inner):
        pass

    class InheritedOuter(Outer):
        pass

    if model_type == "qwen3_5_moe":
        selected_inner = InheritedInner
    else:
        selected_inner = Inner
    selected_outer = InheritedOuter
    module_name = "sglang.srt.models.qwen3_5"
    prefix = "Qwen3_5Moe" if model_type == "qwen3_5_moe" else "Qwen3_5"
    classes = {f"{prefix}ForConditionalGeneration": selected_outer, f"{prefix}ForCausalLM": selected_inner}
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(**classes))
    monkeypatch.setattr(hook, "_installed_model_type", None)
    monkeypatch.setenv("RELAX_DSPARK_CAPTURE_DIR", str(tmp_path))
    monkeypatch.setenv("RELAX_DSPARK_CAPTURE_LAYER_IDS", ",".join(map(str, layers)))
    monkeypatch.setenv("RELAX_SPECFORGE_CAPTURE_MODEL_TYPE", model_type)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.distributed", SimpleNamespace(get_tensor_model_parallel_rank=lambda: 0)
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(run_scheduler_process=lambda *args, **kwargs: (args, kwargs)),
    )
    from examples.specforge.capture.patch import run_scheduler_process_with_capture

    assert run_scheduler_process_with_capture("scheduler", rank=0) == (("scheduler",), {"rank": 0})
    hook.install(model_type)
    model = selected_outer()
    model.model = selected_inner()
    rids = [
        capture_chunks.register(str(tmp_path), length, aux_layer_ids=layers, model_type=model_type)
        for length in (5, 4)
    ]
    for ids, lengths, prefixes in [([0, 1, 10], [2, 1], [0, 0]), ([2, 3, 4, 11, 12, 13], [3, 3], [2, 1])]:
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            rids=rids,
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens_cpu=prefixes,
            orig_seq_lens=[5, 4],
        )
        # The multimodal outer model calls the text model with embeddings,
        # including for text-only requests; input_ids may be None.
        result = model.forward(
            input_ids=None,
            positions=None,
            forward_batch=batch,
            input_embeds=torch.tensor(ids)[:, None].expand(-1, 2).to(torch.float32),
        )
        assert isinstance(result[1], list)
    assert captured == [layers]  # No double +1 and no repeated enable calls.
    for rid, tokens in zip(rids, [torch.arange(5), torch.arange(10, 14)]):
        payload = capture_chunks.collect(str(tmp_path), rid, timeout_s=0)
        loss_mask = torch.ones(len(tokens), dtype=torch.long)
        record = assemble_record(payload, tokens, loss_mask, expected_aux_width=10)
        assert record is not None
        expected = torch.cat([tokens[:, None].expand(-1, 2) + i * 10 for i in range(5)], dim=-1)
        assert torch.equal(record["hidden_states"], expected.unsqueeze(0))
        assert torch.equal(record["target_last_hidden_states"], (tokens[:, None].expand(-1, 2) + 50).unsqueeze(0))
        assert torch.equal(record["input_ids"], tokens)
    wrong = capture_chunks.register(str(tmp_path), 2, aux_layer_ids=list(reversed(layers)), model_type=model_type)
    batch.rids, batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu, batch.orig_seq_lens = [wrong], [2], [0], [2]
    model.forward(torch.arange(2), None, batch)
    with pytest.raises(RuntimeError, match="layer IDs differ"):
        capture_chunks.collect(str(tmp_path), wrong, timeout_s=0)


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("model", MODELS)
def test_dflash_workflow_train_resume_and_export_without_dspark_init(tmp_path, resume, model):
    raw = make_config(tmp_path, model)
    raw["run"]["stages"] = ["init", "train", "export"]
    raw["export"]["format"] = "sglang"
    if resume:
        raw["training"]["resume_from"] = str(tmp_path / "complete-checkpoint")
    config = SpecforgeWorkflowConfig.model_validate(raw)
    workflow = SpecForgeWorkflow(config)
    calls = []

    def export(checkpoint, draft_config, destination):
        calls.append(("export", checkpoint))
        Path(destination).mkdir(parents=True)
        shutil.copyfile(draft_config, Path(destination) / "config.json")

    workflow.runner = SimpleNamespace(
        plan=lambda path: calls.append(("plan", yaml.safe_load(Path(path).read_text()))),
        train=lambda path, **kwargs: calls.append(("train", path)),
        export_to_hf=export,
    )
    workflow.prepare()
    workflow.train()
    workflow.export()
    assert [name for name, _ in calls] == ["plan", "train", "export"]
    assert "draft_checkpoint_path" not in calls[0][1]["model"]
    assert calls[0][1]["training"].get("resume_from") == config.training.resume_from
    expected_checkpoint = config.training.resume_from or str(Path(config.run.output_dir) / f"{config.run.id}-latest")
    assert calls[-1][1] == expected_checkpoint
    exported = json.loads((Path(config.export.output_dir) / "sglang" / "config.json").read_text())
    assert "auto_map" not in exported
    assert exported["dflash_config"]["target_layer_ids"] == config.capture.aux_layer_ids


def test_dflash_export_rejects_different_capture_layers(tmp_path):
    source = CONFIG_DIR / "qwen3.5-4b-dflash.json"
    raw = json.loads(source.read_text())
    raw["dflash_config"]["target_layer_ids"] = [0, 8, 15, 22, 29]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="target_layer_ids"):
        normalize_dflash_export(str(tmp_path), str(source))


def test_dspark_recipe_mapping_is_preserved():
    raw = yaml.safe_load((CONFIG_DIR / "deepseek-v4-dspark-offline.yaml").read_text())["specforge_workflow"]
    original = copy.deepcopy(raw)
    config = SpecforgeWorkflowConfig.model_validate(raw, context={"ray_managed": True})
    resolved = DeepSeekV4DSparkConfigBuilder(config).build()
    assert raw == original
    assert resolved["training"]["strategy"] == "dspark"
    assert resolved["training"]["dspark_ce_loss_alpha"] == 0.1
    assert resolved["model"]["embedding_key"] == "embed.weight"
    assert "use_liger_kernel" not in resolved["model"]


def test_dflash_record_with_installed_offline_loader():
    data = pytest.importorskip("specforge.algorithms.common.dflash_family_data")
    record = {
        "input_ids": torch.arange(8),
        "loss_mask": torch.tensor([0, 0, 0, 1, 1, 0, 1, 1]),
        "hidden_states": torch.randn(1, 8, 10),
        "target_last_hidden_states": torch.randn(1, 8, 2),
    }
    normalized = data.normalize_offline_sample(record, max_len=8)
    assert torch.equal(normalized["hidden_states"], record["hidden_states"])
    assert torch.equal(normalized["input_ids"], record["input_ids"].unsqueeze(0))
    assert torch.equal(normalized["loss_mask"], record["loss_mask"].unsqueeze(0))


@pytest.mark.parametrize("slug", ["qwen3.5-4b", "qwen3.5-9b"])
def test_dflash_cpu_update_checkpoint_and_real_hf_export(tmp_path, slug):
    pytest.importorskip("specforge")
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
    from specforge.training.checkpoint import CheckpointManager

    from examples.specforge.runner import SpecForgeRunner

    # Small architecture exercises the real backend and export without model
    # downloads or CUDA. This does not stand in for FSDP/GPU training validation.
    raw = load_draft_config(str(CONFIG_DIR / f"{slug}-dflash.json"))
    raw.update(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_target_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        block_size=4,
        layer_types=["full_attention"] * 2,
        max_window_layers=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    raw["dflash_config"] = {"target_layer_ids": [0, 2, 4], "mask_token_id": 63}
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(raw))
    config = AutoDraftModelConfig.from_file(str(path))
    config._attn_implementation = "eager"
    model = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = {
        "position_ids": torch.arange(12).unsqueeze(0),
        "noise_embedding": torch.randn(1, 4, 16),
        "target_hidden": torch.randn(1, 8, 48),
    }
    before = model.fc.weight.detach().clone()
    output = model(**inputs)
    output.square().mean().backward()
    assert model.fc.weight.grad is not None and torch.isfinite(model.fc.weight.grad).all()
    optimizer.step()
    assert not torch.equal(before, model.fc.weight)
    manager = CheckpointManager(str(tmp_path / "run"), "tiny", max_checkpoints=2)
    manager.save({"draft_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, step=1)
    restored = manager.load()
    second = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
    second.load_state_dict(restored["draft_state_dict"])
    second_optimizer = torch.optim.AdamW(second.parameters(), lr=1e-3)
    second_optimizer.load_state_dict(restored["optimizer_state_dict"])
    assert second_optimizer.state_dict()["state"]
    assert torch.equal(model(**inputs), second(**inputs))
    # A resumed optimizer step must match uninterrupted training.
    for current, opt in ((model, optimizer), (second, second_optimizer)):
        opt.zero_grad(set_to_none=True)
        current(**inputs).square().mean().backward()
        opt.step()
    for expected, actual in zip(model.parameters(), second.parameters()):
        torch.testing.assert_close(actual, expected)
    manager.save(
        {"draft_state_dict": second.state_dict(), "optimizer_state_dict": second_optimizer.state_dict()}, step=2
    )
    runner = SpecForgeRunner(str(tmp_path / "logs"))
    exported = tmp_path / "exported"
    try:
        runner.export_to_hf(str(tmp_path / "run" / "tiny-latest"), str(path), str(exported))
    finally:
        runner.stop()
    normalize_dflash_export(str(exported), str(path))
    reloaded = AutoDraftModel.from_pretrained(str(exported))
    torch.testing.assert_close(reloaded.fc.weight.float(), model.fc.weight.float(), rtol=0.01, atol=0.001)


@pytest.mark.parametrize(
    "slug,target",
    [
        ("qwen3.5-4b", "Qwen3.5-4B"),
        ("qwen3.5-9b", "Qwen3.5-9B"),
        ("qwen3.5-35b-a3b", "Qwen3.5-35B-A3B"),
    ],
)
@pytest.mark.parametrize("legacy_path", [False, True])
@pytest.mark.parametrize("compatibility_entrypoint", [False, True])
def test_dflash_submission_script_blocks_and_resumes_stable_experiment(
    tmp_path, slug, target, compatibility_entrypoint, legacy_path
):
    name = "run-qwen-dflash-offline.sh" if compatibility_entrypoint else f"run-{slug}-dflash-offline.sh"
    package = tmp_path / "repo/examples/specforge"
    script = package / ("scripts" if legacy_path else "train/scripts") / name
    for relative in ("scripts", "train/scripts"):
        (package / relative).mkdir(parents=True)
        for source in (CONFIG_DIR.parent / relative).glob("run-*-dflash-offline.sh"):
            shutil.copyfile(source, package / relative / source.name)
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    fake_ray = binary_dir / "ray"
    fake_ray.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "with open(os.environ['DFLASH_TEST_ARGS'], 'w') as stream: json.dump(sys.argv[1:], stream)\n"
    )
    fake_ray.chmod(0o755)
    output = tmp_path / "arguments.json"
    env = {
        **os.environ,
        "PATH": f"{binary_dir}:{os.environ['PATH']}",
        "RELAX_ENTRYPOINT_MODE": "test",
        "RUNTIME_ENV_JSON": "{}",
        "MODEL_DIR": str(tmp_path / "models"),
        "DATA_DIR": str(tmp_path / "data"),
        "SAVE_DIR": str(tmp_path / "save"),
        "RAY_JOB_ADDRESS": "http://jobs.invalid:8265",
        "DFLASH_TEST_ARGS": str(output),
        "EXP_NAME": "stable-experiment",
        "DRAFT_GPUS": "4",
        "DFLASH_GPUS_PER_NODE": "2",
        "DFLASH_MODEL": slug,
        "RAY_NO_WAIT": "",
    }
    env.pop("RESUME_FROM", None)
    env.pop("DRAFT_CONFIG", None)

    def submit():
        subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
        args = json.loads(output.read_text())
        assert args[:2] == ["job", "submit"]
        assert "--no-wait" not in args
        assert "--address=http://jobs.invalid:8265" in args
        assert json.loads(args[args.index("--resource") + 1]) == {"draft": [1, 4]}
        assert args[args.index("--hf-checkpoint") + 1] == str(tmp_path / "models" / target)
        assert args[args.index("--hidden-states-path") + 1] == str(tmp_path / "data" / slug / "data")
        assert args[args.index("--draft-config") + 1].endswith(f"/{slug}-dflash.json")
        embedding = "model.language_model.embed_tokens.weight"
        assert args[args.index("--embedding-key") + 1] == embedding
        start = args.index("--aux-layer-ids") + 1
        expected_layers = load_draft_config(str(CONFIG_DIR / f"{slug}-dflash.json"))["dflash_config"][
            "target_layer_ids"
        ]
        assert list(map(int, args[start : start + len(expected_layers)])) == expected_layers
        return args

    first = submit()
    assert "--resume-from" not in first
    stable_output = str(tmp_path / "save/stable-experiment")
    assert first[first.index("--output-dir") + 1] == stable_output
    latest = Path(stable_output) / "stable-experiment-latest"
    latest.mkdir(parents=True)
    second = submit()
    assert second[second.index("--output-dir") + 1] == stable_output
    assert second[second.index("--resume-from") + 1] == str(latest)
    env["EXP_NAME"] = "new-experiment"
    assert "--resume-from" not in submit()


@pytest.mark.parametrize("model,hidden_size", [("qwen3-4b", 2560), ("qwen3-8b", 4096)])
def test_dflash_rejects_removed_qwen3_targets(tmp_path, model, hidden_size):
    from examples.specforge.draft_config import validate_dflash_target

    draft = load_draft_config(str(CONFIG_DIR / "qwen3.5-4b-dflash.json"))
    target = {"model_type": "qwen3", "hidden_size": hidden_size, "vocab_size": 151936, "num_hidden_layers": 36}
    with pytest.raises(ValueError, match="supports Qwen3.5"):
        validate_dflash_target(draft, target)
    result = subprocess.run(
        ["bash", str(CONFIG_DIR.parent / "scripts/run-qwen-dflash-offline.sh")],
        env={**os.environ, "DFLASH_MODEL": model},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert f"Unsupported DFLASH_MODEL: {model}" in result.stderr


def test_dflash_capture_rejects_removed_qwen3_target(monkeypatch):
    from examples.specforge.capture.dflash_patch import _model_classes
    from examples.specforge.capture.patch import run_scheduler_process_with_capture

    with pytest.raises(ValueError, match="unsupported DFlash capture model type: qwen3"):
        _model_classes("qwen3")
    monkeypatch.setenv("RELAX_SPECFORGE_CAPTURE_MODEL_TYPE", "qwen3")
    with pytest.raises(ValueError, match="unsupported offline capture model type: qwen3"):
        run_scheduler_process_with_capture()


def test_dflash_compatibility_script_defaults_to_qwen35_4b(tmp_path):
    script = CONFIG_DIR.parent / "train/scripts/run-qwen-dflash-offline.sh"
    shutil.copyfile(script, tmp_path / script.name)
    (tmp_path / "run-qwen3.5-4b-dflash-offline.sh").write_text('printf "%s\\n" "$@"\n')
    env = dict(os.environ)
    env.pop("DFLASH_MODEL", None)
    result = subprocess.run(
        ["bash", str(tmp_path / script.name), "--stages", "export"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == ["--stages", "export"]


@pytest.fixture
def hybrid_dflash_config():
    # The supplied six-layer checkpoint captures eight target layers. Depth,
    # feature count and max_window_layers must not rewrite its explicit layout.
    raw = json.loads((CONFIG_DIR / "qwen3.5-35b-a3b-dflash.json").read_text())
    raw.update(
        num_hidden_layers=6,
        intermediate_size=6144,
        num_attention_heads=32,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        sliding_window=4096,
        use_sliding_window=True,
        max_window_layers=6,
        auto_map={"AutoModel": "dflash.DFlashDraftModel"},
    )
    raw["dflash_config"] = {
        "block_size": 16,
        "mask_token_id": 248077,
        "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37],
    }
    return raw


def test_dflash_hybrid_warmup_preserves_layout_and_full_capture_context(tmp_path, hybrid_dflash_config):
    raw = make_config(tmp_path, "qwen3.5-35b-a3b")
    source = tmp_path / "draft.json"
    source.write_text(json.dumps(hybrid_dflash_config))
    original = source.read_bytes()
    raw["draft"].update(config_path=str(source), checkpoint_path=str(tmp_path / "checkpoint"))
    raw["capture"]["aux_layer_ids"] = hybrid_dflash_config["dflash_config"]["target_layer_ids"]
    config = SpecforgeWorkflowConfig.model_validate(raw)
    validate_draft_compatibility(config)
    native = DeepSeekV4DSparkConfigBuilder(config).build()
    assert native["model"]["draft_checkpoint_path"] == raw["draft"]["checkpoint_path"]
    assert load_draft_config(native["model"]["draft_model_config"]) == hybrid_dflash_config
    window = load_draft_sliding_window(str(source))
    assert window is None  # Capture must not crop the full-attention layer's context.
    mask = torch.zeros(8208, dtype=torch.long)
    mask[4100:4104] = 1
    mask[8200:8204] = 1
    ranges, retained_mask = build_compact_capture_plan(mask, window)
    assert ranges == [(0, len(mask))]
    assert torch.equal(retained_mask, mask)
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"layer_types": None}, "layer_types"),
        ({"layer_types": ["full_attention"]}, "layer_types"),
        ({"layer_types": ["unknown"] * 6}, "layer_types"),
        ({"layer_types": [[]] * 6}, "layer_types"),
        ({"use_sliding_window": False}, "use_sliding_window"),
        ({"use_sliding_window": "true"}, "use_sliding_window"),
        ({"sliding_window": None}, "sliding_window"),
        ({"sliding_window": 0}, "sliding_window"),
        ({"sliding_window": -1}, "sliding_window"),
        ({"sliding_window": True}, "sliding_window"),
        ({"sliding_window": "4096"}, "sliding_window"),
        ({"layer_types": ["full_attention"] * 6}, "no sliding_window"),
    ],
)
def test_dflash_rejects_invalid_attention_layout(hybrid_dflash_config, overrides, match):
    hybrid_dflash_config.update(overrides)
    with pytest.raises(ValueError, match=match):
        validate_dflash_config(hybrid_dflash_config)


def test_dflash_hybrid_overrides_never_rewrite_attention(tmp_path, hybrid_dflash_config):
    source = tmp_path / "draft.json"
    source.write_text(json.dumps(hybrid_dflash_config))
    original = source.read_bytes()
    assert resolve_draft_config(str(source), str(tmp_path), {}) == str(source)
    for overrides in ({"num_hidden_layers": 6}, {"block_size": 8}):
        snapshot = resolve_draft_config(str(source), str(tmp_path), overrides)
        config = load_draft_config(snapshot)
        for key in ("layer_types", "sliding_window", "use_sliding_window", "max_window_layers"):
            assert config[key] == hybrid_dflash_config[key]
        assert config["block_size"] == config["dflash_config"]["block_size"] == overrides.get("block_size", 16)
    with pytest.raises(ValueError, match="cannot resize"):
        resolve_draft_config(str(source), str(tmp_path), {"num_hidden_layers": 5})
    assert source.read_bytes() == original


@pytest.mark.parametrize("changed", [None, "layer_types", "sliding_window", "max_window_layers"])
def test_dflash_hybrid_export_preserves_attention(tmp_path, hybrid_dflash_config, changed):
    source = tmp_path / "draft.json"
    source.write_text(json.dumps(hybrid_dflash_config))
    exported = copy.deepcopy(hybrid_dflash_config)
    if changed == "layer_types":
        exported[changed] = ["full_attention"] + ["sliding_attention"] * 5
    elif changed is not None:
        exported[changed] //= 2
    destination = tmp_path / "config.json"
    destination.write_text(json.dumps(exported))
    if changed:
        with pytest.raises(ValueError, match=changed):
            normalize_dflash_export(str(tmp_path), str(source))
    else:
        normalize_dflash_export(str(tmp_path), str(source))
        expected = {k: v for k, v in hybrid_dflash_config.items() if k != "auto_map"}
        assert json.loads(destination.read_text()) == expected


@pytest.mark.parametrize("attention_backend", ["eager", "sdpa"])
def test_dflash_hybrid_cpu_warmup_update_and_export(tmp_path, hybrid_dflash_config, attention_backend):
    pytest.importorskip("specforge")
    from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
    from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
    from specforge.training.checkpoint import CheckpointManager
    from specforge.training.model_loading import warm_start_draft_model

    from examples.specforge.runner import SpecForgeRunner

    # Keep the real six-layer layout/window and eight feature layers, reducing
    # tensor widths only. Context longer than 4096 exercises distinct masks.
    raw = copy.deepcopy(hybrid_dflash_config)
    raw.update(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=64,
        block_size=4,
        eos_token_id=2,
    )
    raw["dflash_config"].update(block_size=4, mask_token_id=63)
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(raw))
    validate_dflash_config(raw)
    config = AutoDraftModelConfig.from_file(str(path))
    config._attn_implementation = attention_backend
    source = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
    checkpoint = tmp_path / "warmup"
    source.save_pretrained(checkpoint)
    # Match the released checkpoint's nested-only block_size metadata.
    source_config = json.loads((checkpoint / "config.json").read_text())
    source_config.pop("block_size")
    (checkpoint / "config.json").write_text(json.dumps(source_config))
    model = AutoDraftModel.from_config(config, torch_dtype=torch.float32)
    warm_start_draft_model(model, str(checkpoint), draft_config=config, strategy="dflash")
    for expected, actual in zip(source.parameters(), model.parameters()):
        torch.testing.assert_close(actual, expected)

    wrapper = OnlineDFlashModel(
        draft_model=model,
        target_lm_head=torch.nn.Linear(16, 64, bias=False).requires_grad_(False),
        target_embed_tokens=torch.nn.Embedding(64, 16).requires_grad_(False),
        mask_token_id=63,
        block_size=4,
        attention_backend=attention_backend,
        num_anchors=1,
    )
    masks = []

    def capture_mask(module, args, kwargs):
        masks.append(kwargs["attention_mask"])

    handles = [layer.register_forward_pre_hook(capture_mask, with_kwargs=True) for layer in model.layers]
    length = 4104
    loss_mask = torch.zeros(1, length)
    loss_mask[:, -4:] = 1
    before = model.fc.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    try:
        loss, _, _ = wrapper(
            input_ids=torch.arange(length).remainder(64).unsqueeze(0),
            hidden_states=torch.randn(1, length, 16 * 8),
            loss_mask=loss_mask,
        )
        assert torch.isfinite(loss)
        loss.backward()
    finally:
        for handle in handles:
            handle.remove()
    assert len(masks) == 6
    assert all(not mask[0, 0, 0, 0] for mask in masks[:5])
    assert masks[5][0, 0, 0, 0]  # The full layer still sees the first context token.
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.fc.weight)
    manager = CheckpointManager(str(tmp_path / "run"), "hybrid", max_checkpoints=1)
    manager.save({"draft_state_dict": model.state_dict()}, step=1)
    runner = SpecForgeRunner(str(tmp_path / "logs"))
    exported = tmp_path / "exported"
    try:
        runner.export_to_hf(str(tmp_path / "run/hybrid-latest"), str(path), str(exported))
    finally:
        runner.stop()
    normalize_dflash_export(str(exported), str(path))
    reloaded = AutoDraftModel.from_pretrained(str(exported))
    for key in ("layer_types", "sliding_window", "use_sliding_window", "max_window_layers"):
        assert getattr(reloaded.config, key) == raw[key]
    for expected, actual in zip(model.parameters(), reloaded.parameters()):
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.01, atol=0.001)
