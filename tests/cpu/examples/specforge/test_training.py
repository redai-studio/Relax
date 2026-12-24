# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import pickle
import signal
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from examples.specforge.config import SpecforgeWorkflowConfig
from examples.specforge.data.capture.client import capture_preformatted
from examples.specforge.data.capture.patch import run_scheduler_process_with_capture
from examples.specforge.train import parse_args, resolve_workflow, resolve_workflow_config
from examples.specforge.training.config import OfflineConfigBuilder
from examples.specforge.training.draft_config import resolve_draft_config
from examples.specforge.training.stages import NodeTraining
from examples.specforge.training.worker import train_rank
from examples.specforge.workflow import run_workflow


@pytest.mark.parametrize("layers", [[42, 41, 40], [40, 40, 42]])
def test_dspark_rejects_ambiguous_capture_order(offline_recipe, layers):
    from examples.specforge.training.draft_config import validate_draft_config

    draft = json.loads(Path(offline_recipe("deepseek-v4-dspark")["draft"]["config_path"]).read_text())
    draft["dflash_config"]["target_layer_ids"] = layers
    with pytest.raises(ValueError, match="target_layer_ids"):
        validate_draft_config(draft)


@pytest.mark.parametrize("raw_data", [False, True])
def test_driver_trains_only_after_its_features_are_ready(offline_recipe, raw_data):
    workflow = offline_recipe("deepseek-v4-dspark")
    train = Mock()
    prepare = Mock(side_effect=ValueError("invalid features"))
    if raw_data:
        workflow["data_preparation"] = {"source": "/unused", "target_revision": "v1"}
        with pytest.raises(ValueError, match="invalid features"):
            run_workflow(workflow, node_group="test", prepare_features=prepare, train_on_nodes=train)
        prepare.assert_called_once_with(workflow, node_group="test")
        train.assert_not_called()
    else:
        run_workflow(workflow, node_group="test", prepare_features=prepare, train_on_nodes=train)
        prepare.assert_not_called()
        (config,) = train.call_args.args
        assert config.data.hidden_states_path == workflow["data"]["hidden_states_path"]
        assert train.call_args.kwargs == {"node_group": "test"}


def test_exact_resume_keeps_the_shared_draft_path_and_packaged_bytes(offline_recipe, tmp_path):
    workflow = offline_recipe("deepseek-v4-dspark")
    source = Path(workflow["draft"]["config_path"]).resolve()
    run_dir = workflow["run"]["output_dir"]
    assert resolve_draft_config(str(source), run_dir, {}) == str(source)
    paths = []
    for package in ("_ray_pkg_first", "_ray_pkg_second"):
        copy = tmp_path / package / source.name
        copy.parent.mkdir()
        copy.write_bytes(source.read_bytes())
        paths.append(resolve_draft_config(str(copy), run_dir, {}))
    assert paths[0] == paths[1]
    assert Path(paths[0]).is_relative_to(run_dir)
    assert Path(paths[0]).read_bytes() == source.read_bytes()
    copy.write_bytes(source.read_bytes() + b"\n")
    assert resolve_draft_config(str(copy), run_dir, {}) != paths[0]


def test_shared_recipe_can_use_an_uploaded_model_preset(offline_recipe, tmp_path):
    raw = offline_recipe("deepseek-v4-dspark")
    draft = Path(raw["draft"]["config_path"])
    raw["draft"]["config_path"] = f"examples/specforge/configs/draft_models/{draft.name}"
    raw["data"]["hidden_states_path"] = "features"
    (tmp_path / "workflow.yaml").write_text(yaml.safe_dump({"specforge_workflow": raw}))
    args = parse_args(["--config", "workflow.yaml", "--path-base-dir", str(tmp_path)])
    workflow = resolve_workflow(args)
    assert workflow["draft"]["config_path"] == str(draft.resolve())
    assert workflow["data"]["hidden_states_path"] == str(tmp_path / "features")
    original = deepcopy(raw)
    assert resolve_workflow_config(raw, path_base_dir=tmp_path) == workflow
    assert raw == original


def test_example_workers_load_in_a_new_interpreter():
    payload = pickle.dumps((capture_preformatted, run_scheduler_process_with_capture, train_rank))
    subprocess.run(
        [sys.executable, "-c", "import pickle,sys; pickle.load(sys.stdin.buffer)"],
        input=payload,
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("recipe", "outcome"),
    [("deepseek-v4-dspark", "success"), ("qwen3.5-4b-dflash", "error"), ("deepseek-v4-dspark", "signal")],
)
def test_recipe_reaches_specforge_rank_and_releases_distributed_state(
    offline_recipe, tmp_path, monkeypatch, recipe, outcome
):
    application = pytest.importorskip("specforge.application")
    import torch.distributed as dist
    from specforge import distributed

    raw = offline_recipe(recipe)
    target = Path(raw["target"]["model_path"])
    target.mkdir()
    target_config = {"model_type": "deepseek_v4"}
    if raw["draft"].get("algorithm", "dspark") == "dflash":
        raw["target"].pop("embedding_key", None)
        target_config = {
            "model_type": "qwen3_5",
            "text_config": {"num_hidden_layers": 32, "hidden_size": 2560, "vocab_size": 248320},
        }
    (target / "config.json").write_text(json.dumps(target_config))
    features = Path(raw["data"]["hidden_states_path"])
    features.mkdir()
    (features / "precomputed.ckpt.gz").touch()
    for i in range(6):
        (features / f"{i}.ckpt").touch()
    (features / "partial.ckpt.tmp").touch()
    raw["training"].update(num_epochs=2, accumulation_steps=3, batch_size=1, max_steps=None)
    config = SpecforgeWorkflowConfig.model_validate(raw, context={"ray_managed": True})
    workflow = NodeTraining(config)
    workflow.prepare()

    # DistributedSampler pads 7 samples to 4 per rank. Eight micro-batches
    # span two epochs: two complete updates, then two discarded micro-batches.
    recipe_path = tmp_path / "run/control/specforge_resolved.yaml"
    assert yaml.safe_load(recipe_path.read_text())["training"]["max_steps"] == 2
    application_run = Mock()
    if outcome == "error":
        application_run.run.side_effect = RuntimeError("rank failed")
    init, destroy = Mock(), Mock()
    for name, value in {
        "WORLD_SIZE": "2",
        "RANK": "0",
        "LOCAL_RANK": "0",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("FSDP_SHARDING", "")
    monkeypatch.setenv("FSDP_NO_SYNC_ACCUM", "")
    monkeypatch.setattr(distributed, "init_distributed", init)
    monkeypatch.setattr(distributed, "destroy_distributed", destroy)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(application, "build_application_run", lambda resolved: application_run)
    monkeypatch.setattr(workflow.runner, "train", lambda path, **kwargs: train_rank(path))
    previous = {}
    cleanup_finished = []

    def unhandled_signal(signum, frame):
        raise AssertionError(f"training did not handle signal {signum}")

    def cleanup():
        # Exercise real signal delivery while upstream cleanup is in progress.
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            os.kill(os.getpid(), sig)
        cleanup_finished.append(True)

    if outcome == "signal":
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[sig] = signal.signal(sig, unhandled_signal)
        application_run.run.side_effect = lambda: os.kill(os.getpid(), signal.SIGTERM)
        destroy.side_effect = cleanup
    try:
        if outcome == "error":
            with pytest.raises(RuntimeError, match="rank failed"):
                workflow.train()
        elif outcome == "signal":
            with pytest.raises(SystemExit) as received:
                workflow.train()
            assert received.value.code == 128 + signal.SIGTERM
            assert cleanup_finished == [True]
            assert all(signal.getsignal(sig) is unhandled_signal for sig in previous)
        else:
            workflow.train()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    init.assert_called_once()
    application_run.run.assert_called_once_with()
    destroy.assert_called_once_with()


def test_dflash_schema_loads_qwen35_target_embeddings_without_cli(offline_recipe, tmp_path):
    target_utils = pytest.importorskip("specforge.modeling.target.target_utils")
    import torch
    from safetensors.torch import save_file

    raw = offline_recipe("qwen3.5-4b-dflash")
    raw["target"].pop("embedding_key", None)
    target = Path(raw["target"]["model_path"])
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "tie_word_embeddings": False,
                "text_config": {"model_type": "qwen3_5_text", "vocab_size": 3, "hidden_size": 2},
            }
        )
    )
    embeddings = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)
    head = torch.tensor([[6.0, 5.0], [4.0, 3.0], [2.0, 1.0]], dtype=torch.bfloat16)
    save_file(
        {"model.language_model.embed_tokens.weight": embeddings, "lm_head.weight": head}, target / "model.safetensors"
    )
    recipe = OfflineConfigBuilder(SpecforgeWorkflowConfig.model_validate(raw)).build()
    model = recipe["model"]
    loaded = target_utils.TargetEmbeddingsAndHead.from_pretrained(
        model["target_model_path"],
        embed_key=model["embedding_key"],
        lm_head_key=model["lm_head_key"],
        device="cpu",
    )
    torch.testing.assert_close(loaded.embed_tokens(torch.tensor([2, 0])), embeddings[[2, 0]], rtol=0, atol=0)
    torch.testing.assert_close(loaded.lm_head.weight, head, rtol=0, atol=0)


def test_dflash_kimi_k3_warm_start_loads_archived_draft_and_frozen_target(offline_recipe, tmp_path, monkeypatch):
    pytest.importorskip("specforge.application")
    import torch
    from safetensors.torch import save_file
    from specforge.application import resolve_run
    from specforge.config import Config
    from specforge.modeling.auto import AutoDraftModel
    from specforge.training.assembly import build_model_bundle
    from transformers import Qwen3Config

    monkeypatch.setenv("SPECFORGE_DEVICE", "cpu")
    raw = offline_recipe("kimi-k3-dflash")
    raw["target"].pop("embedding_key", None)
    raw["target"].pop("lm_head_key", None)
    target = Path(raw["target"]["model_path"])
    target.mkdir()
    text = {"model_type": "kimi_linear", "num_hidden_layers": 93, "vocab_size": 32, "hidden_size": 8}
    (target / "config.json").write_text(json.dumps({"model_type": "kimi_k3", "text_config": text}))
    # Both frozen tensors live in the same shard in the Kimi-K3 HF weight index.
    embedding = torch.arange(256, dtype=torch.bfloat16).reshape(32, 8)
    weights = {"language_model.model.embed_tokens.weight": embedding, "language_model.lm_head.weight": -embedding}
    save_file(weights, target / "shard.safetensors")
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "shard.safetensors")})
    )

    # Keep the released layer layout, but shrink the tensors for CPU. The
    # original modal-labs/Kimi-K3-DFlash archive has only a nested block_size.
    draft = json.loads(Path(raw["draft"].pop("config_path")).read_text())
    draft.update(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    draft["dflash_config"]["mask_token_id"] = 31
    checkpoint = tmp_path / "warm"
    checkpoint.mkdir()
    original = AutoDraftModel.from_config(Qwen3Config.from_dict(draft), torch_dtype=torch.bfloat16)
    save_file(original.state_dict(), checkpoint / "model.safetensors")
    del draft["block_size"]
    archived = json.dumps(draft).encode()
    (checkpoint / "config.json").write_bytes(archived)
    raw["draft"]["checkpoint_path"] = str(checkpoint)
    raw["training"]["attention_backend"] = "sdpa"
    del raw["capture"]["aux_layer_ids"]

    resolved = resolve_workflow_config(raw)
    workflow = SpecforgeWorkflowConfig.model_validate(resolved)
    recipe = Config.model_validate(OfflineConfigBuilder(workflow).build())
    bundle = build_model_bundle(recipe, algorithm=resolve_run(recipe).algorithm)
    assert (checkpoint / "config.json").read_bytes() == archived
    assert bundle.capture_layers == workflow.capture.aux_layer_ids == [19, 37, 54, 66, 78, 90]
    assert bundle.model.block_size == 16
    torch.testing.assert_close(bundle.draft_model.state_dict(), original.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(bundle.model.embed_tokens.weight, embedding, rtol=0, atol=0)
    torch.testing.assert_close(bundle.model.lm_head.weight, -embedding, rtol=0, atol=0)
    assert not bundle.model.embed_tokens.weight.requires_grad and not bundle.model.lm_head.weight.requires_grad


def test_dflash_kimi_k3_rejects_dsa_and_wrong_checkpoint_keys(offline_recipe):
    raw = offline_recipe("kimi-k3-dflash")
    target = Path(raw["target"]["model_path"])
    target.mkdir()
    text = {"model_type": "kimi_linear", "num_hidden_layers": 93, "vocab_size": 163840, "hidden_size": 7168}
    config = {"model_type": "kimi_k3", "text_config": text}
    (target / "config.json").write_text(json.dumps(config))
    resolve_workflow_config(raw)
    raw["target"]["lm_head_key"] = "lm_head.weight"
    with pytest.raises(ValueError, match="lm_head_key"):
        resolve_workflow_config(raw)
    raw["target"]["lm_head_key"] = "language_model.lm_head.weight"
    text["dsa_config"] = {"index_topk": 2048}
    (target / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="DSA"):
        resolve_workflow_config(raw)


@pytest.mark.parametrize(
    ("single_file", "batch_size", "epochs", "accumulation", "expected"),
    [(False, 2, 3, 4, 2), (True, 1, 3, 2, 1), (True, 2, 1, 1, None)],
)
def test_offline_steps_respect_sampler_padding_and_complete_windows(
    offline_recipe, tmp_path, single_file, batch_size, epochs, accumulation, expected
):
    pytest.importorskip("specforge.training.schedule")
    from specforge.training.schedule import validate_fixed_accumulation_plan

    raw = offline_recipe("deepseek-v4-dspark")
    features = Path(raw["data"]["hidden_states_path"])
    if single_file:
        # Upstream accepts an explicitly selected file regardless of suffix.
        features.write_bytes(b"listed without reading the payload")
        samples_per_rank = 1
    else:
        nested = features / "nested"
        nested.mkdir(parents=True)
        for index in range(12):
            (features / f"{index}.ckpt").touch()
        (nested / "compressed.ckpt.gz").touch()
        excluded = tmp_path / "outside"
        excluded.mkdir()
        for index in range(3):
            (nested / f"pending-{index}.ckpt.tmp").touch()
            (excluded / f"unselected-{index}.ckpt").touch()
        (features / "directory_link").symlink_to(excluded, target_is_directory=True)
        # 13 records on 2 ranks pad to 7/rank; batch size 2 drops one each
        # epoch. Three epochs yield 9 micro-batches and 2 full windows of 4.
        samples_per_rank = 7
    raw["training"].update(batch_size=batch_size, num_epochs=epochs, accumulation_steps=accumulation, max_steps=None)
    workflow = NodeTraining(SpecforgeWorkflowConfig.model_validate(raw))
    if expected is None:
        with pytest.raises(ValueError, match="no complete optimizer step"):
            workflow.prepare()
        assert not (tmp_path / "run/control/specforge_resolved.yaml").exists()
        return
    workflow.prepare()
    resolved = yaml.safe_load((tmp_path / "run/control/specforge_resolved.yaml").read_text())
    assert resolved["training"]["max_steps"] == expected
    validate_fixed_accumulation_plan(
        num_samples=samples_per_rank,
        batch_size=batch_size,
        accumulation_steps=accumulation,
        num_epochs=epochs,
        max_steps=resolved["training"]["max_steps"],
    )


def test_training_worker_rejects_wrong_topology_before_initialization(offline_recipe, tmp_path, monkeypatch):
    distributed = pytest.importorskip("specforge.distributed")
    raw = offline_recipe("deepseek-v4-dspark")
    recipe = OfflineConfigBuilder(SpecforgeWorkflowConfig.model_validate(raw)).build()
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    init = Mock()
    monkeypatch.setattr(distributed, "init_distributed", init)
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(ValueError, match="configured trainer topology"):
        train_rank(str(recipe_path))
    init.assert_not_called()


@pytest.mark.parametrize("role", ["producer", "consumer"])
def test_offline_role_rejects_split_training(offline_recipe, role):
    raw = offline_recipe("qwen3.5-4b-dflash")
    raw["training"]["role"] = role
    with pytest.raises(ValueError, match=r"training\.role"):
        SpecforgeWorkflowConfig.model_validate(raw)
