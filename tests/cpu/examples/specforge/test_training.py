# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from examples.specforge.config import SpecforgeWorkflowConfig
from examples.specforge.data.capture.client import capture_preformatted
from examples.specforge.data.capture.patch import run_scheduler_process_with_capture
from examples.specforge.train import parse_args, resolve_workflow
from examples.specforge.training.draft_config import resolve_draft_config
from examples.specforge.training.stages import NodeTraining
from examples.specforge.training.worker import train_rank
from examples.specforge.workflow import run_workflow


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


def test_example_workers_load_in_a_new_interpreter():
    payload = pickle.dumps((capture_preformatted, run_scheduler_process_with_capture, train_rank))
    subprocess.run(
        [sys.executable, "-c", "import pickle,sys; pickle.load(sys.stdin.buffer)"],
        input=payload,
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(("recipe", "rank_fails"), [("deepseek-v4-dspark", False), ("qwen3.5-4b-dflash", True)])
def test_recipe_reaches_specforge_rank_and_releases_distributed_state(
    offline_recipe, tmp_path, monkeypatch, recipe, rank_fails
):
    application = pytest.importorskip("specforge.application")
    from specforge import distributed

    raw = offline_recipe(recipe)
    target = Path(raw["target"]["model_path"])
    target.mkdir()
    target_config = {"model_type": "deepseek_v4"}
    if raw["draft"].get("algorithm", "dspark") == "dflash":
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
    raw["training"].update(num_epochs=3, accumulation_steps=4, batch_size=1, max_steps=None)
    config = SpecforgeWorkflowConfig.model_validate(raw, context={"ray_managed": True})
    workflow = NodeTraining(config)
    workflow.prepare()

    # DistributedSampler pads 7 samples to 4 per rank. Three epochs give 3 complete updates.
    recipe_path = tmp_path / "run/control/specforge_resolved.yaml"
    assert yaml.safe_load(recipe_path.read_text())["training"]["max_steps"] == 3
    application_run = Mock()
    if rank_fails:
        application_run.run.side_effect = RuntimeError("rank failed")
    init, destroy = Mock(), Mock()
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("FSDP_SHARDING", "")
    monkeypatch.setenv("FSDP_NO_SYNC_ACCUM", "")
    monkeypatch.setattr(distributed, "init_distributed", init)
    monkeypatch.setattr(distributed, "destroy_distributed", destroy)
    monkeypatch.setattr(application, "build_application_run", lambda resolved: application_run)
    monkeypatch.setattr(workflow.runner, "train", lambda path, **kwargs: train_rank(path))
    if rank_fails:
        with pytest.raises(RuntimeError, match="rank failed"):
            workflow.train()
    else:
        workflow.train()
    init.assert_called_once()
    application_run.run.assert_called_once_with()
    destroy.assert_called_once_with()


@pytest.mark.parametrize("role", ["producer", "consumer"])
def test_offline_role_rejects_split_training(offline_recipe, role):
    raw = offline_recipe("qwen3.5-4b-dflash")
    raw["training"]["role"] = role
    with pytest.raises(ValueError, match=r"training\.role"):
        SpecforgeWorkflowConfig.model_validate(raw)
