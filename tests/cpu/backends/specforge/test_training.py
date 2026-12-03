# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from relax.backends.specforge.data.capture.client import capture_preformatted
from relax.backends.specforge.data.capture.patch import run_scheduler_process_with_capture
from relax.backends.specforge.schema import SpecforgeWorkflowConfig
from relax.backends.specforge.worker import train_rank
from relax.backends.specforge.workflow import SpecForgeWorkflow


def test_workers_load_in_a_new_interpreter_without_examples():
    payload = pickle.dumps((capture_preformatted, run_scheduler_process_with_capture))
    subprocess.run(
        [sys.executable, "-c", "import pickle,sys; sys.modules['examples']=None; pickle.load(sys.stdin.buffer)"],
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
    for i in range(7):
        (features / f"{i}.ckpt").touch()
    (features / "partial.ckpt.tmp").touch()
    raw["training"].update(num_epochs=3, accumulation_steps=4, batch_size=1, max_steps=None)
    config = SpecforgeWorkflowConfig.model_validate(raw, context={"ray_managed": True})
    workflow = SpecForgeWorkflow(config)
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
