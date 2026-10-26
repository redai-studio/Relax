# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from examples.specforge import workflow as workflow_module
from examples.specforge.schema import SpecforgeWorkflowConfig


@pytest.fixture
def make_workflow(tmp_path, monkeypatch):
    def make(
        num_samples=10, *, nnodes=1, nproc_per_node=2, batch_size=1, num_epochs=3, accumulation_steps=4, max_steps=None
    ):
        template = Path(__file__).resolve().parents[3] / "examples/specforge/configs/deepseek-v4-dspark-offline.yaml"
        raw = yaml.safe_load(template.read_text())["specforge_workflow"]
        features = tmp_path / "features"
        records = features / "rows_0"
        records.mkdir(parents=True)
        for index in range(num_samples):
            suffix = ".ckpt.gz" if index % 2 else ".ckpt"
            (records / f"data_{index}{suffix}").touch()
        (records / "incomplete.ckpt.tmp").touch()
        (features / "manifest.json").touch()
        raw["run"].update(output_dir=str(tmp_path / "output"), stages=["train"])
        raw["topology"] = {"nnodes": nnodes, "nproc_per_node": nproc_per_node}
        raw["data"]["hidden_states_path"] = str(features)
        raw["training"].update(
            batch_size=batch_size, num_epochs=num_epochs, accumulation_steps=accumulation_steps, max_steps=max_steps
        )
        config = SpecforgeWorkflowConfig.model_validate(raw, context={"ray_managed": True})
        workflow = workflow_module.SpecForgeWorkflow(config)
        monkeypatch.setattr(workflow_module, "validate_draft_compatibility", lambda config: None)
        monkeypatch.setattr(workflow, "_maybe_init_draft", lambda: None)
        planned, trained = [], []
        workflow.runner = SimpleNamespace(
            plan=lambda path: planned.append(yaml.safe_load(Path(path).read_text())),
            train=lambda path, **kwargs: trained.append(yaml.safe_load(Path(path).read_text())),
            planned=planned,
            trained=trained,
        )
        return workflow

    return make


@pytest.mark.parametrize(
    ("num_samples", "nnodes", "nproc_per_node", "batch_size", "num_epochs", "accumulation_steps", "expected"),
    [
        (10, 1, 2, 1, 3, 4, 3),  # 15 micro-batches: drop only the final 3.
        (9, 2, 2, 2, 3, 2, 1),  # DP padding, then loader drop_last, over two nodes.
        (10, 1, 2, 1, 2, 2, 5),  # Accumulation crosses epoch boundaries.
        (8, 1, 2, 1, 1, 4, 1),  # No tail.
        (10, 1, 2, 1, None, 4, 1),  # SpecForge defaults to one epoch.
        (7, 1, 2, 1, 3, 4, 3),  # Pad to four samples per rank, not three.
    ],
)
def test_specforge_schedule_reaches_trainer(
    make_workflow, num_samples, nnodes, nproc_per_node, batch_size, num_epochs, accumulation_steps, expected
):
    workflow = make_workflow(
        num_samples,
        nnodes=nnodes,
        nproc_per_node=nproc_per_node,
        batch_size=batch_size,
        num_epochs=num_epochs,
        accumulation_steps=accumulation_steps,
    )
    workflow.prepare()
    workflow.train()

    assert workflow.runner.planned[0]["training"]["max_steps"] == expected
    assert workflow.runner.trained == workflow.runner.planned
    assert workflow.config.training.max_steps is None


def test_specforge_schedule_recounts_on_prepare_and_preserves_resume_horizon(make_workflow):
    workflow = make_workflow()
    workflow.prepare()
    assert workflow.runner.planned[-1]["training"]["max_steps"] == 3

    features = Path(workflow.config.data.hidden_states_path)
    for index in range(4):
        (features / f"extra_{index}.ckpt").touch()
    workflow.prepare()
    assert workflow.runner.planned[-1]["training"]["max_steps"] == 5

    workflow.config.training.resume_from = "existing-checkpoint"
    workflow.prepare()
    assert workflow.runner.planned[-1]["training"]["max_steps"] == 5


def test_specforge_schedule_preserves_explicit_limit(make_workflow, tmp_path):
    workflow = make_workflow(max_steps=2)
    workflow.config.data.hidden_states_path = str(tmp_path / "unused-features")
    workflow.prepare()
    assert workflow.runner.planned[0]["training"]["max_steps"] == 2


def test_specforge_schedule_export_does_not_require_features(make_workflow, tmp_path):
    workflow = make_workflow()
    workflow.config.run.stages = ["export"]
    workflow.config.data.hidden_states_path = str(tmp_path / "unused-features")
    workflow.prepare()
    assert "max_steps" not in workflow.runner.planned[0]["training"]


@pytest.mark.parametrize("num_samples, batch_size, accumulation_steps", [(0, 1, 4), (1, 2, 4), (1, 1, 4)])
def test_specforge_schedule_rejects_zero_updates(make_workflow, num_samples, batch_size, accumulation_steps):
    workflow = make_workflow(num_samples, batch_size=batch_size, accumulation_steps=accumulation_steps)
    with pytest.raises(ValueError, match="no complete optimizer step"):
        workflow.prepare()
    assert not workflow.runner.planned


def test_specforge_schedule_rejects_missing_features(make_workflow, tmp_path):
    workflow = make_workflow()
    workflow.config.data.hidden_states_path = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="offline hidden states path"):
        workflow.prepare()


@pytest.mark.parametrize("field", ["batch_size", "num_epochs", "accumulation_steps"])
def test_specforge_schedule_rejects_nonpositive_settings(make_workflow, field):
    workflow = make_workflow()
    setattr(workflow.config.training, field, 0)
    with pytest.raises(ValueError, match="must all be positive"):
        workflow.prepare()


@pytest.mark.parametrize("existing_latest,new_save", [(False, None), (True, None), (True, "new"), (True, "same")])
def test_specforge_resume_exports_the_checkpoint_used_by_this_run(make_workflow, tmp_path, existing_latest, new_save):
    workflow = make_workflow()
    workflow.config.run.stages = ["train", "export"]
    workflow.config.export.format = "hf"
    resumed = tmp_path / "external-checkpoint"
    resumed.mkdir()
    (resumed / "training_state.pt").write_bytes(b"resumed")
    workflow.config.training.resume_from = str(resumed)
    output = Path(workflow.config.run.output_dir)
    output.mkdir()
    latest = output / f"{workflow.config.run.id}-latest"
    previous = output / f"{workflow.config.run.id}-step3"
    if existing_latest:
        previous.mkdir()
        (previous / "training_state.pt").write_bytes(b"stale")
        latest.symlink_to(previous.name)

    def train(path, **kwargs):
        if new_save:
            checkpoint = previous if new_save == "same" else output / f"{workflow.config.run.id}-step4"
            checkpoint.mkdir(exist_ok=True)
            # Atomic replacement also changes identity when the final step path is reused.
            temporary = checkpoint / "training_state.pt.tmp"
            temporary.write_bytes(b"trained")
            temporary.replace(checkpoint / "training_state.pt")
            latest.unlink(missing_ok=True)
            latest.symlink_to(checkpoint.name)

    exported = []
    workflow.runner.train = train
    workflow.runner.export_to_hf = lambda checkpoint, *args: exported.append(
        (Path(checkpoint) / "training_state.pt").read_bytes()
    )
    workflow.prepare()
    workflow.train()
    workflow.export()
    assert exported == [b"trained" if new_save else b"resumed"]
