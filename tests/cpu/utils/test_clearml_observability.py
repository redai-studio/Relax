# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU-only ClearML startup snapshots; no Ray, SDK network or GPU."""

import importlib.util
import json
import sys
import threading
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.utils.agentic_obs import tracking, writers
from relax.utils.agentic_obs.startup import record_run_startup
from relax.utils.logging_utils import configure_logger
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


@pytest.fixture
def adapter_class(monkeypatch):
    configure_logger()  # Initialize before pytest installs its log capture handler.
    monkeypatch.setitem(sys.modules, "relax.utils.misc", SimpleNamespace(SingletonMeta=type))
    path = Path(__file__).resolve().parents[3] / "relax/utils/metrics/adapters/clearml.py"
    spec = importlib.util.spec_from_file_location("_clearml_adapter_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module._ClearMLAdapter
    monkeypatch.setattr(cls, "_get_task_info", lambda self, args: ("project", "experiment", []))
    monkeypatch.setattr(cls, "_connect_git_metadata", Mock())
    return cls


@pytest.fixture
def args(tmp_path):
    return Namespace(
        use_clearml=True,
        clearml_resume_task_id=None,
        dump_agentic_obs=str(tmp_path),
        agentic_obs_run_id="run-1",
        dump_agentic_obs_media=False,
        reward_key=None,
        rollout_batch_size=None,
        agentic_custom_advantage_path=None,
        start_rollout_id=None,
        n_samples_per_prompt=1,
        advantage_estimator="grpo",
    )


@pytest.fixture(autouse=True)
def drain():
    writers.close_observation_writers()
    yield
    writers.close_observation_writers()


def install_task(monkeypatch, task_id="task-1"):
    task = Mock()
    task.id = task_id
    task.get_output_log_web_page.return_value = f"https://clearml.example/experiments/{task_id}"
    monkeypatch.setitem(sys.modules, "clearml", SimpleNamespace(Task=SimpleNamespace(init=Mock(return_value=task))))
    return task


def test_clearml_resume_task_id_cli(arguments_module):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)

    assert parser.parse_args(["--use-clearml"]).clearml_resume_task_id is None
    parsed = parser.parse_args(["--use-clearml", "--clearml-resume-task-id", "task-1"])
    assert parsed.clearml_resume_task_id == "task-1"


@pytest.mark.parametrize("initial_id", [None, "", "   "])
def test_clearml_preserves_absolute_steps_across_restarts(args, monkeypatch, adapter_class, initial_id):
    args.dump_agentic_obs = None
    task = install_task(monkeypatch)
    init = sys.modules["clearml"].Task.init

    for start, stop in ((0, 10), (10, 25), (25, 50)):
        args.clearml_resume_task_id = f" {task.id} " if start else initial_id
        adapter = adapter_class(args)
        options = init.call_args.kwargs
        if start == 0:
            assert options["reuse_last_task_id"] is False
            assert options["continue_last_task"] is False
        else:
            assert options["reuse_last_task_id"] == task.id
            offset = options["continue_last_task"]
            assert type(offset) is int and offset == 0
        for step in range(start, stop):
            adapter.log({"train/loss": 0.5, "rollout/raw_reward": 1.0}, step)
        adapter.log({"eval/reward": 0.75}, start)
        adapter.finish()

    calls = task.get_logger.return_value.report_scalar.call_args_list
    for title in ("train", "rollout", "eval"):
        steps = [call.kwargs["iteration"] for call in calls if call.kwargs["title"] == title]
        assert steps == ([0, 10, 25] if title == "eval" else list(range(50)))


def test_clearml_warns_and_keeps_logging_when_resume_falls_back(args, monkeypatch, adapter_class, caplog):
    args.dump_agentic_obs = None
    args.clearml_resume_task_id = "requested-id"
    task = install_task(monkeypatch, task_id="actual-id")

    adapter = adapter_class(args)
    adapter.log({"train/loss": 0.5}, step=10)
    adapter.finish()

    assert any(
        record.levelname == "WARNING" and args.clearml_resume_task_id in record.message and task.id in record.message
        for record in caplog.records
    )
    task.get_logger.return_value.report_scalar.assert_called_once_with(
        title="train", series="loss", value=0.5, iteration=10
    )


def test_clearml_metadata_accepts_typed_megatron_options(tmp_path, monkeypatch):
    import torch

    from relax.utils.metrics.adapters.clearml import _ClearMLAdapter

    adapter = object.__new__(_ClearMLAdapter)
    adapter._task = Mock()
    monkeypatch.setattr(adapter, "_run_git_command", lambda *_: "")
    args = Namespace(params_dtype=torch.bfloat16, save=tmp_path, overrides={"moe.layers": 40})
    adapter._connect_git_metadata(args)

    sections = {call.kwargs["name"]: call.args[0] for call in adapter._task.connect_configuration.call_args_list}
    assert sections["Hyperparameters"] == {
        "params_dtype": "torch.bfloat16",
        "save": str(tmp_path),
        "overrides": {"moe.layers": 40},
    }
    assert json.loads(sections["config"]["config json"]) == sections["Hyperparameters"]
    assert args.params_dtype is torch.bfloat16


def test_clearml_binding_uses_existing_startup_stream(args, tmp_path, monkeypatch, adapter_class):
    install_task(monkeypatch)
    adapter_class(args)
    writers.close_observation_writers()
    record_run_startup(Namespace(**vars(args)))
    writers.close_observation_writers()
    records = [json.loads(line) for line in (tmp_path / "run-1/stages/startup.jsonl").read_text().splitlines()]
    assert records[1]["run_config"]["clearml_task"] == {
        "task_id": "task-1",
        "url": "https://clearml.example/experiments/task-1",
    }
    assert not (tmp_path / "run-1/run_metadata").exists()
    manifest = json.loads((tmp_path / "run-1/manifest.json").read_text())
    assert "run_metadata" not in manifest["streams"]


def test_disabled_observation_does_not_access_sdk_link(args, monkeypatch, adapter_class):
    args.dump_agentic_obs = None
    task = install_task(monkeypatch)
    adapter_class(args)
    task.get_output_log_web_page.assert_not_called()


@pytest.mark.parametrize("failure", ["url", "enqueue", "queue_full"])
def test_metadata_failure_preserves_metrics(args, monkeypatch, adapter_class, failure):
    task = install_task(monkeypatch)
    if failure == "url":
        task.get_output_log_web_page.side_effect = OSError("unavailable")
    elif failure == "enqueue":
        monkeypatch.setattr(tracking, "submit_background", Mock(side_effect=OSError("unavailable")))
    else:
        monkeypatch.setattr(tracking, "submit_background", Mock(return_value=False))
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(floating=float, integer=int))
    monkeypatch.setitem(sys.modules, "pandas", SimpleNamespace(DataFrame=type("DataFrame", (), {})))
    adapter = adapter_class(args)
    adapter.log({"train/loss": 0.5}, step=7)
    adapter.finish()
    task.close.assert_called_once()
    writers.close_observation_writers()


@pytest.mark.parametrize("stall", ["sdk", "disk"])
def test_stalled_observation_does_not_block_adapter_or_cleanup(args, monkeypatch, adapter_class, stall):
    task = install_task(monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def get_url(*unused):
        entered.set()
        release.wait(5)
        return "https://clearml.example/experiments/task-1"

    if stall == "sdk":
        task.get_output_log_web_page.side_effect = get_url
    else:
        monkeypatch.setattr(tracking, "atomic_write_json", get_url)
    try:
        started = time.monotonic()
        adapter = adapter_class(args)
        assert entered.wait(1)
        adapter.finish()
        task.close.assert_called_once()
        writers.close_observation_writers()
        assert time.monotonic() - started < 2
    finally:
        release.set()


def test_restart_snapshots_keep_previous_startup_links(args, tmp_path, monkeypatch, adapter_class):
    for task_id in ("first", "second"):
        install_task(monkeypatch, task_id)
        adapter_class(args)
        writers.close_observation_writers()
        record_run_startup(Namespace(**vars(args)))
        writers.close_observation_writers()
    records = [json.loads(line) for line in (tmp_path / "run-1/stages/startup.jsonl").read_text().splitlines()]
    assert [record["run_config"]["clearml_task"]["task_id"] for record in records[1::2]] == ["first", "second"]
    assert not (tmp_path / "run-1/stages/clearml.jsonl").exists()


@pytest.mark.parametrize("content", [None, "broken json", "[]", '{"task_id": "only-id"}'])
def test_missing_or_invalid_snapshot_preserves_startup(args, tmp_path, content):
    root = tmp_path / "run-1"
    root.mkdir()
    if content is not None:
        (root / "clearml_task.json").write_text(content)
    args.advantage_estimator = "grpo"
    record_run_startup(args)
    writers.close_observation_writers()
    records = [json.loads(line) for line in (root / "stages/startup.jsonl").read_text().splitlines()]
    assert records[1]["run_config"]["advantage_estimator"] == "grpo"
    assert "clearml_task" not in records[1]["run_config"]


def test_snapshot_disk_failure_preserves_metrics_and_cleanup(args, monkeypatch, adapter_class):
    task = install_task(monkeypatch)
    monkeypatch.setattr(writers.os, "replace", Mock(side_effect=OSError("disk unavailable")))
    adapter = adapter_class(args)
    adapter.finish()
    writers.close_observation_writers()
    task.close.assert_called_once()


def test_snapshot_read_failure_preserves_startup(args, tmp_path, monkeypatch):
    original = Path.read_text

    def read(path, *positional, **keywords):
        if path.name == "clearml_task.json":
            raise OSError("unavailable")
        return original(path, *positional, **keywords)

    monkeypatch.setattr(Path, "read_text", read)
    record_run_startup(args)
    writers.close_observation_writers()
    records = [json.loads(line) for line in (tmp_path / "run-1/stages/startup.jsonl").read_text().splitlines()]
    assert "clearml_task" not in records[1]["run_config"]
