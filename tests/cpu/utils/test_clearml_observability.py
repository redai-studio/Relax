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
from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args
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
        clearml_resume=False,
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


@pytest.fixture
def resume_args(args, tmp_path):
    args.dump_agentic_obs = None
    args.clearml_resume = True
    args.use_metrics_service = True
    args.save = tmp_path
    return args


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


@pytest.fixture
def task_init(monkeypatch):
    install_task(monkeypatch)
    return sys.modules["clearml"].Task.init


@pytest.fixture
def parser(arguments_module):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = ArgumentParser()
    arguments_module.get_slime_extra_args_provider()(parser)
    return parser


def test_clearml_resume_task_id_cli(parser):
    defaults = parser.parse_args(["--use-clearml"])
    assert defaults.clearml_resume is False
    assert defaults.clearml_resume_task_id is None
    assert parser.parse_args(["--clearml-resume"]).clearml_resume is True
    assert parser.parse_args(["--clearml-resume", "--no-clearml-resume"]).clearml_resume is False
    parsed = parser.parse_args(["--use-clearml", "--clearml-resume-task-id", "task-1"])
    assert parsed.clearml_resume_task_id == "task-1"


@pytest.mark.parametrize(
    "flags,override,valid",
    [
        ("--use-clearml --clearml-resume --no-use-metrics-service", "", False),
        ("--use-clearml --clearml-resume --use-metrics-service", "use_metrics_service: false", False),
        ("--use-clearml --no-use-metrics-service", "clearml_resume: true", False),
        ("--use-clearml --clearml-resume --use-metrics-service", "", True),
        ("--use-clearml --clearml-resume --no-use-metrics-service", "use_metrics_service: true", True),
        ("--no-use-clearml --clearml-resume --no-use-metrics-service", "", True),
        ("--use-clearml --clearml-resume-task-id task-1 --no-use-metrics-service", "", True),
    ],
)
def test_clearml_resume_requires_final_metrics_service_config(
    arguments_module, parser, tmp_path, flags, override, valid
):
    args = parser.parse_args(flags.split(), namespace=_opd_args())
    if override:
        path = tmp_path / "options.yaml"
        path.write_text(override)
        args.custom_config_path = str(path)

    if valid:
        arguments_module.relax_validate_args(args)
    else:
        with pytest.raises(ValueError, match="--clearml-resume requires --use-metrics-service"):
            arguments_module.relax_validate_args(args)


@pytest.mark.parametrize("explicit", [None, " task-1 "])
def test_clearml_direct_mode_skips_automatic_resume(resume_args, task_init, adapter_class, caplog, explicit):
    resume_args.use_metrics_service = False
    resume_args.clearml_resume_task_id = explicit
    path = resume_args.save / "clearml_task.json"
    original = '{"task_id": "saved-id"}'
    path.write_text(original)

    adapter_class(resume_args)
    options = task_init.call_args.kwargs
    assert any(
        r.levelname == "WARNING" and "--clearml-resume requires --use-metrics-service" in r.message
        for r in caplog.records
    )
    assert path.read_text() == original
    if explicit:
        assert options["reuse_last_task_id"] == "task-1"
        offset = options["continue_last_task"]
        assert type(offset) is int and offset == 0
    else:
        assert options["reuse_last_task_id"] is False
        assert options["continue_last_task"] is False


@pytest.mark.parametrize(("auto", "initial_id"), [(False, None), (False, ""), (False, "   "), (True, None)])
def test_clearml_preserves_absolute_steps_across_restarts(args, task_init, adapter_class, tmp_path, auto, initial_id):
    args.dump_agentic_obs = None
    args.clearml_resume = auto
    args.use_metrics_service = auto
    args.save = tmp_path / "ckpt"
    task = task_init.return_value

    for start, stop in ((0, 10), (10, 25), (25, 50)):
        args.clearml_resume_task_id = f" {task.id} " if start and not auto else initial_id
        adapter = adapter_class(args)
        options = task_init.call_args.kwargs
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
        if auto:
            assert json.loads((args.save / "clearml_task.json").read_text()) == {"task_id": task.id}
        else:
            assert not args.save.exists()

    calls = task.get_logger.return_value.report_scalar.call_args_list
    for title in ("train", "rollout", "eval"):
        steps = [call.kwargs["iteration"] for call in calls if call.kwargs["title"] == title]
        assert steps == ([0, 10, 25] if title == "eval" else list(range(50)))


def test_clearml_resume_uses_save_not_load(args, task_init, adapter_class, tmp_path):
    args.clearml_resume = True
    args.use_metrics_service = True
    args.load = tmp_path / "expA"
    args.save = tmp_path / "expB"
    args.load.mkdir()
    source = args.load / "clearml_task.json"
    source.write_text('{"task_id": "old-id"}')

    adapter_class(args)
    assert task_init.call_args.kwargs["reuse_last_task_id"] is False
    assert json.loads(source.read_text()) == {"task_id": "old-id"}
    assert json.loads((args.save / "clearml_task.json").read_text()) == {"task_id": task_init.return_value.id}


@pytest.mark.parametrize(("explicit", "expected"), [(" override-id ", "override-id"), ("   ", "meta-id")])
def test_clearml_resume_id_precedence(resume_args, task_init, adapter_class, explicit, expected):
    resume_args.clearml_resume_task_id = explicit
    path = resume_args.save / "clearml_task.json"
    original = '{"task_id": " meta-id "}'
    path.write_text(original)
    task_init.return_value.id = expected

    adapter_class(resume_args)
    assert task_init.call_args.kwargs["reuse_last_task_id"] == expected
    if expected == "meta-id":
        assert path.read_text() == original
    else:
        assert json.loads(path.read_text()) == {"task_id": expected}


def test_clearml_ignores_saved_task_by_default(args, task_init, adapter_class, tmp_path):
    args.save = str(tmp_path)
    path = tmp_path / "clearml_task.json"
    path.write_text('{"task_id": "old-id"}')

    adapter_class(args)
    assert task_init.call_args.kwargs["reuse_last_task_id"] is False
    assert json.loads(path.read_text()) == {"task_id": "old-id"}


def test_clearml_accepts_legacy_namespace(task_init, adapter_class):
    adapter_class(Namespace(use_clearml=True))
    options = task_init.call_args.kwargs
    assert options["reuse_last_task_id"] is False
    assert options["continue_last_task"] is False


@pytest.mark.parametrize("save", [None, "s3://bucket/ckpt"])
def test_clearml_resume_requires_local_save(
    resume_args, task_init, adapter_class, caplog, tmp_path, monkeypatch, save
):
    monkeypatch.chdir(tmp_path)
    resume_args.save = save

    adapter_class(resume_args)
    assert task_init.call_args.kwargs["reuse_last_task_id"] is False
    assert "--save" in caplog.text
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("content", ["{", "[]", '{"task_id": 42}', '{"task_id": "  "}'])
def test_clearml_replaces_invalid_metadata(resume_args, task_init, adapter_class, caplog, content):
    path = resume_args.save / "clearml_task.json"
    path.write_text(content)

    adapter_class(resume_args)
    assert task_init.call_args.kwargs["reuse_last_task_id"] is False
    assert path.name in caplog.text
    assert json.loads(path.read_text()) == {"task_id": task_init.return_value.id}


def test_clearml_metadata_io_errors_preserve_reporting(resume_args, task_init, adapter_class, caplog):
    path = resume_args.save / "clearml_task.json"
    path.mkdir()  # Both reading the ID and replacing this directory must fail.
    task = task_init.return_value

    adapter = adapter_class(resume_args)
    adapter.log({"train/loss": 0.5}, step=10)
    assert task_init.call_args.kwargs["reuse_last_task_id"] is False
    assert sum(r.levelname == "WARNING" and path.name in r.message for r in caplog.records) == 2
    assert list(resume_args.save.iterdir()) == [path]
    task.get_logger.return_value.report_scalar.assert_called_once_with(
        title="train", series="loss", value=0.5, iteration=10
    )


def test_clearml_warns_and_keeps_logging_when_resume_falls_back(resume_args, monkeypatch, adapter_class, caplog):
    path = resume_args.save / "clearml_task.json"
    path.write_text('{"task_id": "requested-id"}')
    resume_args.clearml_resume_task_id = "requested-id"
    task = install_task(monkeypatch, task_id="actual-id")

    adapter = adapter_class(resume_args)
    adapter.log({"train/loss": 0.5}, step=10)
    adapter.finish()

    assert json.loads(path.read_text()) == {"task_id": task.id}
    assert any(
        record.levelname == "WARNING"
        and resume_args.clearml_resume_task_id in record.message
        and task.id in record.message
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
