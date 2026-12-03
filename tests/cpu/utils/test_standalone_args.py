# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from relax.core.optional_roles import is_draft_only


@pytest.fixture
def arguments_module(monkeypatch):
    from relax import utils

    device = ModuleType("relax.utils.device")
    device.get_dist_backend = lambda: "gloo"
    monkeypatch.setitem(sys.modules, device.__name__, device)
    monkeypatch.setattr(utils, "device", device, raising=False)
    # Exercise the shared parser without the optional training dependencies.
    monkeypatch.setitem(sys.modules, "relax.backends.megatron.arguments", None)
    router = ModuleType("sglang_router.launch_router")
    router.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    monkeypatch.setitem(sys.modules, router.__name__, router)
    sglang = ModuleType("relax.backends.sglang.arguments")
    sglang.sglang_parse_args = lambda: argparse.Namespace(sglang_marker=True)
    sglang.validate_args = lambda args: None
    monkeypatch.setitem(sys.modules, sglang.__name__, sglang)
    opd = ModuleType("relax.utils.opd.opd_utils")
    opd.add_opd_arguments = lambda parser: parser
    opd.teacher_sglang_parse_args = lambda: argparse.Namespace(teacher_marker=True)
    opd.is_managed_opd_teacher_colocate = lambda args: False
    opd.is_managed_opd_teacher_enabled = lambda args: False
    opd.validate_managed_opd_teacher_colocate_args = lambda args: None
    opd.validate_opd_args = lambda args: None
    monkeypatch.setitem(sys.modules, opd.__name__, opd)
    path = Path(__file__).resolve().parents[3] / "relax/utils/arguments.py"
    spec = importlib.util.spec_from_file_location("standalone_arguments_under_test", path)
    arguments = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arguments)
    return arguments


def _role_argv(config_path: Path) -> list[str]:
    return [
        "train",
        "--resource",
        '{"draft": [1, 8]}',
        "--draft-backend-factory-path",
        "test_backend.create",
        "--custom-config-path",
        str(config_path),
    ]


def test_parse_args_standalone_shared_options_and_yaml_precedence(arguments_module, monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "num_epoch: 7\nrollout_batch_size: 19\nenable_affinity: false\nspecforge_workflow: {mode: offline}\n"
    )
    monkeypatch.setattr(sys, "argv", _role_argv(config) + ["--num-epoch=3", "--custom-value", "provided"])

    def add_custom(parser):
        parser.add_argument("--custom-value")
        return parser

    args = arguments_module.parse_args(add_custom)

    assert is_draft_only(args)
    assert not hasattr(args, "role")
    assert not hasattr(args, "role_profile")
    assert args.num_epoch == 3
    assert args.rollout_batch_size == 19
    assert args.enable_affinity is True
    assert args.specforge_workflow == {"mode": "offline"}
    assert args.custom_value == "provided"


@pytest.mark.parametrize(
    "resource",
    ["[]", "{}", "null", '{"draft": [2, 8]}', '{"draft": [true, 8]}', '{"draft": [1, 0]}', '{"draft": [1, 1.5]}'],
)
def test_parse_args_standalone_invalid_resource(arguments_module, monkeypatch, tmp_path, resource):
    argv = _role_argv(tmp_path / "unused.yaml")
    argv[2] = resource
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="resource|requires one service"):
        arguments_module.parse_args()


@pytest.mark.parametrize(
    "extra",
    [["--custom-config-factory", "test_factory.build"], ["--", "--num-epoch", "2"], ["--unknown-option"]],
)
def test_parse_args_standalone_rejects_invalid_config_options(arguments_module, monkeypatch, tmp_path, extra):
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    monkeypatch.setattr(sys, "argv", _role_argv(config) + extra)
    with pytest.raises((ValueError, SystemExit)):
        arguments_module.parse_args()


@pytest.mark.parametrize("option", ["--role", "--role-profile"])
def test_parse_args_removed_role_options_are_rejected(arguments_module, monkeypatch, tmp_path, option):
    monkeypatch.setattr(sys, "argv", _role_argv(tmp_path / "unused.yaml") + [option, "draft"])
    with pytest.raises(SystemExit):
        arguments_module.parse_args()


def test_parse_args_factory_uses_registered_arguments(arguments_module, monkeypatch, tmp_path):
    factory = ModuleType("test_factory")
    received = []

    def add_arguments(parser):
        parser.add_argument("--factory-value", required=True)
        return parser

    def build(args, *, role_args):
        assert args is role_args
        received.append(args)
        return {"specforge_workflow": {"mode": "offline"}}

    factory.add_arguments = add_arguments
    factory.build = build
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    argv = _role_argv(tmp_path / "unused")[:-2]
    factory_args = ["--factory-value", "provided", "--save-interval", "200"]
    monkeypatch.setattr(sys, "argv", argv + ["--custom-config-factory", "test_factory.build"] + factory_args)

    args = arguments_module.parse_args()

    assert received == [args]
    assert args.resource == {"draft": [1, 8]}
    assert args.factory_value == "provided"
    assert args.save_interval == 200
    assert args.debug_train_only is False
    assert args.specforge_workflow == {"mode": "offline"}


def test_parse_args_factory_requires_registration_hook(arguments_module, monkeypatch, tmp_path):
    factory = ModuleType("test_factory")
    factory.build = lambda args, **kwargs: {}
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    argv = _role_argv(tmp_path / "unused")[:-2]
    monkeypatch.setattr(sys, "argv", argv + ["--custom-config-factory", "test_factory.build"])

    with pytest.raises(ValueError, match="must define add_arguments"):
        arguments_module.parse_args()


@pytest.mark.parametrize("debug_train_only", [False, True])
@pytest.mark.parametrize("resource", [None, {"actor": [1, 8]}, {"actor": [1, 8], "draft": [1, 8]}])
@pytest.mark.parametrize("hf_checkpoint", [None, "s3://test-bucket/model"])
def test_parse_args_training_keeps_backend_pipeline(
    arguments_module, monkeypatch, debug_train_only, resource, hf_checkpoint
):
    calls = []
    router = ModuleType("sglang_router.launch_router")
    router.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    monkeypatch.setitem(sys.modules, router.__name__, router)
    opd = ModuleType("relax.utils.opd.opd_utils")
    opd.add_opd_arguments = lambda parser: parser
    opd.teacher_sglang_parse_args = lambda: argparse.Namespace(teacher_marker=True)
    monkeypatch.setitem(sys.modules, opd.__name__, opd)
    sglang = ModuleType("relax.backends.sglang.arguments")
    sglang.sglang_parse_args = lambda: argparse.Namespace(sglang_marker=True)
    sglang.validate_args = lambda args: calls.append("sglang")
    monkeypatch.setitem(sys.modules, sglang.__name__, sglang)
    monkeypatch.setattr(arguments_module, "sglang_validate_args", sglang.validate_args)
    megatron = ModuleType("relax.backends.megatron.arguments")

    def parse_megatron(*, extra_args_provider, model_source, skip_hf_validate):
        calls.append(("megatron_parse", model_source, skip_hf_validate))
        parser = extra_args_provider(argparse.ArgumentParser())
        return parser.parse_known_args()[0]

    def validate_megatron(args):
        calls.append("megatron_validate")
        return args

    megatron.megatron_parse_args = parse_megatron
    megatron.validate_args = validate_megatron
    monkeypatch.setitem(sys.modules, megatron.__name__, megatron)
    monkeypatch.setattr(arguments_module, "relax_validate_args", lambda args: calls.append("relax_validate"))
    monkeypatch.setattr(arguments_module, "check_transfer_queue_version", lambda: calls.append("tq_version"))
    argv = ["train", "--fully-async", "--num-epoch", "3"]
    if resource is not None:
        argv += ["--resource", json.dumps(resource)]
    if debug_train_only:
        argv.append("--debug-train-only")
    if hf_checkpoint:
        argv += ["--hf-checkpoint", hf_checkpoint]
    monkeypatch.setattr(sys, "argv", argv)

    args = arguments_module.parse_args()

    expected = [
        ("megatron_parse", args.model_source, hf_checkpoint is not None),
        "relax_validate",
        "megatron_validate",
    ]
    assert getattr(args.model_source, "uri", None) == hf_checkpoint
    assert hasattr(args, "sglang_marker") is not debug_train_only
    assert hasattr(args, "teacher_marker") is not debug_train_only
    if not debug_train_only:
        expected.append("sglang")
    assert calls == expected + ["tq_version"]
    assert args.num_epoch == 3
    assert args.resource == resource
    assert not is_draft_only(args)
    assert not hasattr(args, "role_profile")
    assert not hasattr(args, "role")


def test_custom_config_training_preserves_yaml_overrides(arguments_module, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("num_epoch: 9\ndraft_backend_factory_path: test_backend.create\n")
    args = argparse.Namespace(
        custom_config_path=str(config), num_epoch=3, loss_type="sft", kl_coef=0.0, kl_loss_coef=0.0
    )
    arguments_module.apply_custom_config_overrides(args)
    assert args.num_epoch == 9
    assert args.draft_backend_factory_path == "test_backend.create"
    assert not hasattr(args, "role_profile")


@pytest.mark.parametrize(
    ("initial", "override"),
    [({"draft": [1, 8]}, {"actor": [1, 8]}), ({"actor": [1, 8]}, {"draft": [1, 8]}), (None, {"draft": [1, 8]})],
)
@pytest.mark.parametrize("loss_type", ["policy_loss", "sft", "dpo", "rm"])
def test_custom_config_yaml_rejects_training_mode_change(arguments_module, tmp_path, initial, override, loss_type):
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({"resource": override}))
    args = argparse.Namespace(resource=initial, custom_config_path=str(config), loss_type=loss_type)
    with pytest.raises(ValueError, match="cannot switch"):
        if is_draft_only(args):
            arguments_module._load_custom_config(args, protected_keys={"resource"})
        else:
            arguments_module.apply_custom_config_overrides(args)
    assert args.resource == initial


def test_custom_config_factory_rejects_training_mode_change(arguments_module, monkeypatch):
    factory = ModuleType("test_factory")
    factory.add_arguments = lambda parser: parser
    factory.build = lambda args, **kwargs: {"resource": {"actor": [1, 8]}}
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    args = argparse.Namespace(
        resource={"draft": [1, 8]}, custom_config_path=None, custom_config_factory="test_factory.build"
    )

    with pytest.raises(ValueError, match="cannot switch"):
        arguments_module._load_custom_config(args, protected_keys={"resource"})
    assert args.resource == {"draft": [1, 8]}


@pytest.mark.parametrize("resource", [None, {"actor": [1, 8]}, {"actor": [1, 8], "draft": [1, 8]}])
def test_custom_config_factory_rejects_non_draft_training(arguments_module, resource):
    args = argparse.Namespace(resource=resource, custom_config_path=None, custom_config_factory="test_factory.build")
    with pytest.raises(ValueError, match="supports draft-only mode"):
        arguments_module.apply_custom_config_overrides(args)


def test_custom_config_preserves_training_resource_override(arguments_module, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("resource: {actor: [1, 16], sft: [1, 0], draft: [1, 8]}\n")
    args = argparse.Namespace(
        custom_config_path=str(config),
        resource={"actor": [1, 8], "sft": [1, 0]},
        loss_type="sft",
        kl_coef=0.0,
        kl_loss_coef=0.0,
    )
    arguments_module.apply_custom_config_overrides(args)
    assert args.resource == {"actor": [1, 16], "sft": [1, 0], "draft": [1, 8]}


@pytest.fixture
def dspark_script_argv(tmp_path, request):
    # Capture the actual submitted argv without starting Ray or a local cluster.
    repo_dir = Path(__file__).resolve().parents[3]
    argv_file = tmp_path / "argv.json"
    capture = tmp_path / "capture.py"
    capture.write_text(
        "import json, os, sys\nopen(os.environ['DSPARK_ARGV_FILE'], 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    stdbuf = tmp_path / "stdbuf"
    stdbuf.write_text('#!/bin/bash\nexec "$DSPARK_TEST_PYTHON" "$DSPARK_CAPTURE" "$@"\n')
    stdbuf.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "RELAX_ENTRYPOINT_MODE": "test",
        "DSPARK_ARGV_FILE": str(argv_file),
        "DSPARK_TEST_PYTHON": sys.executable,
        "DSPARK_CAPTURE": str(capture),
        "RUN_ID": "dspark-parser-test",
        "EXP_DIR": str(tmp_path / "output"),
        "MODEL_DIR": str(tmp_path / "model"),
        "DATA_DIR": str(tmp_path / "data"),
        "DRAFT_GPUS": "16",
        "DSPARK_GPUS_PER_NODE": "8",
    }
    subprocess.run(
        ["bash", str(repo_dir / "scripts/training/dspark/run-deepseek-v4-dspark-offline.sh")]
        + getattr(request, "param", []),
        env=env,
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    argv = json.loads(argv_file.read_text())
    argv = argv[argv.index("relax.entrypoints.train") :]
    return argv


def test_dspark_script_uses_unified_parser(arguments_module, monkeypatch, dspark_script_argv):
    from relax.backends.specforge import build_offline_config

    received = []

    def build(args, *, role_args):
        assert args is role_args
        received.append(args)
        return {"specforge_workflow": {"mode": "offline"}}

    monkeypatch.setattr(build_offline_config, "build_config", build)
    monkeypatch.setattr(sys, "argv", dspark_script_argv + ["--debug-train-only", "--skip-hf-validate"])
    assert "--" not in dspark_script_argv
    args = arguments_module.parse_args()
    assert received == [args]
    assert args.resource == {"draft": [1, 16]}
    assert args.debug_train_only is True
    assert args.skip_hf_validate is True
    assert args.num_epoch == 6
    assert args.num_anchors == 2048
    assert args.loss_decay_gamma == 4.0
    assert args.lr == 3e-5
    assert args.seed == 42
    assert args.save_interval == 200
    assert args.fsdp_no_sync_grad_accum is False
    assert args.optimizer_cpu_offload is True
    assert args.aux_layer_ids == [40, 41, 42]
    monkeypatch.setattr(sys, "argv", ["--num-epoch" if arg == "--num-epochs" else arg for arg in dspark_script_argv])
    assert arguments_module.parse_args().num_epoch == 6


@pytest.mark.parametrize("option", ["--hf-checkpoint", "--lr", "--seed", "--save-interval", "--num-epochs"])
def test_dspark_shared_options_remain_required(arguments_module, monkeypatch, dspark_script_argv, option, capsys):
    argv = dspark_script_argv.copy()
    index = argv.index(option)
    del argv[index : index + 2]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        arguments_module.parse_args()
    assert exc.value.code == 2
    assert option in capsys.readouterr().err


def test_dspark_unknown_option_is_rejected(arguments_module, monkeypatch, dspark_script_argv, capsys):
    monkeypatch.setattr(sys, "argv", dspark_script_argv + ["--fsdp-shardng", "FULL_SHARD"])
    with pytest.raises(SystemExit) as exc:
        arguments_module.parse_args()
    assert exc.value.code == 2
    assert "unrecognized arguments: --fsdp-shardng" in capsys.readouterr().err


def test_dspark_workflow_mapping_from_shared_args(arguments_module, monkeypatch, dspark_script_argv):
    # Isolate field mapping from optional Pydantic schema validation.
    schema = ModuleType("relax.backends.specforge.schema")
    validated = []
    schema.SpecforgeWorkflowConfig = SimpleNamespace(model_validate=lambda config, **kwargs: validated.append(config))
    monkeypatch.setitem(sys.modules, schema.__name__, schema)
    monkeypatch.setattr(sys, "argv", dspark_script_argv)

    args = arguments_module.parse_args()
    workflow = args.specforge_workflow

    assert validated == [workflow]
    assert workflow["target"]["model_path"] == args.hf_checkpoint
    assert workflow["training"]["num_epochs"] == 6
    assert workflow["training"]["learning_rate"] == 3e-5
    assert workflow["training"]["save_interval"] == 200
    assert workflow["training"]["num_anchors"] == 2048
    assert workflow["training"]["loss_decay_gamma"] == 4.0
    assert workflow["draft"]["seed"] == 42
    assert workflow["topology"] == {"nnodes": 2, "nproc_per_node": 8}
    assert "resource" not in workflow
    assert "custom_config_factory" not in workflow
    assert args.path_base_dir is not None
    assert Path(workflow["draft"]["config_path"]).is_file()

    path = Path(__file__).resolve().parents[3] / "relax/backends/specforge/config_builder.py"
    spec = importlib.util.spec_from_file_location("dspark_config_builder_under_test", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    config = SimpleNamespace(
        training=SimpleNamespace(**workflow["training"], strategy="dspark", max_steps=None, resume_from=None),
        draft=SimpleNamespace(seed=42),
    )
    training = builder.DeepSeekV4DSparkConfigBuilder(config)._build_training()
    assert training["num_anchors"] == 2048
    assert training["loss_decay_gamma"] == 4.0

    from relax.backends.specforge.build_offline_config import build_config

    factory_argv = dspark_script_argv[dspark_script_argv.index("--path-base-dir") :]
    assert build_config(factory_argv, role_args=args)["specforge_workflow"] == workflow


@pytest.mark.parametrize(
    ("dspark_script_argv", "max_steps"),
    [([], None), (["--max-steps", "46"], 46)],
    indirect=["dspark_script_argv"],
)
def test_dspark_script_workflow_schema(arguments_module, monkeypatch, dspark_script_argv, max_steps):
    pytest.importorskip("pydantic")
    from relax.backends.specforge.build_offline_config import build_config
    from relax.backends.specforge.config_builder import DeepSeekV4DSparkConfigBuilder
    from relax.backends.specforge.schema import SpecforgeWorkflowConfig

    monkeypatch.setattr(sys, "argv", dspark_script_argv)
    args = arguments_module.parse_args()
    workflow = args.specforge_workflow
    assert workflow["training"]["num_epochs"] == 6
    assert args.max_steps == max_steps
    assert workflow["training"].get("max_steps") == max_steps

    resolved = DeepSeekV4DSparkConfigBuilder(
        SpecforgeWorkflowConfig.model_validate(workflow, context={"ray_managed": True})
    ).build()
    assert resolved["training"].get("max_steps") == max_steps
    if max_steps is None:
        assert "max_steps" not in workflow["training"]
        assert "max_steps" not in resolved["training"]

    factory_argv = dspark_script_argv[dspark_script_argv.index("--path-base-dir") :]
    assert build_config(factory_argv, role_args=args)["specforge_workflow"] == workflow


def test_dspark_registration_does_not_affect_yaml(arguments_module, monkeypatch, tmp_path):
    from relax.backends.specforge.build_offline_config import add_dspark_arguments

    parser = arguments_module.get_slime_extra_args_provider()(argparse.ArgumentParser(allow_abbrev=False))
    add_dspark_arguments(parser)
    config = tmp_path / "config.yaml"
    config.write_text("specforge_workflow: {mode: offline}\n")
    monkeypatch.setattr(sys, "argv", _role_argv(config))
    args = arguments_module.parse_args()
    assert args.specforge_workflow == {"mode": "offline"}
    assert args.lr == 1e-6
    assert args.seed == 1234
    assert not hasattr(args, "fsdp_sharding")
