# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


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


@pytest.mark.parametrize("debug_train_only", [False, True])
@pytest.mark.parametrize("resource", [None, {"actor": [1, 8]}])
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
    assert not hasattr(args, "role_profile")
    assert not hasattr(args, "role")


def test_custom_config_training_preserves_yaml_overrides(arguments_module, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("num_epoch: 9\ncustom_setting: value\n")
    args = argparse.Namespace(
        custom_config_path=str(config), num_epoch=3, loss_type="sft", kl_coef=0.0, kl_loss_coef=0.0
    )
    arguments_module.apply_custom_config_overrides(args)
    assert args.num_epoch == 9
    assert args.custom_setting == "value"
    assert not hasattr(args, "role_profile")


def test_custom_config_preserves_training_resource_override(arguments_module, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("resource: {actor: [1, 16], sft: [1, 0]}\n")
    args = argparse.Namespace(
        custom_config_path=str(config),
        resource={"actor": [1, 8], "sft": [1, 0]},
        loss_type="sft",
        kl_coef=0.0,
        kl_loss_coef=0.0,
    )
    arguments_module.apply_custom_config_overrides(args)
    assert args.resource == {"actor": [1, 16], "sft": [1, 0]}
