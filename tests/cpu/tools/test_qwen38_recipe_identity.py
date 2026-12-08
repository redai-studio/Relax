# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise persisted recipe compatibility through the production identity
builder."""

import argparse
import json
from types import SimpleNamespace

import pytest

from scripts.tools.qwen38_recipe_identity import (
    build_profile_identity,
    build_recipe_identity,
    validate_recipe_identity,
)
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


@pytest.fixture
def training_parser(arguments_module):
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    parser = arguments_module.get_slime_extra_args_provider()(argparse.ArgumentParser())
    parser.set_defaults(sft_selective_logits=True)
    return parser


def identity(*, extra=(), steps=200, feature="1", profile=True, settings=None):
    settings = settings or {"model": "/weights", "data": "/data", "gbs": "4", "seed": "17"}
    env = {"RELAX_QWEN38_HC_HEAD_RECOMPUTE": feature, "CLEARML_CACHE_DIR": "/logs"}
    argv = [
        "--num-rollout",
        str(steps),
        "--lr",
        "2e-5",
        "--load",
        "/source",
        "--save",
        "/destination",
        "--save-interval",
        "100",
        "--train-env-vars",
        json.dumps(env),
        *extra,
    ]
    semantic = build_profile_identity(env, argv) if profile else {}
    return build_recipe_identity(settings, list(extra), semantic)


def saved(tmp_path, value):
    source = tmp_path / "source"
    validate_recipe_identity(source, source, value, resume=False, dry_run=False)
    (source / "latest_checkpointed_iteration.txt").write_text("99\n")
    return source


def test_resume_preserves_source_and_writes_only_new_destination(tmp_path):
    value = identity()
    source = saved(tmp_path, value)
    original = (source / "recipe-config.json").read_bytes()
    target = tmp_path / "target"
    resumed = identity(extra=("--ckpt-step", "99", "--use-checkpoint-opt_param-scheduler"))
    validate_recipe_identity(target, source, resumed, resume=True, dry_run=True)
    assert not target.exists()
    validate_recipe_identity(target, source, resumed, resume=True, dry_run=False)
    assert json.loads((target / "recipe-config.json").read_text()) == json.loads(original)
    assert (source / "recipe-config.json").read_bytes() == original
    assert not (target / "latest_checkpointed_iteration.txt").exists()


@pytest.mark.parametrize("profile", [False, True])
def test_resume_alias_does_not_rewrite_existing_manifest(tmp_path, profile):
    value = identity(profile=profile)
    source = saved(tmp_path, value)
    manifest = source / "recipe-config.json"
    # Deliberate formatting difference makes an unwanted rewrite observable.
    manifest.write_text(json.dumps(json.loads(manifest.read_text()), separators=(",", ":")) + "\n\n")
    before = manifest.read_bytes()
    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    validate_recipe_identity(source, alias, value, resume=True, dry_run=False)
    assert manifest.read_bytes() == before


@pytest.mark.parametrize(
    "changed",
    [
        {"steps": 210},
        {"feature": "0"},
        {"settings": {"model": "/other", "data": "/data", "gbs": "4", "seed": "17"}},
        {"extra": ("--lr", "1e-4")},
        {"extra": ("--train-env-vars", '{"RELAX_QWEN38_QSA_SELECTOR_BACKEND":"torch"}')},
        {"extra": ('--train-env-vars={"RELAX_QWEN38_QSA_SELECTOR_BACKEND":"torch"}',)},
        {"profile": False},
    ],
)
def test_resume_rejects_training_changes_before_writing(tmp_path, changed):
    source = saved(tmp_path, identity())
    original = (source / "recipe-config.json").read_bytes()
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(target, source, identity(**changed), resume=True, dry_run=False)
    assert not target.exists()
    assert (source / "recipe-config.json").read_bytes() == original


@pytest.mark.parametrize("extra", [("--save-interval", "200"), ("--save-interval=200",)])
def test_resume_accepts_legacy_save_interval_extras(tmp_path, extra):
    source = saved(tmp_path, identity(extra=("--save-interval", "180")))
    manifest = source / "recipe-config.json"
    legacy = json.loads(manifest.read_text())
    legacy["extra_args"] = ["--save-interval", "180"]
    manifest.write_text(json.dumps(legacy))
    original = manifest.read_bytes()
    validate_recipe_identity(tmp_path / "target", source, identity(extra=extra), resume=True, dry_run=True)
    assert manifest.read_bytes() == original
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(
            tmp_path / "target", source, identity(extra=(*extra, "--lr", "1e-4")), resume=True, dry_run=True
        )


def test_profile_allows_output_and_logging_changes_but_keeps_training_features(tmp_path):
    settings = {"model": "/weights", "data": "/data"}
    env = {"RELAX_QWEN38_HC_HEAD_RECOMPUTE": "1", "CLEARML_CACHE_DIR": "/old"}
    argv = ["--num-rollout", "200", "--save", "/old", "--save-interval", "100", "--tb-experiment-name", "old"]
    source = saved(tmp_path, build_recipe_identity(settings, [], build_profile_identity(env, argv)))
    changed_env = dict(env, CLEARML_CACHE_DIR="/new")
    changed_argv = [
        "--num-rollout",
        "200",
        "--save=/new",
        "--save-interval=200",
        "--tb-experiment-name=new",
        "--use-clearml",
    ]
    value = build_recipe_identity(settings, [], build_profile_identity(changed_env, changed_argv))
    validate_recipe_identity(tmp_path / "target", source, value, resume=True, dry_run=True)
    changed_env["RELAX_QWEN38_HC_HEAD_RECOMPUTE"] = "0"
    value = build_recipe_identity(settings, [], build_profile_identity(changed_env, changed_argv))
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(tmp_path / "target", source, value, resume=True, dry_run=True)


def test_resume_requires_both_files_and_rejects_occupied_output(tmp_path):
    value = identity()
    source = tmp_path / "source"
    with pytest.raises(ValueError, match="original checkpoint"):
        validate_recipe_identity(tmp_path / "target", source, value, resume=True, dry_run=False)
    validate_recipe_identity(source, source, value, resume=False, dry_run=False)
    with pytest.raises(ValueError, match="original checkpoint"):
        validate_recipe_identity(tmp_path / "target", source, value, resume=True, dry_run=False)
    source = saved(tmp_path, value)
    manifest = source / "recipe-config.json"
    original = manifest.read_bytes()
    manifest.unlink()
    with pytest.raises(ValueError, match="original checkpoint"):
        validate_recipe_identity(tmp_path / "target", source, value, resume=True, dry_run=False)
    manifest.write_bytes(original)
    with pytest.raises(ValueError, match="Checkpoint already exists"):
        validate_recipe_identity(source, source, value, resume=False, dry_run=False)
    target = tmp_path / "target"
    target.mkdir()
    (target / "latest_checkpointed_iteration.txt").write_text("7\n")
    with pytest.raises(ValueError, match="output already has checkpoints"):
        validate_recipe_identity(target, source, value, resume=True, dry_run=False)
    assert not (target / "recipe-config.json").exists()
    assert manifest.read_bytes() == original


def test_native_identity_keeps_legacy_horizon_contract(tmp_path):
    source = saved(tmp_path, identity(profile=False))
    # Native recipes predate semantic profile.argv: their horizon is restored
    # by the checkpoint scheduler, while model/data/batch identity is fixed.
    validate_recipe_identity(
        tmp_path / "target", source, identity(profile=False, steps=210), resume=True, dry_run=True
    )
    changed = identity(profile=False, settings={"model": "/weights", "data": "/data", "gbs": "8", "seed": "17"})
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(tmp_path / "target", source, changed, resume=True, dry_run=True)


@pytest.mark.parametrize(
    "extra_ce,expected_backend",
    [
        ({}, "native"),
        ({"RELAX_LOGPROB_CE_IMPL": "te", "RELAX_MTP_CE_IMPL": "te"}, "te"),
        ({"RELAX_LOGPROB_CE_IMPL": "te"}, None),
    ],
)
def test_resume_inherits_legacy_worker_ce_and_selective_overrides(
    tmp_path, extra_ce, expected_backend, training_parser
):
    legacy = identity()
    recipe_env = {"RELAX_SFT_SELECTIVE_LOGITS": "1", "RELAX_SFT_FUSED_LINEAR_CE": "1"}
    legacy["profile"]["features"].update(recipe_env)
    first_worker_env = json.dumps(recipe_env)
    worker_env = json.dumps({"RELAX_SFT_SELECTIVE_LOGITS": "0", "RELAX_SFT_FUSED_LINEAR_CE": "0", **extra_ce})
    legacy["extra_args"] = ["--train-env-vars", first_worker_env, f"--train-env-vars={worker_env}"]
    source = tmp_path / "source"
    source.mkdir()
    manifest = source / "recipe-config.json"
    manifest.write_text(json.dumps(legacy))
    (source / "latest_checkpointed_iteration.txt").write_text("99\n")
    logs = source / "logs"
    logs.mkdir()
    # The log can be replaced by a subsequent launch. The saved worker override
    # still takes priority for CE.
    (logs / "effective-config.json").write_text(
        json.dumps({"argv": ["--cross-entropy-backend", "fused_linear_ce"], "env_vars": recipe_env})
    )
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="Remove RELAX_SFT_SELECTIVE_LOGITS"):
        validate_recipe_identity(target, source, identity(extra=legacy["extra_args"]), resume=True, dry_run=True)
    worker_args = ("--train-env-vars={}", "--train-env-vars", "{}")
    if expected_backend is None:
        with pytest.raises(ValueError, match="Resume this checkpoint with the original Relax revision"):
            validate_recipe_identity(target, source, identity(extra=worker_args), resume=True, dry_run=False)
        assert not target.exists()
    else:
        effective = validate_recipe_identity(target, source, identity(extra=worker_args), resume=True, dry_run=False)
        args = training_parser.parse_args(effective)
        assert args.cross_entropy_backend == expected_backend
        assert args.sft_selective_logits is False
        value = json.loads((target / "recipe-config.json").read_text())
        assert value["profile"]["cross_entropy_backend"] == expected_backend
        assert value["sft_selective_logits"] is False
        # An explicit CLI option is permitted to confirm the saved backend.
        matching = (*worker_args, "--cross-entropy-backend", expected_backend)
        validate_recipe_identity(target, source, identity(extra=matching), resume=True, dry_run=True)
        with pytest.raises(ValueError, match="differs from the saved"):
            switched = (*worker_args, "--cross-entropy-backend=fused_linear_ce")
            validate_recipe_identity(target, source, identity(extra=switched), resume=True, dry_run=True)
    assert json.loads(manifest.read_text()) == legacy


def test_legacy_selective_logits_with_unreadable_log_requires_confirmation(tmp_path, training_parser):
    source = saved(tmp_path, identity(profile=False))
    manifest = source / "recipe-config.json"
    legacy = identity(profile=False)
    manifest.write_text(json.dumps(legacy))
    logs = source / "logs"
    logs.mkdir()
    (logs / "effective-config.json").write_text('{"argv": [')
    with pytest.raises(ValueError, match="Confirm the original setting"):
        validate_recipe_identity(source, source, legacy, resume=True, dry_run=False)
    extra = ("--no-sft-selective-logits",)
    value = identity(profile=False, extra=extra)
    effective = validate_recipe_identity(source, source, value, resume=True, dry_run=False)
    args = training_parser.parse_args([*extra, *effective])
    assert args.cross_entropy_backend == "fused_linear_ce"
    assert args.sft_selective_logits is False
    assert json.loads(manifest.read_text()) == legacy
