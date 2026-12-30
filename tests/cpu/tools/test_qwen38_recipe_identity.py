# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise persisted recipe compatibility through the production identity
builder."""

import json

import pytest

from scripts.tools.qwen38_recipe_identity import (
    build_profile_identity,
    build_recipe_identity,
    validate_recipe_identity,
)


def identity(*, base=(), extra=(), steps=200, feature="1", profile=True, settings=None):
    settings = settings or {"model": "/weights", "data": "/data", "gbs": "4", "seed": "17"}
    if not profile:
        settings = dict(settings, projection_chunk_size="2048")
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
        *base,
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
    assert json.loads((target / "recipe-config.json").read_text()) == value
    assert (source / "recipe-config.json").read_bytes() == original
    assert not (target / "latest_checkpointed_iteration.txt").exists()


@pytest.mark.parametrize("profile", [False, True])
def test_resume_alias_does_not_rewrite_existing_manifest(tmp_path, profile):
    value = identity(profile=profile)
    source = saved(tmp_path, value)
    manifest = source / "recipe-config.json"
    # Deliberate formatting difference makes an unwanted rewrite observable.
    manifest.write_text(json.dumps(value, separators=(",", ":")) + "\n\n")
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
    env = {"RELAX_SELECTIVE_LOGITS": "1", "CLEARML_CACHE_DIR": "/old"}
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
    changed_env["RELAX_SELECTIVE_LOGITS"] = "0"
    value = build_recipe_identity(settings, [], build_profile_identity(changed_env, changed_argv))
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(tmp_path / "target", source, value, resume=True, dry_run=True)


@pytest.mark.parametrize("profile", [False, True])
def test_resume_preserves_projection_chunk_size(tmp_path, profile):
    source = saved(tmp_path, identity(extra=("--log-probs-chunk-size=512",), profile=profile))
    current = identity(extra=("--log-probs-chunk-size", "512"), profile=profile)
    validate_recipe_identity(source, source, current, resume=True, dry_run=True)
    changed = identity(extra=("--log-probs-chunk-size", "1024"), profile=profile)
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(source, source, changed, resume=True, dry_run=True)


@pytest.mark.parametrize(
    "extra,argv,rows",
    [
        (["--sft-logits-chunk-size=512"], None, "512"),
        (["--log-probs-chunk-size=4096"], ["--sft-logits-chunk-size", "2048", "--log-probs-chunk-size=4096"], "2048"),
        (
            ["--log-probs-chunk-size", "4096"],
            ["--log-probs-chunk-size=2048", "--log-probs-chunk-size", "4096"],
            "4096",
        ),
    ],
)
def test_native_resume_uses_original_projection_not_ppl(tmp_path, extra, argv, rows):
    # Historical native manifests saved user overrides but omitted the script preset.
    source = saved(tmp_path, dict(model="/weights", data="/data", gbs="4", seed="17", extra_args=extra))
    if argv is not None:
        (source / "logs").mkdir()
        (source / "logs/effective-config.json").write_text(json.dumps({"argv": argv}))
    current = identity(profile=False, extra=() if rows == "2048" else ("--log-probs-chunk-size", rows))
    validate_recipe_identity(source, source, current, resume=True, dry_run=True)
    changed = identity(profile=False, extra=() if rows == "4096" else ("--log-probs-chunk-size", "4096"))
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(source, source, changed, resume=True, dry_run=True)


def test_native_resume_requires_evidence_for_ambiguous_chunk_size(tmp_path):
    source = saved(
        tmp_path, dict(model="/weights", data="/data", gbs="4", seed="17", extra_args=["--log-probs-chunk-size=4096"])
    )
    with pytest.raises(ValueError, match="logs/effective-config.json"):
        validate_recipe_identity(source, source, identity(profile=False), resume=True, dry_run=True)


def test_resume_keeps_projection_size_instead_of_legacy_ppl_size(tmp_path):
    previous = identity(base=("--sft-logits-chunk-size", "512"), extra=("--log-probs-chunk-size", "4096"))
    previous["profile"]["features"]["RELAX_SFT_SELECTIVE_LOGITS"] = "1"
    source = saved(tmp_path, previous)
    current = identity(base=("--log-probs-chunk-size", "512"))
    current["profile"]["features"]["RELAX_SELECTIVE_LOGITS"] = "1"
    validate_recipe_identity(source, source, current, resume=True, dry_run=True)
    current["extra_args"] = ["--log-probs-chunk-size", "4096"]
    current["profile"]["argv"].extend(current["extra_args"])
    with pytest.raises(ValueError, match="differs from the saved"):
        validate_recipe_identity(source, source, current, resume=True, dry_run=True)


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
