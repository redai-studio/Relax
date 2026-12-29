# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Persist and validate long-context recipe identity without loading
weights."""

import json
import os
import sys
from pathlib import Path
from typing import Any


IDENTITY_KEYS = (
    "context_length",
    "model",
    "data",
    "seq_length",
    "cp",
    "packing_budget",
    "gbs",
    "seed",
    "ple_transport",
    "lr",
    "min_lr",
    "pipeline_layout",
)


def build_profile_identity(train_env: dict[str, str], argv: list[str]) -> dict[str, Any]:
    """Keep training semantics while allowing output/logging changes on
    resume."""
    skip_values = {
        "--load",
        "--save",
        "--save-interval",
        "--ckpt-step",
        "--tb-project-name",
        "--tb-experiment-name",
        "--train-env-vars",
    }
    skip_flags = {"--use-checkpoint-opt_param-scheduler", "--use-clearml"}
    args = iter(argv)
    semantic = []
    for arg in args:
        key, separator, _ = arg.partition("=")
        if key in skip_values:
            if not separator:
                next(args)
        elif key not in skip_flags:
            semantic.append(arg)
    features = {
        key: value
        for key, value in train_env.items()
        if key.startswith(("RELAX_QWEN38_", "RELAX_SFT_", "QWEN38_PLE_", "QWEN38_DOSA_"))
        or key in {"RELAX_SELECTIVE_LOGITS", "RELAX_QSA_EXACT_FRESH_MODE", "MCORE_QSA_SPARSE_BACKEND"}
    }
    return {"backend_profile": "mok-fsdp-bf16", "argv": semantic, "features": features}


def _recipe_args(argv: list[str], *, legacy_logits: bool, skip_save_interval: bool = False) -> list[str]:
    # Before the rename, --log-probs-chunk-size controlled PPL independently of the SFT projection.
    projection = "--sft-logits-chunk-size" if legacy_logits else "--log-probs-chunk-size"
    skip_values = {"--ckpt-step"}
    if skip_save_interval:
        skip_values.add("--save-interval")
    if legacy_logits:
        skip_values.add("--log-probs-chunk-size")
    args = iter(argv)
    result = []
    for arg in args:
        key, separator, value = arg.partition("=")
        if key == projection:
            result.extend(("--log-probs-chunk-size", value if separator else next(args)))
        elif key in skip_values:
            if not separator:
                next(args)
        elif arg != "--use-checkpoint-opt_param-scheduler":
            result.append(arg)
    return result


def build_recipe_identity(
    settings: dict[str, str], extra_args: list[str], profile: dict[str, Any], *, legacy_logits: bool = False
) -> dict[str, Any]:
    identity: dict[str, Any] = dict(settings)
    identity["extra_args"] = _recipe_args(extra_args, legacy_logits=legacy_logits, skip_save_interval=bool(profile))
    if profile:
        identity["profile"] = dict(profile, argv=_recipe_args(profile["argv"], legacy_logits=legacy_logits))
    return identity


def _load_recipe_identity(manifest: Path) -> dict[str, Any]:
    saved = json.loads(manifest.read_text())
    profile = saved.pop("profile", {})
    extras = saved.pop("extra_args", [])
    # The preset can live in profile.argv while only the PPL override appears in extra_args.
    legacy = any(arg.partition("=")[0] == "--sft-logits-chunk-size" for arg in (*profile.get("argv", []), *extras))
    if profile:
        features = profile["features"]
        if "RELAX_SFT_SELECTIVE_LOGITS" in features:
            features["RELAX_SELECTIVE_LOGITS"] = features.pop("RELAX_SFT_SELECTIVE_LOGITS")
        if profile.get("backend_profile") == "mok-bf16-ddp":
            # Earlier DDP recipes recorded an unused LCE environment variable.
            features.pop("RELAX_SFT_FUSED_LCE_CHUNK_SIZE", None)
    return build_recipe_identity(saved, extras, profile, legacy_logits=legacy)


def validate_recipe_identity(
    root: Path, source: Path, identity: dict[str, Any], *, resume: bool, dry_run: bool
) -> None:
    """Reject changed training identity and preserve an existing source
    manifest."""
    same_output = root.resolve() == source.resolve()
    tracker = source / "latest_checkpointed_iteration.txt"
    manifest = source / "recipe-config.json"
    if resume:
        if not tracker.is_file() or not manifest.is_file():
            raise ValueError("Resume requires the original checkpoint tracker and recipe-config.json")
        if _load_recipe_identity(manifest) != identity:
            raise ValueError(
                "Resume recipe differs from the saved configuration; keep context length, data and training settings unchanged"
            )
    elif (root / "latest_checkpointed_iteration.txt").exists():
        raise ValueError("Checkpoint already exists: use RESUME=1 or choose a new EXP_NAME")
    if resume and not same_output and (root / "latest_checkpointed_iteration.txt").exists():
        raise ValueError("Resume output already has checkpoints; choose a fresh EXP_NAME")
    if not dry_run and (not resume or not same_output):
        root.mkdir(parents=True, exist_ok=True)
        (root / "recipe-config.json").write_text(json.dumps(identity, indent=2) + "\n")


def main() -> None:
    action, *args = sys.argv[1:]
    if action == "profile":
        print(json.dumps(build_profile_identity(json.loads(args[0]), args[1:])))
    elif action == "check":
        root, resume, dry_run = Path(args[0]), args[1] == "1", args[2] == "1"
        settings = dict(zip(IDENTITY_KEYS, args[3:15], strict=True))
        identity = build_recipe_identity(settings, args[15:], json.loads(os.environ["QWEN38_PROFILE_IDENTITY_JSON"]))
        try:
            validate_recipe_identity(root, Path(os.environ["LOAD_DIR"]), identity, resume=resume, dry_run=dry_run)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        raise SystemExit(f"Unknown identity action: {action}")


if __name__ == "__main__":
    main()
