# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Persist and validate long-context recipe identity without loading
weights."""

import argparse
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


def _native_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--sft-logits-chunk-size", type=int)
    parser.add_argument("--log-probs-chunk-size", type=int)
    parser.add_argument("--ckpt-step")
    parser.add_argument("--use-checkpoint-opt_param-scheduler", action="store_true")
    return parser.parse_known_args(argv)


def _saved_native_projection(manifest: Path) -> int:
    # Before unification, only the full command distinguished a PPL override from a projection override.
    path = manifest.parent / "logs/effective-config.json"
    try:
        argv = json.loads(path.read_text())["argv"]
        if isinstance(argv, list) and all(isinstance(arg, str) for arg in argv):
            options, _ = _native_args(argv)
            if options.sft_logits_chunk_size is not None:
                return options.sft_logits_chunk_size
            if options.log_probs_chunk_size is not None:
                return options.log_probs_chunk_size
    except (OSError, ValueError, KeyError, TypeError, argparse.ArgumentError):
        pass
    raise ValueError(
        "Cannot determine the original SFT projection size from --log-probs-chunk-size alone. "
        "Restore logs/effective-config.json or set projection_chunk_size in a copy of recipe-config.json "
        "to the original projection size and remove the PPL override from extra_args."
    )


def _profile_args(argv: list[str], *, legacy_logits: bool) -> list[str]:
    # Before the rename, --log-probs-chunk-size controlled PPL independently of the SFT projection.
    projection = "--sft-logits-chunk-size" if legacy_logits else "--log-probs-chunk-size"
    skip_values = {"--ckpt-step", "--save-interval"}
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
    settings: dict[str, str], extra_args: list[str], profile: dict[str, Any], *, manifest: Path | None = None
) -> dict[str, Any]:
    identity: dict[str, Any] = dict(settings)
    if not profile:
        options, identity["extra_args"] = _native_args(extra_args)
        rows = options.log_probs_chunk_size
        if manifest is not None and "projection_chunk_size" not in settings:
            rows = options.sft_logits_chunk_size
            if rows is None and options.log_probs_chunk_size is not None:
                rows = _saved_native_projection(manifest)
        # The original native recipe used 2048 when there was no override.
        rows = rows if rows is not None else int(settings.get("projection_chunk_size", 2048))
        identity["projection_chunk_size"] = rows if rows > 0 else 1024
        return identity

    # The preset can live in profile.argv while only the PPL override appears in extra_args.
    legacy = manifest is not None and any(
        arg.partition("=")[0] == "--sft-logits-chunk-size" for arg in (*profile["argv"], *extra_args)
    )
    identity["extra_args"] = _profile_args(extra_args, legacy_logits=legacy)
    identity["profile"] = dict(profile, argv=_profile_args(profile["argv"], legacy_logits=legacy))
    return identity


def _load_recipe_identity(manifest: Path) -> dict[str, Any]:
    saved = json.loads(manifest.read_text())
    profile = saved.pop("profile", {})
    extras = saved.pop("extra_args", [])
    if profile:
        features = profile["features"]
        if "RELAX_SFT_SELECTIVE_LOGITS" in features:
            features["RELAX_SELECTIVE_LOGITS"] = features.pop("RELAX_SFT_SELECTIVE_LOGITS")
        if profile.get("backend_profile") == "mok-bf16-ddp":
            # Earlier DDP recipes recorded an unused LCE environment variable.
            features.pop("RELAX_SFT_FUSED_LCE_CHUNK_SIZE", None)
    return build_recipe_identity(saved, extras, profile, manifest=manifest)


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
        profile = json.loads(os.environ["QWEN38_PROFILE_IDENTITY_JSON"])
        if not profile:
            settings["projection_chunk_size"] = args[15]
        identity = build_recipe_identity(settings, args[16:], profile)
        try:
            validate_recipe_identity(root, Path(os.environ["LOAD_DIR"]), identity, resume=resume, dry_run=dry_run)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        raise SystemExit(f"Unknown identity action: {action}")


if __name__ == "__main__":
    main()
