# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Persist and validate long-context recipe identity without loading
weights."""

import json
import os
import sys
from collections.abc import Collection
from pathlib import Path
from typing import Any

from relax.utils.env import EnvProperty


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
SELECTIVE_LOGITS_FLAGS = {"--sft-selective-logits": True, "--no-sft-selective-logits": False}
LEGACY_SELECTIVE_ENV = "RELAX_SFT_SELECTIVE_LOGITS"
LEGACY_CE_ENV = ("RELAX_SFT_FUSED_LINEAR_CE", "RELAX_LOGPROB_CE_IMPL", "RELAX_MTP_CE_IMPL")
LEGACY_ENV_KEYS = (LEGACY_SELECTIVE_ENV, *LEGACY_CE_ENV)
DEFAULT_CE_BACKEND = "fused_linear_ce"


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
        "--cross-entropy-backend",
    }
    skip_flags = {"--use-checkpoint-opt_param-scheduler", "--use-clearml", *SELECTIVE_LOGITS_FLAGS}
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
        or key in {"RELAX_QSA_EXACT_FRESH_MODE", "MCORE_QSA_SPARSE_BACKEND"}
    }
    return {"backend_profile": "mok-fsdp-bf16", "argv": semantic, "features": features}


def _without_save_interval(argv: list[str]) -> list[str]:
    result = []
    args = iter(argv)
    for arg in args:
        key, separator, _ = arg.partition("=")
        if key == "--save-interval":
            if not separator:
                next(args)
        else:
            result.append(arg)
    return result


def build_recipe_identity(settings: dict[str, str], extra_args: list[str], profile: dict[str, Any]) -> dict[str, Any]:
    identity: dict[str, Any] = dict(settings)
    args = iter(extra_args)
    extras = []
    for arg in args:
        if arg == "--ckpt-step":
            next(args)
        elif not arg.startswith("--ckpt-step=") and arg != "--use-checkpoint-opt_param-scheduler":
            extras.append(arg)
    identity["extra_args"] = _without_save_interval(extras) if profile else extras
    if profile:
        identity["profile"] = profile
    return identity


def _reject_legacy_env(env: Collection[str], source: str) -> None:
    if LEGACY_SELECTIVE_ENV in env:
        raise ValueError(f"Remove {LEGACY_SELECTIVE_ENV} from {source} and use a selective logits CLI switch")
    for key in LEGACY_CE_ENV:
        if key in env:
            raise ValueError(f"Remove {key} from {source} and use --cross-entropy-backend")


def _normalize_overrides(
    argv: list[str], *, legacy: bool = False
) -> tuple[list[str], dict[str, str], str | None, bool | None]:
    normalized = []
    worker_settings = {}
    backend = selective = None
    args = iter(argv)
    for arg in args:
        key, separator, value = arg.partition("=")
        if arg in SELECTIVE_LOGITS_FLAGS:
            selective = SELECTIVE_LOGITS_FLAGS[arg]
        elif key == "--cross-entropy-backend":
            backend = value if separator else next(args)
        elif key == "--train-env-vars":
            worker_env = json.loads(value if separator else next(args))
            if not legacy:
                _reject_legacy_env(worker_env, "--train-env-vars")
            worker_settings = {key: worker_env.pop(key) for key in LEGACY_ENV_KEYS if key in worker_env}
            # Preserve an explicit empty override. The last dictionary replaces the built-in one.
            normalized.extend((key, json.dumps(worker_env, sort_keys=True)))
        else:
            normalized.append(arg)
    return normalized, worker_settings, backend, selective


def _legacy_ce_backend(env: dict[str, str]) -> str:
    fused_key, logprob_key, mtp_key = LEGACY_CE_ENV
    fused = EnvProperty(fused_key, bool, False).parse(env.get(fused_key, "1"))
    logprob = EnvProperty(logprob_key, str, "native").parse(env.get(logprob_key))
    mtp = EnvProperty(mtp_key, str, "native").parse(env.get(mtp_key))
    if fused and (not (logprob_key in env or mtp_key in env) or logprob == mtp == "te"):
        return DEFAULT_CE_BACKEND
    if not fused and logprob == mtp and logprob in ("native", "te"):
        return logprob
    raise ValueError(
        "Saved main and MTP CE settings cannot be reproduced by one --cross-entropy-backend. "
        "Resume this checkpoint with the original Relax revision."
    )


def _normalize_saved_identity(
    saved: dict[str, Any], source: Path, requested_selective: bool | None
) -> tuple[str, bool]:
    legacy = "sft_selective_logits" not in saved
    saved["extra_args"], saved_worker, saved_cli_backend, saved_cli_selective = _normalize_overrides(
        saved.get("extra_args", []), legacy=legacy
    )
    profile = saved.get("profile")
    if profile:
        saved["extra_args"] = _without_save_interval(saved["extra_args"])
        if profile.get("backend_profile") == "mok-bf16-ddp":
            # Earlier DDP recipes recorded an unused LCE environment variable.
            profile.get("features", {}).pop("RELAX_SFT_FUSED_LCE_CHUNK_SIZE", None)
    backend_record = profile if profile else saved
    backend = backend_record.get("cross_entropy_backend", saved_cli_backend or DEFAULT_CE_BACKEND)
    if legacy:
        features = profile["features"] if profile else {}
        profile_env = {key: features.pop(key) for key in LEGACY_ENV_KEYS if key in features}
        try:
            effective = json.loads((source / "logs/effective-config.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            effective = {}
        _, effective_worker, effective_backend, selective = _normalize_overrides(
            effective.get("argv", []), legacy=True
        )
        env = {**profile_env, **effective.get("env_vars", {}), **effective_worker, **saved_worker}
        if selective is None:
            selective = saved_cli_selective
        if selective is None and env.get(LEGACY_SELECTIVE_ENV) is not None:
            selective = EnvProperty(LEGACY_SELECTIVE_ENV, bool, False).parse(env[LEGACY_SELECTIVE_ENV])
        if selective is None:
            if requested_selective is None:
                raise ValueError(
                    "Cannot determine the saved selective logits setting. "
                    "Confirm the original setting with --sft-selective-logits or --no-sft-selective-logits"
                )
            selective = requested_selective
        saved["sft_selective_logits"] = selective
        # A saved worker override is authoritative if a newer launch replaced the effective log.
        if saved_worker.keys() & LEGACY_CE_ENV:
            backend = _legacy_ce_backend(env)
        else:
            backend = effective_backend or saved_cli_backend or _legacy_ce_backend(env)
    backend_record["cross_entropy_backend"] = backend
    return backend, saved["sft_selective_logits"]


def validate_recipe_identity(
    root: Path, source: Path, identity: dict[str, Any], *, resume: bool, dry_run: bool
) -> list[str]:
    """Resolve recipe defaults and reject incompatible changes on resume."""
    identity = dict(identity)
    if profile := identity.get("profile"):
        identity["profile"] = dict(profile)
    identity["extra_args"], _, requested_backend, requested_selective = _normalize_overrides(identity["extra_args"])
    same_output = root.resolve() == source.resolve()
    tracker = source / "latest_checkpointed_iteration.txt"
    manifest = source / "recipe-config.json"
    saved_identity = None
    backend, selective = DEFAULT_CE_BACKEND, True
    if resume:
        if not tracker.is_file() or not manifest.is_file():
            raise ValueError("Resume requires the original checkpoint tracker and recipe-config.json")
        saved_identity = json.loads(manifest.read_text())
        backend, selective = _normalize_saved_identity(saved_identity, source, requested_selective)
    elif (root / "latest_checkpointed_iteration.txt").exists():
        raise ValueError("Checkpoint already exists: use RESUME=1 or choose a new EXP_NAME")
    backend = requested_backend if requested_backend is not None else backend
    selective = requested_selective if requested_selective is not None else selective
    identity.get("profile", identity)["cross_entropy_backend"] = backend
    identity["sft_selective_logits"] = selective
    if saved_identity is not None and (
        type(saved_identity["sft_selective_logits"]) is not bool or saved_identity != identity
    ):
        raise ValueError(
            "Resume recipe differs from the saved configuration; keep context length, data and training settings unchanged"
        )
    if resume and not same_output and (root / "latest_checkpointed_iteration.txt").exists():
        raise ValueError("Resume output already has checkpoints; choose a fresh EXP_NAME")
    if not dry_run and (not resume or not same_output):
        root.mkdir(parents=True, exist_ok=True)
        (root / "recipe-config.json").write_text(json.dumps(identity, indent=2) + "\n")
    defaults = []
    if requested_backend is None:
        defaults.extend(("--cross-entropy-backend", backend))
    if requested_selective is None:
        defaults.append("--sft-selective-logits" if selective else "--no-sft-selective-logits")
    return defaults


def main() -> None:
    action, *args = sys.argv[1:]
    if action == "profile":
        print(json.dumps(build_profile_identity(json.loads(args[0]), args[1:])))
    elif action == "check":
        root, resume, dry_run = Path(args[0]), args[1] == "1", args[2] == "1"
        settings = dict(zip(IDENTITY_KEYS, args[3:15], strict=True))
        identity = build_recipe_identity(settings, args[15:], json.loads(os.environ["QWEN38_PROFILE_IDENTITY_JSON"]))
        try:
            _reject_legacy_env(os.environ, "the launcher environment")
            _reject_legacy_env(
                json.loads(os.environ.get("RUNTIME_ENV_JSON", "{}")).get("env_vars", {}), "RUNTIME_ENV_JSON"
            )
            defaults = validate_recipe_identity(
                root, Path(os.environ["LOAD_DIR"]), identity, resume=resume, dry_run=dry_run
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(" ".join(defaults))
    else:
        raise SystemExit(f"Unknown identity action: {action}")


if __name__ == "__main__":
    main()
