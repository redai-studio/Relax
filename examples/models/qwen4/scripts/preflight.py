#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the native BF16 recipe's model/data imports without allocating model
weights."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import pickle
import subprocess
import sys
from pathlib import Path


def validate_resume(training: argparse.Namespace, model: Path) -> int | None:
    """Return the selected native iteration only after its data cursor is
    verified."""
    load = Path(training.load) if training.load is not None else model
    tracker = load / "latest_checkpointed_iteration.txt"
    if training.ckpt_step is not None and training.ckpt_step < 0:
        raise ValueError("Qwen4 resume requires a non-negative --ckpt-step")
    if not tracker.is_file():
        source_is_hf = load.resolve() == model.resolve() and (load / "config.json").is_file()
        empty_load = not load.exists() or (load.is_dir() and not any(load.iterdir()))
        if training.ckpt_step or not (source_is_hf or empty_load):
            raise ValueError(f"No committed Qwen4 checkpoint in {load}; choose a new EXP_NAME for a fresh run")
        if training.save is not None:
            save = Path(training.save)
            if save.exists() and (not save.is_dir() or any(save.iterdir())):
                raise ValueError(f"Fresh Qwen4 training requires a new or empty checkpoint directory: {save}")
        if training.start_rollout_id not in (None, 0):
            raise ValueError("Fresh Qwen4 training must start at rollout 0")
        return None

    if training.finetune or training.no_load_optim or training.no_load_rng:
        raise ValueError("Qwen4 resume requires optimizer and RNG restore; use a new EXP_NAME for a fresh run")
    if not training.rollout_global_dataset:
        raise ValueError("Qwen4 resume requires the global rollout dataset and its saved cursor")

    import torch

    from relax.backends.megatron.checkpoint_metadata import validate_native_checkpoint
    from relax.engine.rollout.data_source import _dataset_resume_contract
    from relax.utils.utils import checkpoint_resume_step

    next_rollout = checkpoint_resume_step(str(load), training.ckpt_step)
    if training.start_rollout_id not in (None, next_rollout):
        raise ValueError(f"Selected Qwen4 checkpoint must resume at rollout {next_rollout}")
    iteration = next_rollout - 1
    cursor = load / "dataset" / f"global_dataset_state_dict_{iteration}.pt"
    if not cursor.exists():
        cursor = load / "rollout" / cursor.name  # Match the global dataset loader's legacy fallback.
    if not cursor.is_file():
        raise ValueError(
            f"Qwen4 checkpoint {iteration} has no matching data cursor in {load}; "
            "select an earlier complete pair with --ckpt-step or choose a new EXP_NAME"
        )
    try:
        state = torch.load(cursor, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot read Qwen4 checkpoint data cursor: {cursor}") from exc
    if not isinstance(state, dict) or state.get("dataset_contract") != _dataset_resume_contract(training):
        raise ValueError(f"Qwen4 checkpoint data cursor does not match the configured dataset: {cursor}")
    counters = ("sample_offset", "epoch_id", "sample_group_index", "sample_index")
    if (
        any(type(state.get(key)) is not int or state[key] < 0 for key in counters)
        or not isinstance(state.get("metadata"), dict)
        or state.get("use_streaming") is not training.use_streaming_dataset
        or state["sample_group_index"] == 0
        or state["sample_index"] != state["sample_group_index"] * training.n_samples_per_prompt
    ):
        raise ValueError(f"Invalid Qwen4 checkpoint data cursor: {cursor}")
    if training.use_streaming_dataset:
        stream = state.get("streaming_state")
        if not isinstance(stream, dict) or any(
            type(stream.get(key)) is not int or stream[key] < 0 for key in ("epoch_id", "position")
        ):
            raise ValueError(f"Invalid Qwen4 streaming data cursor: {cursor}")
    validate_native_checkpoint(load / f"iter_{iteration:07d}")
    return iteration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="Optional exact training argv after --")
    args = parser.parse_args()

    # Rollout subprocesses do not inherit the training backend's config registry.
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("preflight_sglang.py")), "--model", str(args.model)],
        check=True,
        timeout=180,
    )

    from prepare_qwen4_smoke import inspect_checkpoint

    checkpoint = inspect_checkpoint(args.model)
    # Use Relax's native registration shared with the Qwen4 SFT recipe.
    from megatron.bridge import AutoBridge
    from transformers import AutoConfig, AutoTokenizer

    from relax.backends.sglang.arguments import validate_router_replay_support
    from relax.models.qwen4 import bridge as qwen4_bridge  # noqa: F401
    from relax.utils.data.processing_utils import load_processor

    validate_router_replay_support()

    training_mode = None
    training = None
    resume_iteration = None
    if args.train_args:
        from relax.utils.arguments import parse_args

        argv = args.train_args[1:] if args.train_args[0] == "--" else args.train_args
        original_argv = sys.argv
        try:
            sys.argv = ["qwen4-recipe-preflight", *argv]
            # Megatron prints its resolved configuration; keep that diagnostic on stderr.
            with contextlib.redirect_stdout(sys.stderr):
                training = parse_args()
            training_mode = {"colocate": training.colocate, "fully_async": training.fully_async}
        finally:
            sys.argv = original_argv

        resume_iteration = validate_resume(training, args.model)

        # Exercise the same tokenizer builder as Megatron worker initialization.
        from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer

        build_tokenizer(training)

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if config.model_type != "qwen4_moe" or config.text_config.num_hidden_layers != 40:
        raise ValueError("this recipe requires the original 40-layer qwen4_moe checkpoint and native runtime patches")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    processor = load_processor(str(args.model), trust_remote_code=True)
    bridge = AutoBridge.from_hf_pretrained(str(args.model), trust_remote_code=True)
    provider = bridge.to_megatron_provider(load_weights=False)
    # Exercise the SGLang parser too, before reserving model or KV memory.
    from sglang.srt.utils.hf_transformers.config import get_config

    rollout_config = get_config(str(args.model), trust_remote_code=True)
    if (
        getattr(rollout_config, "source_model_type", None) != "qwen4_moe"
        or rollout_config.model_type != "qwen4_exp"
        or rollout_config.text_config.hidden_size != provider.hidden_size
        or rollout_config.text_config.num_hidden_layers != provider.num_layers
    ):
        raise ValueError("SGLang native Qwen4 config dispatch does not match the training provider")
    # Inspect the actual registered provider, without building a CUDA model.
    for key, expected in {"num_layers": 40, "hidden_size": 2048, "num_attention_heads": 16}.items():
        if getattr(provider, key, None) != expected:
            raise ValueError(f"Bridge provider {key}={getattr(provider, key, None)!r}, expected {expected}")

    count = 0
    with args.data.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["metadata"].get("answer_format") != "boxed":
                raise ValueError("the math reward requires the prepared boxed-answer prompts")
            ids = row["metadata"]["prompt_token_ids"]
            if not isinstance(ids, list) or not 0 < len(ids) <= 2048:
                raise ValueError("prepared prompt must have 1..2048 native token IDs")
            if any(type(token_id) is not int or not 0 <= token_id < config.text_config.vocab_size for token_id in ids):
                raise ValueError("prepared token ID is outside the model vocabulary")
            if not isinstance(row["prompt"], str) or not isinstance(row["label"], str) or not row["label"].strip():
                raise ValueError("prepared DAPO prompt and label must be strings; label cannot be empty")
            count += 1
    if count < 16:
        raise ValueError("prepared dataset must contain at least one complete 16-prompt batch")

    # Exercise the same eager/streaming loader as the rollout data-source actor.
    if training is not None:
        from relax.engine.rollout.data_source import _create_dataset
        from relax.utils.multimodal.config import MultimodalConfig

        dataset = _create_dataset(training, tokenizer, processor, MultimodalConfig.from_args(training))
        if len(dataset) != count:
            raise ValueError(f"rollout loader retained {len(dataset)} of {count} prepared prompts")

    root = Path(__file__).resolve().parents[4]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    versions = {}
    for name in ("torch", "transformers", "sglang", "ray", "megatron-bridge", "transformer-engine"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not recorded by package metadata"
    print(
        json.dumps(
            {
                "mode": "native_qwen4_bf16_not_fp4_reproduction",
                "relax_root": str(root),
                "relax_sha": git.stdout.strip() if git.returncode == 0 else "archive: record source SHA separately",
                "versions": versions,
                "model": str(args.model.resolve()),
                "config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
                "index_sha256": hashlib.sha256((args.model / "model.safetensors.index.json").read_bytes()).hexdigest(),
                "tokenizer": type(tokenizer).__name__,
                "processor": type(processor).__name__,
                "provider": type(provider).__name__,
                "source_model_type": config.model_type,
                "rollout_runtime_model_type": rollout_config.model_type,
                "checkpoint_validation": checkpoint,
                "training_mode": training_mode,
                "resume_iteration": resume_iteration,
                "data": str(args.data.resolve()),
                "prompts": count,
                "validation": "CPU config and data only; GPU load, weight sync and RL updates still required",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
