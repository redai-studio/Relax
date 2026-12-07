#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the native BF16 recipe's model/data imports without allocating model
weights."""

import argparse
import contextlib
import copy
import hashlib
import importlib.metadata
import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any


_EXPECTED_TEXT_SHAPE = {
    "num_hidden_layers": 40,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [2],
    "split_ngram_parts": 128,
}


def inspect_checkpoint(source: Path) -> dict[str, Any]:
    """Validate the native HF checkpoint without changing its files."""
    source = source.resolve(strict=True)

    config_bytes = (source / "config.json").read_bytes()
    config = json.loads(config_bytes)
    text_config = config["text_config"]
    vision_config = config["vision_config"]
    if (
        config.get("model_type") != "qwen4_moe"
        or config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]
        or text_config.get("model_type") != "qwen4_moe_text"
        or vision_config.get("model_type") != "qwen4_moe_vision"
        or text_config.get("dtype") != "bfloat16"
        or config.get("quantization_config")
        or text_config.get("quantization_config")
    ):
        raise ValueError("expected the official BF16 Qwen4-35B-A3B checkpoint configuration")
    wrong_sizes = {
        key: (text_config.get(key), expected)
        for key, expected in _EXPECTED_TEXT_SHAPE.items()
        if text_config.get(key) != expected
    }
    if wrong_sizes:
        raise ValueError(f"unexpected Qwen4 architecture fields (actual, expected): {wrong_sizes}")

    index_bytes = (source / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index_bytes)["weight_map"]
    weights = set(weight_map.values())
    if not weights or any(Path(name).name != name or not (source / name).is_file() for name in weights):
        raise ValueError("checkpoint index references a missing or non-local weight file")
    shard_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{}.weight"
    if any(shard_key.format(i) not in weight_map for i in range(text_config["split_ngram_parts"])):
        raise ValueError("checkpoint index is missing PLE shards")

    entries = sorted(
        entry for entry in source.iterdir() if entry.name != "config.json" and not entry.name.startswith(".")
    )
    if any(not entry.exists() for entry in entries):
        raise ValueError("checkpoint source has dangling entries")
    tokenizer_bytes = (source / "tokenizer_config.json").read_bytes()
    processor_bytes = (source / "processor_config.json").read_bytes()

    return {
        "mode": "native_qwen4_bf16",
        "source": str(source),
        "source_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "source_weight_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "source_tokenizer_config_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
        "source_processor_config_sha256": hashlib.sha256(processor_bytes).hexdigest(),
        "weight_files": len(weights),
        "text_shape": {key: text_config[key] for key in _EXPECTED_TEXT_SHAPE},
    }


def validate_sglang(model: Path) -> dict[str, Any]:
    """Check rollout imports in a process without Megatron registration."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    names = ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")
    registered = {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING}
    original_config = (model / "config.json").read_bytes()

    from sglang.srt.utils.hf_transformers.config import get_config
    from sglang.srt.utils.hf_transformers.processor import get_processor

    config = get_config(str(model), trust_remote_code=True)
    processor = get_processor(str(model), model_name=str(model), trust_remote_code=True)
    if config.model_type != "qwen4_exp" or getattr(config, "source_model_type", None) != "qwen4_moe":
        raise ValueError("SGLang did not dispatch the original Qwen4 configuration")
    if type(processor).__name__ != "Qwen4VLProcessor":
        raise ValueError(f"expected native Qwen4VLProcessor, got {type(processor).__name__}")
    if any(name == "megatron" or name.startswith("megatron.") for name in sys.modules):
        raise RuntimeError("rollout preflight must not inherit Megatron config registration")
    if {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING} != registered:
        raise RuntimeError("SGLang changed the native Transformers config registry")
    if (model / "config.json").read_bytes() != original_config:
        raise RuntimeError("rollout preflight must not rewrite the source checkpoint")
    return {
        "validation": "isolated SGLang config and processor loading",
        "processor": type(processor).__name__,
        "config_sha256": hashlib.sha256(original_config).hexdigest(),
        "megatron_imported": False,
        "native_registry_unchanged": True,
    }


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


def validate_dataset(
    path: str, tokenizer: Any, processor: Any, vocab_size: int, training: argparse.Namespace | None = None
) -> dict:
    """Exercise a bounded slice through the production loader, without cleaning
    data."""
    from relax.utils.data.data import Dataset
    from relax.utils.data.data_utils import get_preencoded_text_prompt_ids, parse_generalized_path

    path_spec, row_slice = parse_generalized_path(path)
    start = (row_slice.start or 0) if row_slice else 0
    stop = min(row_slice.stop, start + 128) if row_slice and row_slice.stop is not None else start + 128
    bounded_path = f"{path_spec}@[{start}:{stop}]"
    if training is None:
        dataset = Dataset(
            bounded_path,
            tokenizer,
            processor,
            max_length=2048,
            prompt_key="prompt",
            label_key="reward_model.ground_truth",
            metadata_key="extra_info",
            apply_chat_template=True,
            apply_chat_template_kwargs={"enable_thinking": True},
        )
    else:
        from relax.engine.rollout.data_source import _create_dataset
        from relax.utils.multimodal.config import MultimodalConfig

        sampled = copy.copy(training)
        sampled.prompt_data = bounded_path
        sampled.use_streaming_dataset = False
        dataset = _create_dataset(sampled, tokenizer, processor, MultimodalConfig.from_args(sampled))
    if len(dataset) < 16:
        raise ValueError("the first 128 source rows must include one complete 16-prompt batch within the length limit")
    for sample in dataset.samples:
        if not isinstance(sample.label, str) or not sample.label.strip():
            raise ValueError("DAPO ground_truth must be a nonempty string")
        ids = get_preencoded_text_prompt_ids(sample)
        if ids is None or any(token_id >= vocab_size for token_id in ids):
            raise ValueError("the Qwen4 chat template must preserve native prompt token IDs within the vocabulary")
    return {"checked_source_rows_limit": 128, "validated_prompts": len(dataset)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--sglang-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="Optional exact training argv after --")
    args = parser.parse_args()

    if args.sglang_only:
        print(json.dumps(validate_sglang(args.model), sort_keys=True))
        return
    if args.data is None:
        parser.error("--data is required for the training preflight")

    # Rollout subprocesses do not inherit the training backend's config registry.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--model", str(args.model), "--sglang-only"],
        check=True,
        timeout=180,
    )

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

    data_path = training.prompt_data if training is not None else str(args.data)
    data_validation = validate_dataset(data_path, tokenizer, processor, config.text_config.vocab_size, training)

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
                "data": data_path,
                "data_validation": data_validation,
                "validation": "CPU config and data only; GPU load, weight sync and RL updates still required",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
