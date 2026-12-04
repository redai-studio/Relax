#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate a native BF16 Qwen4 checkpoint without rewriting its config."""

import argparse
import hashlib
import json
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


def prepare(source: Path, output: Path) -> dict[str, Any]:
    """Optionally create an unchanged symlink view; direct loading needs
    none."""
    report = inspect_checkpoint(source)
    source = source.resolve(strict=True)
    if output.is_symlink():
        raise ValueError("checkpoint view cannot be a symlink")
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("checkpoint view must be outside the shared source directory")
    output.mkdir(parents=True, exist_ok=False)
    for entry in sorted(source.iterdir()):
        if not entry.name.startswith("."):
            (output / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    return {**report, "checkpoint_view": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Unmodified shared HF checkpoint directory")
    parser.add_argument("--output", type=Path, help="Optional new symlink view; config is never rewritten")
    args = parser.parse_args()
    try:
        report = inspect_checkpoint(args.source) if args.output is None else prepare(args.source, args.output)
        print(json.dumps(report, sort_keys=True))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Qwen4 smoke checkpoint preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
