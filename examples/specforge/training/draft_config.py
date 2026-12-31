# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate DSpark V4 and DFlash workflow compatibility and script
overrides."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Mapping

    from examples.specforge.config import SpecforgeWorkflowConfig


def load_draft_config(path: str) -> dict[str, Any]:
    with open(path) as stream:
        config = json.load(stream)
    validate_draft_config(config)
    if "block_size" not in config:
        config["block_size"] = config["dflash_config"]["block_size"]
    return config


def validate_draft_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise ValueError("draft config must be a JSON object")
    if config.get("architectures") == ["DFlashDraftModel"]:
        validate_dflash_config(config)
        return
    if config.get("model_type") != "deepseek_v4_dspark_draft" or config.get("architectures") != ["DSparkV4DraftModel"]:
        raise ValueError("draft config must describe DSparkV4DraftModel (deepseek_v4_dspark_draft)")
    if "intermediate_size" in config:
        raise ValueError("DSpark V4 uses moe_intermediate_size; remove the ineffective intermediate_size JSON field")
    for field, minimum in (
        ("num_hidden_layers", 1),
        ("block_size", 2),
        ("moe_intermediate_size", 1),
        ("hidden_size", 1),
    ):
        value = config.get(field)
        if type(value) is not int or value < minimum:
            raise ValueError(f"draft config {field} must be an integer >= {minimum}, got {value!r}")
    dflash = config.get("dflash_config")
    if not isinstance(dflash, dict):
        raise ValueError("draft config dflash_config must be an object with target_layer_ids")
    validate_target_layer_ids(dflash.get("target_layer_ids"))


def validate_target_layer_ids(layers: list[int]) -> None:
    if (
        not isinstance(layers, list)
        or not layers
        or any(type(layer) is not int or layer < 0 for layer in layers)
        or layers != sorted(set(layers))
    ):
        raise ValueError("target_layer_ids must be nonempty, nonnegative, strictly increasing integers")


def validate_dflash_config(config: dict[str, Any]) -> None:
    """Validate a Qwen-shaped DFlash draft without changing its attention
    layout."""
    if config.get("model_type") != "qwen3" or config.get("architectures") != ["DFlashDraftModel"]:
        raise ValueError("DFlash requires DFlashDraftModel with model_type=qwen3")
    for key, minimum in (
        ("num_hidden_layers", 1),
        ("hidden_size", 1),
        ("intermediate_size", 1),
        ("vocab_size", 1),
        ("num_target_layers", 2),
    ):
        if type(config.get(key)) is not int or config[key] < minimum:
            raise ValueError(f"DFlash {key} must be an integer >= {minimum}")
    layer_types = config.get("layer_types")
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != config["num_hidden_layers"]
        or any(layer not in ("full_attention", "sliding_attention") for layer in layer_types)
    ):
        raise ValueError(
            "DFlash layer_types must contain one full_attention or sliding_attention entry per draft layer"
        )
    window = config.get("sliding_window")
    if "sliding_attention" in layer_types:
        if config.get("use_sliding_window") is not True or type(window) is not int or window < 1:
            raise ValueError(
                "DFlash sliding_attention requires use_sliding_window=true and a positive integer sliding_window"
            )
    elif window is not None:
        raise ValueError("DFlash full_attention-only drafts require no sliding_window")
    method = config.get("dflash_config") or {}
    if not isinstance(method, dict):
        raise ValueError("DFlash dflash_config must be a JSON object")
    if method.get("projector_type", "dflash") != "dflash":
        raise ValueError("DFlash config must not select a different projector_type")
    layers = method.get("target_layer_ids")
    validate_target_layer_ids(layers)
    if layers[-1] >= config["num_target_layers"] - 1:
        raise ValueError("DFlash target_layer_ids must be below the target's final layer")
    mask = method.get("mask_token_id")
    if type(mask) is not int or not 0 <= mask < config["vocab_size"]:
        raise ValueError("DFlash config must define a valid dflash_config.mask_token_id")
    block_size = config.get("block_size", method.get("block_size"))
    if type(block_size) is not int or block_size < 2:
        raise ValueError("DFlash block_size must be an integer >= 2")
    nested = method.get("block_size", block_size)
    if type(nested) is not int or nested != block_size:
        raise ValueError("DFlash top-level and nested block_size must agree")


def dflash_target_keys(model_type: str | None) -> dict[str, str]:
    """Frozen text weights in each supported target checkpoint layout."""
    if model_type in ("qwen3_5", "qwen3_5_moe"):
        return {"embedding_key": "model.language_model.embed_tokens.weight", "lm_head_key": "lm_head.weight"}
    if model_type == "kimi_k3":
        return {
            "embedding_key": "language_model.model.embed_tokens.weight",
            "lm_head_key": "language_model.lm_head.weight",
        }
    raise ValueError(f"offline DFlash supports Qwen3.5 dense/MoE and Kimi-K3 text capture only, got {model_type!r}")


def validate_dflash_target(draft: dict[str, Any], target: dict[str, Any]) -> None:
    """Check text dimensions without loading target or draft weights."""
    validate_dflash_config(draft)
    model_type = target.get("model_type")
    dflash_target_keys(model_type)
    text = target.get("text_config") or target
    if model_type == "kimi_k3":
        if not isinstance(text, dict) or text.get("model_type") != "kimi_linear":
            raise ValueError("Kimi-K3 DFlash requires text_config.model_type=kimi_linear")
        if text.get("dsa_config") is not None or target.get("dsa_config") is not None:
            raise ValueError("Kimi-K3.1 DSA is not supported for offline DFlash")
        if target.get("tie_word_embeddings") or text.get("tie_word_embeddings"):
            raise ValueError("Kimi-K3 DFlash requires tie_word_embeddings=false")
    for draft_key, target_key in (
        ("hidden_size", "hidden_size"),
        ("vocab_size", "vocab_size"),
        ("num_target_layers", "num_hidden_layers"),
    ):
        if draft[draft_key] != text.get(target_key):
            raise ValueError(
                f"DFlash {draft_key}={draft[draft_key]} differs from target {target_key}={text.get(target_key)}"
            )


def normalize_dflash_export(path: str, draft_config_path: str) -> None:
    """Normalize the HF export for the pinned SGLang DFlash loader.

    Mirrors SpecForge e8b4ea7's scripts/gates/normalize_dflash_export.py while
    checking that training preserved the draft's attention layout. No weights
    change.
    """
    expected = load_draft_config(draft_config_path)
    config_path = Path(path) / "config.json"
    config = json.loads(config_path.read_text())
    validate_dflash_config(config)
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "block_size", "layer_types", "sliding_window"):
        if config.get(key) != expected.get(key):
            raise ValueError(f"DFlash export differs from training config: {key}")
    for key in ("use_sliding_window", "max_window_layers"):
        if key in expected and config.get(key) != expected[key]:
            raise ValueError(f"DFlash export differs from training config: {key}")
    for key in ("target_layer_ids", "mask_token_id"):
        if config["dflash_config"][key] != expected["dflash_config"][key]:
            raise ValueError(f"DFlash export differs from training config: {key}")
    config.pop("auto_map", None)
    config_path.write_text(json.dumps(config, indent=2) + "\n")


def validate_draft_compatibility(config: SpecforgeWorkflowConfig) -> None:
    """Read draft/target metadata and validate only the configured paths in
    use.

    Offline launchers and online consumers share these checks without creating
    a workflow, runner or output artifacts. Random initialization, supplied
    weights and exact resume do not need target-copy compatibility; official
    bundling still does when the export stage is enabled.
    """
    draft_config = load_draft_config(config.draft.config_path)
    is_dflash = draft_config.get("architectures") == ["DFlashDraftModel"]
    if is_dflash != (config.draft.algorithm == "dflash"):
        raise ValueError("draft JSON architecture does not match draft.algorithm")
    layer_ids = draft_config["dflash_config"]["target_layer_ids"]
    if layer_ids != config.capture.aux_layer_ids:
        raise ValueError(
            f"draft config target_layer_ids={layer_ids} != capture.aux_layer_ids="
            f"{config.capture.aux_layer_ids}; captured features would not match main_proj"
        )
    draft = config.draft
    if is_dflash:
        with open(os.path.join(config.target.model_path, "config.json")) as stream:
            target = json.load(stream)
        validate_dflash_target(draft_config, target)
        for key, expected in dflash_target_keys(target["model_type"]).items():
            if getattr(config.target, key) != expected:
                raise ValueError(f"DFlash target requires {key}={expected}")
        mask = draft_config["dflash_config"]["mask_token_id"]
        if config.target.mask_token_id not in (None, mask):
            raise ValueError("target.mask_token_id must match the DFlash draft config")
        return
    initializing = (
        "init" in config.run.stages
        and draft.init != "random"
        and not draft.checkpoint_path
        and not config.training.resume_from
    )
    official_export = "export" in config.run.stages and config.export.format == "official_bundle"
    # Stages and feature projection have independent sizes. Only the target-copy
    # initializer assigns one stage per captured feature.
    if initializing and draft.init == "from_target" and draft_config["num_hidden_layers"] != len(layer_ids):
        raise ValueError(
            f"from_target initialization requires num_hidden_layers={len(layer_ids)} to match "
            "target_layer_ids; use draft.init=random for a custom stage count"
        )
    if initializing or official_export:
        target_config = _validate_draft_matches_target(draft_config, config.target.model_path)
        if official_export or draft.init == "from_official":
            official_layers = target_config.get("dspark_target_layer_ids")
            expected = {
                "num_hidden_layers": len(official_layers) if isinstance(official_layers, list) else None,
                "target_layer_ids": official_layers,
            }
            actual = {"num_hidden_layers": draft_config["num_hidden_layers"], "target_layer_ids": layer_ids}
            if official_export:
                expected["block_size"] = target_config.get("dspark_block_size")
                actual["block_size"] = draft_config["block_size"]
            mismatched = {key: (actual[key], value) for key, value in expected.items() if actual[key] != value}
            if mismatched:
                purpose = "official_bundle export" if official_export else "from_official initialization"
                raise ValueError(
                    f"{purpose} requires the official draft configuration; mismatched {mismatched} "
                    "(draft, official). Use draft.init=random and export.format=hf for a custom architecture."
                )


def _validate_draft_matches_target(draft_config: dict[str, Any], target_model_path: str) -> dict[str, Any]:
    """Weight copying and official bundling both require target-sized MoE."""
    target_config_path = os.path.join(target_model_path, "config.json")
    with open(target_config_path) as stream:
        target_config = json.load(stream)

    mismatched = {
        key: (draft_config.get(key), target_config.get(key))
        for key in ("hidden_size", "n_routed_experts", "n_shared_experts", "moe_intermediate_size")
        if draft_config.get(key) != target_config.get(key)
    }
    if mismatched:
        raise ValueError(
            f"draft config differs from the target on {mismatched} (draft, target). Weight-copy "
            "initialization and official_bundle export require matching dimensions. "
            "Use draft.init=random and export.format=hf to train a reduced draft."
        )
    return target_config


def resolve_draft_config(source: str, output_dir: str, overrides: Mapping[str, int]) -> str:
    """Reuse compatible sources or publish an immutable JSON for SpecForge.

    Exact resume compares both the path and the raw bytes of this file. Reuse
    the same snapshot on resubmission.
    """
    source_path = Path(source).expanduser().resolve()
    with source_path.open() as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("draft config must be a JSON object")
    is_dflash = config.get("architectures") == ["DFlashDraftModel"]
    if is_dflash:
        validate_dflash_config(config)
        # Released Kimi-K3 drafts carry only the nested value. SpecForge
        # reads config.block_size even for a weights-only warm start.
        if "block_size" not in config:
            overrides = {"block_size": config["dflash_config"]["block_size"], **overrides}
    width_key = "intermediate_size" if is_dflash else "moe_intermediate_size"
    unknown = set(overrides) - {"num_hidden_layers", "block_size", width_key}
    if unknown:
        raise ValueError(f"unsupported draft overrides: {sorted(unknown)}")
    if is_dflash and overrides.get("num_hidden_layers", config["num_hidden_layers"]) != config["num_hidden_layers"]:
        if "sliding_attention" in config["layer_types"]:
            raise ValueError("cannot resize a DFlash sliding/mixed attention layout; provide an explicit draft config")
        config["layer_types"] = ["full_attention"] * overrides["num_hidden_layers"]
        config["max_window_layers"] = overrides["num_hidden_layers"]
    config.update(overrides)
    if is_dflash and "block_size" in overrides and "block_size" in config["dflash_config"]:
        config["dflash_config"]["block_size"] = overrides["block_size"]
    validate_draft_config(config)
    # Ray unpacks --working-dir under a node-local, revision-dependent path.
    # Keep a byte-identical shared copy for these inputs, including on resubmission.
    packaged = any(part.startswith("_ray_pkg_") for part in source_path.parts)
    if not overrides and not packaged:
        return str(source_path)

    content = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode() if overrides else source_path.read_bytes()
    config_dir = Path(output_dir).expanduser().resolve() / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    snapshot = config_dir / f"draft-{hashlib.sha256(content).hexdigest()}.json"
    # Publish a complete file without replacing an existing job's snapshot.
    with tempfile.NamedTemporaryFile(dir=config_dir, prefix=".draft-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        try:
            os.link(temporary, snapshot)
        except FileExistsError:
            if snapshot.read_bytes() != content:
                raise ValueError(f"draft config snapshot was modified: {snapshot}") from None
    finally:
        temporary.unlink()
    return str(snapshot)
