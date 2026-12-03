# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU checkpoint export for DeepSeek V4.1."""

from __future__ import annotations

import hashlib
import re
import shutil
import stat
from pathlib import Path
from typing import Any

from relax.utils.model_assets import load_model_assets
from scripts.tools.convert_checkpoint_mapping import Conversion, TensorSlice, normalize_key


assets = load_model_assets("deepseekv41")


def build_conversions(
    tensors: dict[str, Any], config: dict[str, Any], reference: dict[str, dict[str, Any]]
) -> list[Conversion]:
    """Reverse the V4.1 Bridge mappings from global DCP tensors on CPU."""
    text = config.get("text_config", config)
    names = {normalize_key(key): key for key in tensors}
    if len(names) != len(tensors):
        raise ValueError("Duplicate normalized checkpoint keys")

    def select(name: str) -> TensorSlice:
        key = names[name]
        shape = tuple(tensors[key].size)
        return TensorSlice(key, shape, (0,) * len(shape))

    top = {
        "embedding.word_embeddings.weight": "embed.weight",
        "output_layer.weight": "head.weight",
        "decoder.final_layernorm.weight": "norm.weight",
    }
    direct = {
        **assets.V41_REPLICATED_LAYER_WEIGHTS,
        "self_attention.linear_q_up_proj.weight": "attn.wq_b.weight",
        "self_attention.linear_o_group_proj": "attn.wo_a.weight",
        "self_attention.core_attention.attn_sink": "attn.attn_sink",
        "self_attention.linear_proj.weight": "attn.wo_b.weight",
        "mlp.shared_experts.linear_fc2.weight": "ffn.shared_experts.w2.weight",
    }
    jobs = []
    for name in sorted(names):
        item = select(name)
        if name in top:
            target = top[name]
            if target in ("embed.weight", "head.weight"):
                # Vocab parallel weights may include partition padding.
                shape = tuple(reference[target]["shape"])
                if len(shape) != 2 or len(item.shape) != 2 or shape[0] > item.shape[0] or shape[1] != item.shape[1]:
                    raise ValueError(f"Invalid V4.1 padded vocabulary {name}: {item.shape} vs {shape}")
                item = TensorSlice(item.key, shape, (0, 0))
            jobs.append(Conversion((item,), (target,)))
            continue
        match = re.fullmatch(r"decoder\.layers\.(\d+)\.(.+)", name)
        if not match:
            raise ValueError(f"Unsupported V4.1 checkpoint tensor: {name}")
        layer, suffix = match.groups()
        prefix = f"layers.{layer}."
        if suffix in direct:
            target = prefix + direct[suffix]
            # The Bridge synthesizes a zero text-only router bias for source
            # checkpoints which omit it. Bias updates are disabled in V4.1.
            if suffix != "mlp.router.expert_bias" or target in reference:
                jobs.append(Conversion((item,), (target,)))
        elif suffix == "mlp.shared_experts.linear_fc1.weight":
            outputs = tuple(prefix + f"ffn.shared_experts.w{i}.weight" for i in (1, 3))
            jobs.append(Conversion((item,), outputs, "split_mlp"))
        elif suffix in ("mlp.experts.experts.linear_fc1.weight", "mlp.experts.experts.linear_fc2.weight"):
            if len(item.shape) != 3 or item.shape[0] != text["n_routed_experts"]:
                raise ValueError(f"Invalid V4.1 global expert shape: {name}: {item.shape}")
            fc1 = suffix.endswith("linear_fc1.weight")
            for expert in range(item.shape[0]):
                part = TensorSlice(item.key, (1, *item.shape[1:]), (expert, 0, 0), True)
                outputs = tuple(prefix + f"ffn.experts.{expert}.w{i}.weight" for i in ((1, 3) if fc1 else (2,)))
                jobs.append(Conversion((part,), outputs, "split_mlp" if fc1 else "copy"))
        else:
            hc = re.fullmatch(r"(self_attention|mlp)_hyper_connection\.(.+)", suffix)
            if not hc:
                raise ValueError(f"Unsupported V4.1 checkpoint tensor: {name}")
            field = hc[2]
            stem = prefix + ("hc_attn" if hc[1] == "self_attention" else "hc_ffn")
            if field in ("mapping_proj.weight", "bias"):
                jobs.append(Conversion((item,), (stem + ("_fn" if field == "mapping_proj.weight" else "_base"),)))
            elif field == "alpha_pre":
                group = tuple(select(name.removesuffix("pre") + part) for part in ("pre", "post", "res"))
                jobs.append(Conversion(group, (stem + "_scale",), "concat"))
            elif field not in ("alpha_post", "alpha_res") or name.rsplit("_", 1)[0] + "_pre" not in names:
                raise ValueError(f"Unsupported/incomplete V4.1 hyper connection tensor: {name}")
    return jobs


def validate_export_base(checkpoint: Path, model: Path, config: dict[str, Any]) -> None:
    if config.get("vision_config"):
        assets.check_frozen_base(checkpoint, model)
    elif (checkpoint / assets.FROZEN_BASE_RECORD).is_file():
        raise ValueError(f"This DCP requires {assets.CHECKPOINT_BASE_REQUIREMENTS[assets.FROZEN_BASE_RECORD]}.")


def frozen_tensor_groups(config: dict[str, Any], schema: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Validate and identify the non-persistent tensors that the CPU exporter may copy from the base."""
    groups = {}
    for layer in config.get("text_config", config).get("engram_layer_ids", ()):
        for field, allowed in (("weight", ("F8_E4M3", "U8")), ("scale", ("F8_E8M0", "U8"))):
            name = f"layers.{layer}.engram.embed.{field}"
            if schema.get(name, {}).get("dtype") not in allowed:
                raise ValueError(f"Missing or invalid frozen V4.1 Engram tensor: {name}")
            groups[name] = "engram"
    if config.get("vision_config"):
        for name, shape in assets.vision_tensor_shapes(config).items():
            if name not in schema:
                raise ValueError(f"Missing native vision tensor: {name}")
            assets.validate_vision_entry(name, schema[name], shape)
            groups[name] = "vision"
    return groups


def export_metadata(model: Path) -> dict[str, Any]:
    return {
        "base_sha256": {
            name: hashlib.sha256((model / name).read_bytes()).hexdigest()
            for name in ("config.json", "model.safetensors.index.json", "conversion.json")
            if (model / name).is_file()
        }
    }


def finalize_export(config: dict[str, Any], model: Path, staging: Path, shard_names: set[str]) -> None:
    if not config.get("vision_config"):
        return
    for asset in assets.NATIVE_VISION_FILES:
        (staging / asset).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model / asset, staging / asset)
    for license_path in model.glob("LICENSE*"):
        if license_path.is_file():
            shutil.copyfile(license_path, staging / license_path.name)
    # Publish all trained/frozen shards with the same umask-derived permissions as the HF metadata.
    file_mode = stat.S_IMODE((staging / "model.safetensors.index.json").stat().st_mode)
    for filename in shard_names:
        (staging / filename).chmod(file_mode)
    staging.chmod(stat.S_IMODE((staging / "inference").stat().st_mode))
