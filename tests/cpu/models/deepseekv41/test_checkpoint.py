# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate the execution checkpoint using headers only, without model
dependencies."""

import json
import os
import shutil
import struct
import subprocess
import sys
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest

from relax.models.deepseekv41.assets import NATIVE_VISION_FILES, read_safetensors_header, vision_tensor_shapes
from relax.models.deepseekv41.checkpoint import validate_bf16_checkpoint


def _checkpoint(path: Path, *, dtype: str = "BF16", frozen_dtype: str = "F8_E4M3", vision: bool = False) -> Path:
    path.mkdir()
    config = {
        "model_type": "deepseek_v41",
        "text_config": {"model_type": "deepseek_v41_text", "num_hidden_layers": 2, "engram_layer_ids": [1]},
    }
    header = {
        "embed.weight": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]},
        "layers.1.engram.wkv.weight": {"dtype": dtype, "shape": [1, 2], "data_offsets": [4, 8]},
        "layers.1.engram.embed.weight": {"dtype": frozen_dtype, "shape": [1, 32], "data_offsets": [8, 40]},
        "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [1, 1], "data_offsets": [40, 41]},
        "layers.0.ffn.experts.0.w1.weight": {"dtype": dtype, "shape": [1, 2], "data_offsets": [41, 45]},
        "layers.0.hc_attn_fn": {"dtype": "F32", "shape": [1], "data_offsets": [45, 49]},
    }
    if vision:
        config["image_token_id"] = 1
        config["text_config"].update(hidden_size=2, vocab_size=4, n_routed_experts=1)
        config["vision_config"] = {
            "num_hidden_layers": 1,
            "hidden_size": 2,
            "intermediate_size": 2,
            "patch_size": 1,
            "downsample_ratio": 1,
        }
        for name, shape in vision_tensor_shapes(config).items():
            header[name] = {"dtype": "BF16", "shape": shape}
        for file in ("tokenizer.json", "tokenizer_config.json", *NATIVE_VISION_FILES):
            asset = path / file
            asset.parent.mkdir(parents=True, exist_ok=True)
            asset.touch()
    (path / "config.json").write_text(json.dumps(config))
    offset = 0
    for metadata in header.values():
        size = prod(metadata["shape"]) * {"BF16": 2, "F16": 2, "F32": 4}.get(metadata["dtype"], 1)
        metadata["data_offsets"] = [offset, offset + size]
        offset += size
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    filename = "model.safetensors"
    (path / filename).write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(offset))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(header, filename)}))
    return path


def test_bf16_checkpoint_allows_fp32_constants_and_frozen_quantized_tables(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "bf16")
    assert validate_bf16_checkpoint(str(path), require_v41=True)
    before = (path / "config.json").read_bytes()
    assert validate_bf16_checkpoint(str(path))
    assert (path / "config.json").read_bytes() == before


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F16"])
def test_removing_quantization_config_without_casting_weights_is_rejected(tmp_path: Path, dtype: str) -> None:
    path = _checkpoint(tmp_path / "not_cast", dtype=dtype)
    with pytest.raises(ValueError, match="has dtype"):
        validate_bf16_checkpoint(str(path))


def test_frozen_engram_tables_must_not_be_upcast(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "wrong_table", frozen_dtype="BF16")
    with pytest.raises(ValueError, match="engram.embed.weight.*has dtype"):
        validate_bf16_checkpoint(str(path))


def test_bf16_checkpoint_requires_indexed_tensor_to_exist_in_shard(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "wrong_index")
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["layers.0.ffn.experts.0.w2.weight"] = "model.safetensors"
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="missing from indexed shard"):
        validate_bf16_checkpoint(str(path))


def test_sglang_launch_adapter_does_not_import_training_extensions() -> None:
    # The training and inference FlashMLA extensions export conflicting native symbols.
    source = """
import sys
from argparse import Namespace
from relax.backends.sglang import model_launch_adapters

for adapter in model_launch_adapters(hook="configure_policy"):
    adapter.configure_policy(Namespace(hf_checkpoint=None), {"model_path": None})

assert not {"sglang.srt.models.deepseek_v4", "relax.models", "megatron.core", "flash_mla"} & sys.modules.keys()
"""
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_rollout_offload_preserves_frozen_engram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.backends.sglang.deepseekv41.launch import configure_policy

    model = str(_checkpoint(tmp_path / "policy"))
    args = SimpleNamespace(hf_checkpoint=model)
    kwargs = {"model_path": model, "enable_memory_saver": True, "enable_weights_cpu_backup": False}
    monkeypatch.setenv("SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", "0")
    with pytest.raises(ValueError, match="preserve frozen Engram"):
        configure_policy(args, kwargs)
    kwargs["enable_weights_cpu_backup"] = True
    configure_policy(args, kwargs)


def test_turbo_policy_checks_frozen_base_after_model_path_override(tmp_path: Path) -> None:
    from relax.backends.sglang.deepseekv41.launch import configure_policy

    actor = _checkpoint(tmp_path / "actor", vision=True)
    alias = tmp_path / "policy"
    alias.symlink_to(actor, target_is_directory=True)
    args = SimpleNamespace(hf_checkpoint=str(actor), train_backend="fsdp_turbo", debug_rollout_only=False)
    configure_policy(args, {"model_path": str(alias)})

    # A separate copy can change after launch even when its contents initially match.
    other = shutil.copytree(actor, tmp_path / "other")
    with pytest.raises(ValueError, match="frozen base"):
        configure_policy(args, {"model_path": str(other)})

    # Changing a frozen weight can leave the file size and modification time unchanged.
    shard = other / "model.safetensors"
    original = shard.stat()
    header, offset = read_safetensors_header(shard)
    with shard.open("r+b") as stream:
        stream.seek(offset + header["vision.patch_embed.proj.weight"]["data_offsets"][0])
        stream.write(struct.pack("<H", 0x3F80))
    os.utime(shard, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert validate_bf16_checkpoint(str(other))
    with pytest.raises(ValueError, match="frozen base"):
        configure_policy(args, {"model_path": str(other)})

    args.debug_rollout_only = True
    configure_policy(args, {"model_path": str(other)})

    # Only the Actor resolves the S3 URI to its local cache.
    args.hf_checkpoint = "s3://bucket/actor"
    args.debug_rollout_only = False
    with pytest.raises(ValueError, match="frozen base"):
        configure_policy(args, {"model_path": str(other)})


def test_cpu_engram_alone_cannot_preserve_offloaded_vision_policy(tmp_path: Path) -> None:
    from relax.backends.sglang.deepseekv41.launch import configure_policy

    model = str(_checkpoint(tmp_path / "text"))
    args = SimpleNamespace(hf_checkpoint=model)
    kwargs = {"model_path": model, "enable_memory_saver": True, "engram_config": {"placement": "cpu"}}
    configure_policy(args, kwargs)

    kwargs["model_path"] = str(_checkpoint(tmp_path / "multimodal", vision=True))
    with pytest.raises(ValueError, match="--sglang-enable-weights-cpu-backup"):
        configure_policy(args, kwargs)
    kwargs["enable_weights_cpu_backup"] = True
    configure_policy(args, kwargs)
