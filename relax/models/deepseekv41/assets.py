# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native DeepSeek V4.1 asset and image input schemas, independent of the model
runtime."""

import hashlib
import json
import struct
import uuid
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import Any


MODEL_TYPES = ("deepseek_v41", "deepseek_v41_text")
DATA_ADAPTER_MODULE = "relax.models.deepseekv41.sft"
TRAINING_CONFIG_MODULE = "relax.models.deepseekv41.configuration"
SGLANG_LAUNCH_ADAPTER = "relax.backends.sglang.deepseekv41.launch"
FLOPS_ESTIMATOR = ("deepseekv41", "flops")
CHECKPOINT_EXPORTER = ("deepseekv41", "checkpoint_export")
CHECKPOINT_FALLBACK_GROUPS = ("engram",)
NATIVE_VISION_FILES = ("encoding/encoding.py", "inference/image_processor.py", "inference/vision.py")


V41_REPLICATED_LAYER_WEIGHTS = {
    "input_layernorm.weight": "attn_norm.weight",
    "pre_mlp_layernorm.weight": "ffn_norm.weight",
    "self_attention.linear_q_down_proj.weight": "attn.wq_a.weight",
    "self_attention.q_layernorm.weight": "attn.q_norm.weight",
    "self_attention.linear_kv_proj.weight": "attn.wkv.weight",
    "self_attention.kv_layernorm.weight": "attn.kv_norm.weight",
    "self_attention.core_attention.compressor.linear_wkv.weight": "attn.compressor.wkv.weight",
    "self_attention.core_attention.compressor.linear_wgate.weight": "attn.compressor.wgate.weight",
    "self_attention.core_attention.compressor.norm.weight": "attn.compressor.norm.weight",
    "self_attention.core_attention.indexer.linear_wq_b.weight": "attn.indexer.wq_b.weight",
    "self_attention.core_attention.indexer.linear_weights_proj.weight": "attn.indexer.weights_proj.weight",
    "self_attention.core_attention.indexer.linear_wk.weight": "attn.indexer.wk.weight",
    "self_attention.core_attention.indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "mlp.router.weight": "ffn.gate.weight",
    "mlp.router.expert_bias": "ffn.gate.bias",
    "v41_engram.linear_wkv.weight": "engram.wkv.weight",
    "v41_engram.q_weight": "engram.q_weight",
    "v41_engram.k_weight": "engram.k_weight",
}


def _header_bytes(path: Path) -> bytes:
    with path.open("rb", buffering=0) as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors header: {path}")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= min(path.stat().st_size - 8, 100 * 1024**2):
            raise ValueError(f"Invalid safetensors header size: {path}")
        raw = source.read(size)
        if len(raw) != size:
            raise ValueError(f"Incomplete safetensors header: {path}")
        return raw


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Return tensor records and the byte offset of shard data without loading
    weights."""
    raw = _header_bytes(path)
    header = json.loads(raw)
    header.pop("__metadata__", None)
    return header, len(raw) + 8


def vision_tensor_shapes(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    """Return the native tower, aligner, image marker and language router
    tensor shapes."""
    vision = config["vision_config"]
    text = config["text_config"]
    hidden, intermediate = vision["hidden_size"], vision["intermediate_size"]
    language = text["hidden_size"]
    if not isinstance(config.get("image_token_id"), int) or not 0 <= config["image_token_id"] < text["vocab_size"]:
        raise ValueError("DeepSeek V4.1 requires an image token in the text vocabulary.")
    if vision["num_hidden_layers"] < 1 or hidden <= 0 or language <= 0:
        raise ValueError("Invalid DeepSeek V4.1 vision dimensions.")
    shapes = {
        "vision.patch_embed.proj.weight": (hidden, 3 * vision["patch_size"] ** 2),
        "vision.patch_embed.proj.bias": (hidden,),
        "vision.norm.weight": (hidden,),
        "aligner.w1.weight": (language, hidden * vision["downsample_ratio"] ** 2),
        "aligner.w1.bias": (language,),
        "aligner.w2.weight": (language, language),
        "aligner.w2.bias": (language,),
        "image_start": (language,),
        "image_end": (language,),
        "image_newline": (language,),
    }
    block = {
        "norm1.weight": (hidden,),
        "attn.wqkv.weight": (3 * hidden, hidden),
        "attn.wqkv.bias": (3 * hidden,),
        "attn.wo.weight": (hidden, hidden),
        "attn.wo.bias": (hidden,),
        "norm2.weight": (hidden,),
        "mlp.w1.weight": (2 * intermediate, hidden),
        "mlp.w2.weight": (hidden, intermediate),
    }
    for i in range(vision["num_hidden_layers"]):
        shapes.update({f"vision.blocks.{i}.{name}": shape for name, shape in block.items()})
    for i in range(text["num_hidden_layers"]):
        shapes[f"layers.{i}.ffn.gate.bias_vl"] = (text["n_routed_experts"],)
    return shapes


def validate_vision_files(root: Path) -> None:
    for asset in ("tokenizer.json", "tokenizer_config.json", *NATIVE_VISION_FILES):
        if not (root / asset).is_file():
            raise ValueError(f"Missing required multimodal checkpoint asset: {asset}")


def validate_vision_entry(name: str, entry: dict[str, Any], shape: tuple[int, ...]) -> None:
    if tuple(entry["shape"]) != shape or entry["dtype"] not in ("BF16", "F32"):
        raise ValueError(f"Incompatible native vision tensor {name}: {entry}")


FROZEN_BASE_RECORD = "v41-frozen-base.json"
CHECKPOINT_BASE_REQUIREMENTS = {FROZEN_BASE_RECORD: "the original composite DeepSeek V4.1 BF16 base"}


def _base_record(root: Path, field: str, fingerprints: list) -> dict[str, Any]:
    files = [
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        *NATIVE_VISION_FILES,
    ]
    for name in ("chat_template.jinja", "conversion.json"):
        if (root / name).is_file():
            files.append(name)
    return {
        "files_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files},
        field: hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest(),
    }


class IndexedSafetensors(ExitStack):
    """Open each indexed CPU shard once and close all handles together."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards: dict[str, Any] = {}

    def shard_path(self, filename: str) -> Path:
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename {filename}")
        return self.root / filename

    def tensor(self, name: str) -> Any:
        from safetensors import safe_open

        filename = self.files[name]
        if filename not in self.shards:
            path = self.shard_path(filename)
            self.shards[filename] = self.enter_context(safe_open(path, framework="pt", device="cpu"))
        return self.shards[filename].get_slice(name)


def snapshot_engram_base(root: Path) -> dict[str, Any]:
    """Bind Turbo to the weights left on the policy engine across syncs."""
    import torch
    from safetensors import safe_open

    validate_vision_files(root)
    index = IndexedSafetensors(root)
    shards: dict[str, list[str]] = {}
    for key, shard in index.files.items():
        if key.endswith((".engram.embed.weight", ".engram.embed.scale")):
            # The VP owners hash their Engram rows and scales while loading them.
            shards.setdefault(shard, [])
        elif key.startswith(("vision.", "aligner.", "image_")) or ".ffn.gate." in key or ".attn.indexer." in key:
            shards.setdefault(shard, []).append(key)
    fingerprints = []
    weights = hashlib.sha256()
    for name in sorted(shards):
        path = index.shard_path(name)
        fingerprints.append((name, path.stat().st_size, hashlib.sha256(_header_bytes(path)).hexdigest()))
        if shards[name]:
            with safe_open(path, framework="pt", device="cpu") as source:
                for key in sorted(shards[name]):
                    weights.update(source.get_tensor(key).reshape(-1).view(torch.uint8).numpy())
    result = _base_record(root, "frozen_headers_sha256", fingerprints)
    result["frozen_weights_sha256"] = weights.hexdigest()
    return result


# Keep digest boundaries independent of VP rank ownership and aligned to both supported scale grids.
ENGRAM_BLOCK_ROWS = 16384


def engram_blocks(weight: Any, scale: Any, start: int, stop: int) -> Iterator[tuple[int, Any, Any, bytes]]:
    """Yield the original CPU slices and their digest together, before dequantization."""
    import torch

    rows = weight.get_shape()[0]
    stride = rows // scale.get_shape()[0] if scale is not None else 1
    if stride not in (1, 32) or (scale is not None and stride * scale.get_shape()[0] != rows):
        raise ValueError("Invalid Engram scale grid")
    for begin in range(start // ENGRAM_BLOCK_ROWS * ENGRAM_BLOCK_ROWS, stop, ENGRAM_BLOCK_ROWS):
        end = min(begin + ENGRAM_BLOCK_ROWS, rows)
        values = weight[begin:end]
        digest = hashlib.sha256(values.view(torch.uint8).numpy())
        factors = None
        if scale is not None:
            factors = scale[begin // stride : end // stride]
            digest.update(factors.view(torch.uint8).numpy())
        yield begin, values, factors, digest.digest()


def engram_digest(parts: Iterable[dict[tuple[str, int], bytes]]) -> str:
    """Merge duplicate VP replicas and partially overlapping boundary blocks in logical row order."""
    merged = {}
    for blocks in parts:
        for key, value in blocks.items():
            if merged.setdefault(key, value) != value:
                raise ValueError(f"Frozen vision/Engram base differs across replicas for {key}")
    if not merged:
        raise ValueError("Missing frozen Engram blocks")
    digest = hashlib.sha256()
    for (name, begin), value in sorted(merged.items()):
        digest.update(f"{name}:{begin}:".encode())
        digest.update(value)
    return digest.hexdigest()


def read_engram_digest(root: Path) -> str:
    """Offline export or direct DCP calls without an in-memory snapshot only need the frozen tables."""
    blocks = {}
    with IndexedSafetensors(root) as reader:
        for name in reader.files:
            if not name.endswith(".engram.embed.weight"):
                continue
            weight = reader.tensor(name)
            scale = None
            if weight.get_dtype() not in ("BF16", "F32"):
                scale = reader.tensor(name.removesuffix(".weight") + ".scale")
            for begin, _, _, digest in engram_blocks(weight, scale, 0, weight.get_shape()[0]):
                blocks[name, begin] = digest
    return engram_digest([blocks])


def _shard_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_frozen_base(root: Path, *, content: bool = False) -> dict[str, Any]:
    """Reproduce Megatron shard stats or an older Turbo full-content record."""
    validate_vision_files(root)
    index = root / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    if content:
        # Only older Turbo records require reading the weight payload on restore.
        from concurrent.futures import ThreadPoolExecutor

        if any(Path(name).name != name for name in shards):
            raise ValueError("Unexpected shard path in DeepSeek V4.1 index")
        with ThreadPoolExecutor(max_workers=8) as pool:
            fingerprints = list(zip(shards, pool.map(_shard_digest, (root / name for name in shards)), strict=True))
        field = "shard_content_sha256"
    else:
        fingerprints = []
        for name in shards:
            stat = (root / name).stat()
            fingerprints.append((name, stat.st_size, stat.st_mtime_ns))
        field = "shard_stats_sha256"
    return _base_record(root, field, fingerprints)


@lru_cache(maxsize=4)
def frozen_base_identity(root: Path) -> dict[str, Any]:
    """Cache immutable mounted bases across repeated checkpoint operations."""
    return snapshot_frozen_base(root)


def check_frozen_base(
    directory: Path, base: Path | dict[str, Any], *, record: bool = False, legacy_root: Path | None = None
) -> None:
    """Check a mounted base or the snapshot captured by Turbo during initialization."""
    path = directory / FROZEN_BASE_RECORD
    saved = None
    if path.is_file():
        saved = json.loads(path.read_text())
        if not isinstance(saved, dict):
            raise ValueError(f"Invalid training base identity in {path}")
    if legacy_root is not None and saved is not None and "frozen_headers_sha256" not in saved:
        # The cached layout cannot verify a legacy stats or full-content record.
        expected = snapshot_frozen_base(legacy_root, content="shard_content_sha256" in saved)
    elif isinstance(base, dict):
        expected = base
    elif saved is not None and "frozen_headers_sha256" in saved:
        expected = snapshot_engram_base(base)
        expected["engram_sha256"] = read_engram_digest(base)
    elif saved is not None and "shard_content_sha256" in saved:
        expected = snapshot_frozen_base(base, content=True)
    else:
        expected = frozen_base_identity(base.resolve())
    if saved is not None:
        if saved != expected:
            raise ValueError(f"Frozen vision/Engram base differs from the training record in {path}")
        return
    if not record:
        raise ValueError(f"Missing training base identity in {path}")
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / f".{FROZEN_BASE_RECORD}.{uuid.uuid4().hex}.tmp"
    try:
        with pending.open("x") as stream:
            json.dump(expected, stream)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
