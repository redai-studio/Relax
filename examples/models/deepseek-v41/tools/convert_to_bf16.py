# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from Miles (Apache-2.0):
# https://github.com/radixark/miles/blob/6f52e0b3021484e8d6ad0d43c1074100adc8e4b9/tools/convert_deepseek_v4_1_to_bf16.py

"""Prepare a DeepSeek-V4.1 Flash BF16 HF checkpoint with native vision and
a separate dspark/ draft for full multimodal models.

Process one tensor at a time; raw tensors (including the large Engram tables)
are streamed without loading them into Torch. No Miles or GPU dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from relax.utils.logging_utils import get_logger
from relax.utils.model_assets import load_model_assets


if TYPE_CHECKING:
    import torch

logger = get_logger(__name__)
v41_assets = load_model_assets("deepseekv41")
read_header = v41_assets.read_safetensors_header
COPY_BYTES = 64 * 1024**2
RAW_SUFFIXES = (".engram.embed.weight", ".engram.embed.scale")
VISION_PREFIXES = ("vision.", "aligner.", "image_")
DTYPE_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1}


def convert_config(
    config: dict[str, Any], *, keep_vision: bool = True, decoder_layers: int | None = None
) -> dict[str, Any]:
    if config.get("model_type") != "deepseek_v41" or not config.get("text_config"):
        raise ValueError("Expected an original V4.1 composite checkpoint with text_config.")
    quant = config.get("quantization_config", {})
    if quant.get("scale_fmt") != "ue8m0" or quant.get("expert_dtype") != "fp4":
        raise ValueError("Expected FP8 dense + FP4 experts with UE8M0 scales.")
    if quant.get("weight_block_size") != [32, 32]:
        raise ValueError("Only the V4.1 32x32 FP8 block format is supported.")
    if decoder_layers is not None and (
        not keep_vision or not 1 <= decoder_layers <= config["text_config"]["num_hidden_layers"]
    ):
        raise ValueError("--decoder-layers requires a multimodal conversion and a nonempty prefix within the decoder.")
    if keep_vision:
        if not config.get("vision_config"):
            raise ValueError("Expected vision_config in the original multimodal checkpoint.")
        text = {k: v for k, v in config["text_config"].items() if not k.startswith("dspark_")}
        text.pop("quantization_config", None)
        text["num_nextn_predict_layers"] = 0
        if decoder_layers is not None:
            text["num_hidden_layers"] = decoder_layers
            for field in ("kv_source_layer_ids", "index_source_layer_ids"):
                text[field] = [i for i in text[field] if i < decoder_layers]
            if text["candidate_source_layer_id"] >= decoder_layers:
                text["candidate_source_layer_id"] = -1
            engrams = dict(zip(text["engram_layer_ids"], text["engram_num_embeddings"], strict=True))
            text["engram_layer_ids"] = [i for i in engrams if i < decoder_layers]
            text["engram_num_embeddings"] = [engrams[i] for i in text["engram_layer_ids"]]
        text["compress_ratios"] = text["compress_ratios"][: text["num_hidden_layers"]]
        return {**{k: v for k, v in config.items() if k != "quantization_config"}, "text_config": text}
    text = {k: v for k, v in config["text_config"].items() if k != "model_type" and not k.startswith("dspark_")}
    text.update({k: v for k, v in config.items() if k not in ("text_config", "vision_config", "quantization_config")})
    text.pop("quantization_config", None)
    text["num_nextn_predict_layers"] = 0
    return text


def kept(name: str, *, keep_draft: bool = False) -> bool:
    if name.startswith("mtp."):
        return keep_draft  # Includes the draft's own vision router biases.
    return not name.startswith(VISION_PREFIXES) and not name.endswith(".ffn.gate.bias_vl")


def converted_entry(name: str, entry: dict[str, Any]) -> dict[str, Any]:
    dtype, shape = entry["dtype"], list(entry["shape"])
    if name.endswith(RAW_SUFFIXES):
        allowed = ("F8_E4M3", "U8") if name.endswith(".weight") else ("F8_E8M0", "U8")
        if dtype not in allowed:
            raise ValueError(f"Unexpected frozen Engram dtype: {name}: {dtype}")
    elif dtype in ("F8_E4M3", "I8"):
        if not name.endswith(".weight") or len(shape) != 2:
            raise ValueError(f"Unsupported quantized tensor: {name}: {entry}")
        if dtype == "I8":
            if ".ffn.experts." not in name:
                raise ValueError(f"Packed FP4 is only supported for routed experts: {name}")
            shape[1] *= 2
        dtype = "BF16"
    elif dtype not in ("BF16", "F32"):
        raise ValueError(f"Unexpected dtype: {name}: {dtype}")
    return {"dtype": dtype, "shape": shape}


def plan_conversion(
    src: Path, *, keep_vision: bool = True, decoder_layers: int | None = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Inspect all headers, scales and indexed tensors before writing
    anything."""
    original = json.loads((src / "config.json").read_text())
    config = convert_config(original, keep_vision=keep_vision, decoder_layers=decoder_layers)
    text = original["text_config"]
    # The draft consumes hidden states from specific layers of the full target.
    target_layers = text.get("dspark_target_layer_ids")
    keep_draft = keep_vision and decoder_layers in (None, text["num_hidden_layers"]) and bool(target_layers)
    visual = v41_assets.vision_tensor_shapes(config) if keep_vision else {}
    if keep_vision:
        v41_assets.validate_vision_files(src)
    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards, output, all_entries = {}, {}, {}
    for filename in sorted(set(weight_map.values())):
        if Path(filename).name != filename:
            raise ValueError(f"Expected a shard filename, got {filename!r}")
        header, start = read_header(src / filename)
        file_size = (src / filename).stat().st_size
        shards[filename] = (header, start)
        for name, entry in header.items():
            if name in all_entries or weight_map.get(name) != filename:
                raise ValueError(f"Duplicate or incorrectly indexed source tensor: {name}")
            begin, end = entry["data_offsets"]
            size = math.prod(entry["shape"]) * DTYPE_BYTES.get(entry["dtype"], 0)
            if begin < 0 or end - begin != size or start + end > file_size:
                raise ValueError(f"Invalid tensor offsets: {name}")
            all_entries[name] = entry
    if all_entries.keys() != weight_map.keys():
        raise ValueError("Source index and shard tensors differ.")
    for name, entry in all_entries.items():
        if decoder_layers is not None and name.startswith("layers."):
            _, layer, _ = name.split(".", 2)
            if int(layer) >= decoder_layers:
                continue
        if name in visual:
            v41_assets.validate_vision_entry(name, entry, visual[name])
        elif keep_vision and name.startswith(VISION_PREFIXES):
            raise ValueError(f"Unrecognized native vision tensor: {name}")
        elif not kept(name, keep_draft=keep_draft):
            continue
        if name.endswith(".scale") and not name.endswith(RAW_SUFFIXES):
            weight = all_entries.get(name.removesuffix("scale") + "weight", {})
            if weight.get("dtype") not in ("F8_E4M3", "I8"):
                raise ValueError(f"Orphan scale: {name}")
            continue
        converted = converted_entry(name, entry)
        if entry["dtype"] in ("F8_E4M3", "I8") and not name.endswith(RAW_SUFFIXES):
            scale = all_entries.get(name.removesuffix("weight") + "scale", {})
            rows, cols = entry["shape"]
            expected = [math.ceil(rows / 32), math.ceil(cols / 32)]
            if entry["dtype"] == "I8":
                expected = [rows, cols * 2 // 32]
                if cols * 2 % 32:
                    raise ValueError(f"Invalid FP4 block width: {name}")
            if scale.get("dtype") not in ("F8_E8M0", "U8") or scale.get("shape") != expected:
                raise ValueError(f"Missing or incompatible scale: {name}: {scale}")
        filename = weight_map[name]
        output.setdefault(f"dspark/{filename}" if name.startswith("mtp.") else filename, {})[name] = converted
    names = {name for entries in output.values() for name in entries}
    if keep_draft:
        stages = len(text["dspark_target_layer_ids"])
        if {name.split(".")[1] for name in names if name.startswith("mtp.")} != {str(i) for i in range(stages)}:
            raise ValueError("Missing or unexpected DSpark draft stages.")
        if text.get("dspark_markov_rank") and not all(
            f"mtp.{stages - 1}.markov_head.{part}.weight" in names for part in ("embed", "head")
        ):
            raise ValueError("Missing DSpark Markov head weights.")
    if missing := visual.keys() - names:
        raise ValueError(f"Missing native vision tensors: {sorted(missing)[:5]}")
    text = config.get("text_config", config)
    required = {"embed.weight", "head.weight", "norm.weight"}
    for layer in range(text["num_hidden_layers"]):
        required.update(
            f"layers.{layer}.ffn.experts.{e}.w{i}.weight" for e in range(text["n_routed_experts"]) for i in (1, 2, 3)
        )
        required.update(f"layers.{layer}.attn.{proj}.weight" for proj in ("wq_a", "wkv", "wo_a", "wo_b"))
        required.add(f"layers.{layer}.ffn.gate.weight")
    for layer in text["engram_layer_ids"]:
        required.update(f"layers.{layer}.engram.{suffix}" for suffix in ("embed.weight", "embed.scale", "wkv.weight"))
    if missing := required - names:
        raise ValueError(f"Source is missing required text weights: {sorted(missing)[:5]}")
    return config, shards, output


def read_tensor(path: Path, entry: dict[str, Any], start: int, device: str) -> torch.Tensor:
    import torch

    begin, end = entry["data_offsets"]
    with path.open("rb") as source:
        source.seek(start + begin)
        data = bytearray(source.read(end - begin))
    if len(data) != end - begin:
        raise ValueError(f"Truncated tensor in {path}")
    dtype = torch.float8_e4m3fn if entry["dtype"] == "F8_E4M3" else torch.uint8
    return torch.frombuffer(data, dtype=dtype).reshape(entry["shape"]).to(device)


def dequantize(weight: torch.Tensor, scale: torch.Tensor, *, fp4: bool) -> torch.Tensor:
    import torch

    # E8M0 byte 255 encodes NaN; refuse corrupt weights instead of writing infinities.
    if (scale == 255).any():
        raise ValueError("Encountered a NaN E8M0 scale.")
    scales = torch.exp2(scale.float() - 127.0)
    if fp4:
        values = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=weight.device,
            dtype=torch.float32,
        )
        unpacked = torch.stack((values[(weight & 15).long()], values[(weight >> 4).long()]), dim=-1)
        return (unpacked.reshape(weight.shape[0], -1) * scales.repeat_interleave(32, dim=1)).to(torch.bfloat16)
    rows, cols = weight.shape
    scales = scales.repeat_interleave(32, dim=0)[:rows].repeat_interleave(32, dim=1)[:, :cols]
    return (weight.float() * scales).to(torch.bfloat16)


def copy_bytes(source: Path, offset: int, size: int, target: BinaryIO) -> None:
    with source.open("rb") as stream:
        stream.seek(offset)
        while size:
            chunk = stream.read(min(size, COPY_BYTES))
            if not chunk:
                raise ValueError(f"Truncated tensor in {source}")
            target.write(chunk)
            size -= len(chunk)


def output_header(entries: dict[str, Any]) -> tuple[dict[str, Any], int]:
    header, offset = {}, 0
    for name, entry in entries.items():
        size = math.prod(entry["shape"]) * DTYPE_BYTES[entry["dtype"]]
        header[name] = {**entry, "data_offsets": [offset, offset + size]}
        offset += size
    return header, offset


def write_json(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def convert_shard(
    src: Path,
    dst: Path,
    filename: str,
    shards: dict[str, Any],
    entries: dict[str, Any],
    source_map: dict[str, str],
    device: str,
) -> None:
    import torch

    header, _ = output_header(entries)
    blob = json.dumps({"__metadata__": {"format": "pt"}, **header}, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    pending = dst / (filename + ".tmp")
    source_header, start = shards[filename]
    with pending.open("wb") as target:
        target.write(struct.pack("<Q", len(blob)))
        target.write(blob)
        for name in entries:
            entry = source_header[name]
            if entry["dtype"] not in ("F8_E4M3", "I8") or name.endswith(RAW_SUFFIXES):
                begin, end = entry["data_offsets"]
                copy_bytes(src / filename, start + begin, end - begin, target)
                continue
            scale_name = name.removesuffix("weight") + "scale"
            scale_file = source_map[scale_name]
            scale_header, scale_start = shards[scale_file]
            weight = read_tensor(src / filename, entry, start, device)
            scale = read_tensor(src / scale_file, scale_header[scale_name], scale_start, device)
            tensor = dequantize(weight, scale, fp4=entry["dtype"] == "I8").cpu().contiguous()
            target.write(memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
            del weight, scale, tensor
    pending.replace(dst / filename)


def _write_weights(
    src: Path, dst: Path, shards: dict[str, Any], output: dict[str, Any], device: str
) -> dict[str, int]:
    source_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    for filename, entries in output.items():
        path = dst / filename
        if path.exists():
            actual, start = read_header(path)
            expected, size = output_header(entries)
            if actual != expected or path.stat().st_size != start + size:
                raise ValueError(f"Existing shard is incomplete or incompatible: {path}")
            logger.info("Resume: keeping %s", filename)
            continue
        logger.info("Converting %s", filename)
        convert_shard(src, dst, filename, shards, entries, source_map, device)
    if {path.name for path in dst.glob("*.safetensors")} != output.keys():
        raise ValueError("Unexpected output shards; use a clean destination.")
    size = sum(output_header(entries)[1] for entries in output.values())
    weights = {name: filename for filename, entries in output.items() for name in entries}
    write_json(dst / "model.safetensors.index.json", {"metadata": {"total_size": size}, "weight_map": weights})
    return {"tensors": len(weights), "total_size": size}


def _write_draft(src: Path, dst: Path, shards: dict[str, Any], draft: dict[str, Any], device: str) -> dict[str, int]:
    dst.mkdir(exist_ok=True)
    stats = _write_weights(src, dst, shards, draft, device)
    for path in src.glob("tokenizer*"):
        if path.is_file():
            shutil.copy2(path, dst / path.name)
    # SGLang discovers dspark/ via config.json. Publish it after all draft weights are available.
    config = json.loads((src / "config.json").read_text())
    config.pop("quantization_config", None)
    config["text_config"].pop("quantization_config", None)
    write_json(dst / "config.json", config)
    return stats


def convert(
    src: Path,
    dst: Path,
    *,
    device: str = "cpu",
    resume: bool = False,
    check_only: bool = False,
    keep_vision: bool = True,
    decoder_layers: int | None = None,
) -> None:
    src, dst = src.resolve(), dst.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("Source and destination must be separate directories, not nested.")
    config, shards, output = plan_conversion(src, keep_vision=keep_vision, decoder_layers=decoder_layers)
    total_size = sum(output_header(entries)[1] for entries in output.values())
    logger.info(
        "Planned %d tensors in %d shards, %.2f GB", sum(map(len, output.values())), len(output), total_size / 1e9
    )
    if keep_vision:
        dtypes = Counter(entry["dtype"] for shard in output.values() for entry in shard.values())
        logger.info(
            "Native frozen vision tensors including router biases: %d; planned dtypes: %s",
            len(v41_assets.vision_tensor_shapes(config)),
            dict(dtypes),
        )
    if check_only:
        return
    identity = {"source": str(src), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for filename in ("config.json", "model.safetensors.index.json"):
        identity[filename + "_sha256"] = hashlib.sha256((src / filename).read_bytes()).hexdigest()
    assets = [
        path.relative_to(src)
        for pattern in (
            "tokenizer*",
            "chat_template*",
            "generation_config.json",
            "special_tokens_map.json",
            "LICENSE*",
        )
        for path in src.glob(pattern)
        if path.is_file()
    ]
    if keep_vision:
        assets.extend(map(Path, v41_assets.NATIVE_VISION_FILES))
        identity["mode"] = "frozen_vision"
        identity["decoder_layers"] = decoder_layers
        identity["assets_sha256"] = {str(p): hashlib.sha256((src / p).read_bytes()).hexdigest() for p in assets}
        # HF --local-dir writes revision and content etag into the first two metadata lines.
        # Also detect replacement of a shard in a manually prepared source directory.
        source_shards = {}
        for filename in shards:
            shard = (src / filename).stat()
            meta = src / ".cache/huggingface/download" / (filename + ".metadata")
            source_shards[filename] = [
                shard.st_size,
                shard.st_mtime_ns,
                meta.read_text().splitlines()[:2] if meta.is_file() else None,
            ]
        identity["source_shards"] = source_shards
    marker = dst / "conversion.json"
    if dst.exists() and any(dst.iterdir()):
        if not resume or not marker.is_file() or json.loads(marker.read_text()).get("source_identity") != identity:
            raise ValueError("Destination is nonempty; --resume requires this converter's matching conversion.json.")
    dst.mkdir(parents=True, exist_ok=True)
    record = {"source_identity": identity, "complete": False}
    write_json(marker, record)
    draft = {Path(k).name: v for k, v in output.items() if k.startswith("dspark/")}
    target = {k: v for k, v in output.items() if not k.startswith("dspark/")}
    record.update(_write_weights(src, dst, shards, target, device))
    for asset in assets:
        (dst / asset).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / asset, dst / asset)
    write_json(dst / "config.json", config)
    if draft:
        record["dspark"] = _write_draft(src, dst / "dspark", shards, draft, device)
    record["complete"] = True
    write_json(marker, record)
    logger.info("Complete: %s", dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--resume", action="store_true", help="Resume this tool's output with matching source metadata."
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Check source headers and estimate output bytes; no writes."
    )
    parser.add_argument(
        "--keep-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep native vision weights, image router biases, renderer and processor (default: enabled).",
    )
    parser.add_argument(
        "--decoder-layers",
        type=int,
        help="Keep this contiguous decoder prefix for a smaller multimodal test model. Retain original layer IDs, expert counts and frozen tables.",
    )
    args = parser.parse_args()
    convert(
        args.model_dir,
        args.save_dir,
        device=args.device,
        resume=args.resume,
        check_only=args.check_only,
        keep_vision=args.keep_vision,
        decoder_layers=args.decoder_layers,
    )


if __name__ == "__main__":
    main()
