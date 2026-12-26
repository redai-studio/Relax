# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Offline HF reconstruction.

Each CPU process handles one original shard at a time.
"""

import argparse
import json
import multiprocessing
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

from .assets import check_base, frozen


def _resolve_keys(metadata, names):
    aliases = defaultdict(list)
    for key in metadata:
        name = key.removeprefix("model.")
        while name.startswith("module."):
            name = name.removeprefix("module.")
        if name.startswith("stage."):
            aliases[name.removeprefix("stage.")].append(key)
    result = {}
    for name in names:
        if frozen(name):
            continue
        if len(aliases[name]) != 1:
            raise ValueError(f"Missing or ambiguous Hy4 tensor {name}")
        result[name] = aliases[name][0]
    return result


def _write_shard(checkpoint: Path, base: Path, output: Path, filename: str, names: list[str]) -> None:
    if all(frozen(name) for name in names):
        shutil.copyfile(base / filename, output / filename)
        return
    reader = dcp.FileSystemReader(checkpoint)
    metadata = reader.read_metadata().state_dict_metadata
    keys = _resolve_keys(metadata, names)
    with safe_open(base / filename, framework="pt") as src:
        tensors = {}
        for name, key in keys.items():
            info = metadata[key]
            if tuple(info.size) != tuple(src.get_slice(name).get_shape()):
                raise ValueError(f"Incompatible shape for {name}")
            tensors[key] = torch.empty(info.size, dtype=info.properties.dtype)
        dcp.load(tensors, storage_reader=reader, no_dist=True)
        result = {n: src.get_tensor(n) if frozen(n) else tensors[keys[n]] for n in names}
        save_file(result, output / filename, metadata={"format": "pt"})


def _write_shards(checkpoint, base, output, shards, workers):
    if workers == 1:
        for filename, names in shards.items():
            _write_shard(checkpoint, base, output, filename, names)
        return
    # Independent readers avoid shared DCP state. Submit large shards first so
    # the final worker cannot get stuck with most of the MoE weights.
    order = sorted(shards, key=lambda f: (base / f).stat().st_size, reverse=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [
            pool.submit(_write_shard, checkpoint, base, output, filename, shards[filename]) for filename in order
        ]
        try:
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def export(checkpoint: Path, base: Path, output: Path, *, native_template: bool = False, workers: int = 1) -> None:
    if workers < 1:
        raise ValueError("Expected a positive number of CPU export workers")
    check_base(checkpoint, base)
    index = base / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"]
    shards = defaultdict(list)
    for key, filename in mapping.items():
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid HF shard name")
        shards[filename].append(key)
    _resolve_keys(dcp.FileSystemReader(checkpoint).read_metadata().state_dict_metadata, mapping)
    output.mkdir(parents=True, exist_ok=False)
    _write_shards(checkpoint, base, output, shards, min(len(shards), workers))
    for path in base.iterdir():
        if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model") and path != index:
            if path.name == "chat_template.jinja" and not native_template:
                # Keep the native user/assistant separators enabled at inference.
                template = path.read_text().replace(
                    "set no_user_assistant_token = true", "set no_user_assistant_token = false"
                )
                (output / path.name).write_text(template)
            else:
                shutil.copyfile(path, output / path.name)
    # Publish the index last. Partial exports must never look complete.
    shutil.copyfile(index, output / index.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("checkpoint", "base", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument(
        "--native-template", action="store_true", help="Preserve the original template for OpenSearch-VL"
    )
    parser.add_argument("--workers", type=int, help="Concurrent CPU shards (OpenSearch-VL default 4, otherwise 1)")
    args = parser.parse_args()
    workers = args.workers if args.workers is not None else (4 if args.native_template else 1)
    export(args.checkpoint, args.base, args.output, native_template=args.native_template, workers=workers)
