# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Offline HF reconstruction, one original shard at a time."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

from .assets import check_base, frozen


def export(checkpoint: Path, base: Path, output: Path) -> None:
    check_base(checkpoint, base)
    index = base / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"]
    shards = defaultdict(list)
    for key, filename in mapping.items():
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid HF shard name")
        shards[filename].append(key)
    reader = dcp.FileSystemReader(checkpoint)
    metadata = reader.read_metadata().state_dict_metadata
    # Megatron DCP uses global tensor keys, with an optional outer model namespace.
    keys = {}
    for name in mapping:
        if frozen(name):
            continue
        matches = [k for k in ("stage." + name, "model.stage." + name) if k in metadata]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous Hy4 tensor {name}")
        keys[name] = matches[0]
    output.mkdir(parents=True, exist_ok=False)
    for filename, names in shards.items():
        if all(frozen(name) for name in names):
            shutil.copyfile(base / filename, output / filename)
            continue
        with safe_open(base / filename, framework="pt") as src:
            tensors = {}
            for name in names:
                if not frozen(name):
                    info = metadata[keys[name]]
                    if tuple(info.size) != tuple(src.get_slice(name).get_shape()):
                        raise ValueError(f"Incompatible shape for {name}")
                    tensors[keys[name]] = torch.empty(info.size, dtype=info.properties.dtype)
            dcp.load(tensors, storage_reader=reader, no_dist=True)
            result = {n: src.get_tensor(n) if frozen(n) else tensors[keys[n]] for n in names}
            save_file(result, output / filename, metadata={"format": "pt"})
            del result, tensors
    for path in base.iterdir():
        if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model") and path != index:
            if path.name == "chat_template.jinja":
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
    args = parser.parse_args()
    export(args.checkpoint, args.base, args.output)
