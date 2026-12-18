# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bind HF assets excluded from the distributed training checkpoint to its
iteration."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4


MODEL_TYPES = ("hy_v4_flash",)
DATA_ADAPTER_MODULE = "relax.models.hy_v4_flash.images"
RECORD = "hy4_frozen_base.json"
CHECKPOINT_BASE_REQUIREMENTS = {RECORD: "the original Hy4-flash-base checkpoint"}


def frozen(name: str) -> bool:
    return name.startswith("vit.") or name.endswith(
        (".engram_layer.lookup_table", ".engram_layer.multi_head_embedding.embedding.weight")
    )


def check_base(directory: Path, base: Path, *, record: bool = False) -> None:
    index = base / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"]
    files = sorted({value for key, value in mapping.items() if frozen(key)})
    stats = []
    for name in files:
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError("Unsafe frozen checkpoint path")
        stat = path.stat()
        stats.append([name, stat.st_size, stat.st_mtime_ns])
    identity = {
        name: hashlib.sha256((base / name).read_bytes()).hexdigest()
        for name in ("config.json", index.name, "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    }
    identity["frozen_shards"] = hashlib.sha256(json.dumps(stats).encode()).hexdigest()
    path = directory / RECORD
    if path.is_file():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Frozen Hy4 base differs from the training checkpoint")
    elif record:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".{RECORD}.{uuid4().hex}"
        tmp.write_text(json.dumps(identity, sort_keys=True))
        tmp.replace(path)
    else:
        raise ValueError("Missing Hy4 frozen base identity")
