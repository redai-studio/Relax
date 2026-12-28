# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bind HF assets excluded from the distributed training checkpoint to its
iteration."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4


MODEL_TYPES = ("hy_v4_flash",)
REQUIRES_BRIDGE_WEIGHT_SYNC = True
SGLANG_LAUNCH_ADAPTER = "relax.backends.sglang.hy_v4_flash"
FLOPS_ESTIMATOR = ("hy_v4_flash", "flops")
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
    path_record = directory / RECORD
    saved = json.loads(path_record.read_text()) if path_record.is_file() else None
    legacy = saved is not None and "schema" not in saved
    stats = []
    for name in files:
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError("Unsafe frozen checkpoint path")
        stat = path.stat()
        if legacy:
            # Existing records have no header digest. Do not silently rebind them.
            stats.append([name, stat.st_size, stat.st_mtime_ns])
            continue
        # Layout identity, independent of the mtime of a staged copy. Avoid
        # streaming hundreds of GiB on each rank at checkpoint time.
        with path.open("rb") as source:
            prefix = source.read(8)
            size = int.from_bytes(prefix, "little")
            if not 0 < size <= min(stat.st_size - 8, 100_000_000):
                raise ValueError(f"Invalid Hy4 shard header: {name}")
            header = source.read(size)
            if len(header) != size:
                raise ValueError(f"Incomplete Hy4 shard header: {name}")
        stats.append([name, stat.st_size, hashlib.sha256(prefix + header).hexdigest()])
    identity = {
        name: hashlib.sha256((base / name).read_bytes()).hexdigest()
        for name in ("config.json", index.name, "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    }
    identity["frozen_shards"] = hashlib.sha256(json.dumps(stats).encode()).hexdigest()
    if not legacy:
        # Older records predate the vision processor fingerprint.
        if saved is not None and saved.get("schema") == "safetensors-header-v2":
            identity["schema"] = "safetensors-header-v2"
        else:
            identity["schema"] = "safetensors-header-v3"
            processor = base / "preprocessor_config.json"
            if processor.is_file():
                identity[processor.name] = hashlib.sha256(processor.read_bytes()).hexdigest()
    if saved is not None:
        if saved != identity:
            raise ValueError("Frozen Hy4 base differs from the training checkpoint")
    elif record:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".{RECORD}.{uuid4().hex}"
        try:
            tmp.write_text(json.dumps(identity, sort_keys=True))
            tmp.replace(path_record)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    else:
        raise ValueError("Missing Hy4 frozen base identity")
