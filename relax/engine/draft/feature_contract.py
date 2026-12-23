# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Identity contract for EAGLE-3 target features.

The draft trainer only accepts features generated from the exact target
checkpoint, capture layers and dtype recorded here. Any mismatch fails closed
because features produced by different weights silently corrupt the draft.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FEATURE_SCHEMA_VERSION = 1
SUPPORTED_FEATURE_DTYPES = ("float32", "float16")


def hash_target_checkpoint(checkpoint_dir: str | Path) -> str:
    """Hash a target checkpoint identity cheaply.

    The digest covers ``config.json`` and each weight shard's safetensors
    header (dtype/shape/offset metadata) plus file size. It intentionally does
    not read tensor payloads so hashing a 10TB checkpoint stays fast while any
    re-shard or config change still changes the identity.
    """

    root = Path(checkpoint_dir)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Target checkpoint is missing config.json: {root}")
    weight_files = sorted(root.glob("*.safetensors"))
    if not weight_files:
        weight_files = sorted(path for path in root.iterdir() if path.suffix in {".safetensors", ".bin"})
    if not weight_files:
        raise FileNotFoundError(f"Target checkpoint has no weight files: {root}")
    digest = hashlib.sha256()
    digest.update(b"config.json\0")
    digest.update(config_path.read_bytes())
    for path in weight_files:
        digest.update(b"\0file\0")
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0size\0")
        digest.update(str(path.stat().st_size).encode("ascii"))
        if path.suffix == ".safetensors":
            with path.open("rb") as stream:
                header_length = int.from_bytes(stream.read(8), "little")
                if 0 < header_length <= 100 * 1024 * 1024:
                    digest.update(stream.read(header_length))
    return digest.hexdigest()


@dataclass(frozen=True)
class FeatureContract:
    """Feature identity recorded alongside cached EAGLE-3 target features."""

    target_checkpoint_hash: str
    target_layer_ids: tuple[int, ...]
    target_hidden_size: int
    num_aux_hidden_states: int
    dtype: str
    teacher_hidden_normed: bool = True
    tokenizer_name: str | None = None
    sglang_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target_checkpoint_hash, str) or not self.target_checkpoint_hash:
            raise ValueError("target_checkpoint_hash must be a non-empty string")
        layer_ids = tuple(int(layer_id) for layer_id in self.target_layer_ids)
        if not layer_ids:
            raise ValueError("target_layer_ids must contain at least one layer")
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError(f"target_layer_ids must be unique, got {layer_ids!r}")
        if any(layer_id < 0 for layer_id in layer_ids):
            raise ValueError(f"target_layer_ids must be non-negative, got {layer_ids!r}")
        if self.num_aux_hidden_states != len(layer_ids):
            raise ValueError(
                f"num_aux_hidden_states={self.num_aux_hidden_states} does not match "
                f"len(target_layer_ids)={len(layer_ids)}"
            )
        if self.target_hidden_size <= 0:
            raise ValueError(f"target_hidden_size must be positive, got {self.target_hidden_size}")
        if self.dtype not in SUPPORTED_FEATURE_DTYPES:
            raise ValueError(
                f"Unsupported feature dtype={self.dtype!r}; expected one of {list(SUPPORTED_FEATURE_DTYPES)}"
            )
        if not self.teacher_hidden_normed:
            raise NotImplementedError(
                "Feature fixtures must store LM-head-ready teacher hidden states (teacher_hidden_normed=true)"
            )
        object.__setattr__(self, "target_layer_ids", layer_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_checkpoint_hash": self.target_checkpoint_hash,
            "target_layer_ids": list(self.target_layer_ids),
            "target_hidden_size": self.target_hidden_size,
            "num_aux_hidden_states": self.num_aux_hidden_states,
            "dtype": self.dtype,
            "teacher_hidden_normed": self.teacher_hidden_normed,
            "tokenizer_name": self.tokenizer_name,
            "sglang_version": self.sglang_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureContract:
        if not isinstance(data, dict):
            raise ValueError(f"Feature contract must be a mapping, got {type(data).__name__}")
        required = (
            "target_checkpoint_hash",
            "target_layer_ids",
            "target_hidden_size",
            "num_aux_hidden_states",
            "dtype",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Feature contract is missing fields: {missing}")
        return cls(
            target_checkpoint_hash=str(data["target_checkpoint_hash"]),
            target_layer_ids=tuple(int(layer_id) for layer_id in data["target_layer_ids"]),
            target_hidden_size=int(data["target_hidden_size"]),
            num_aux_hidden_states=int(data["num_aux_hidden_states"]),
            dtype=str(data["dtype"]),
            teacher_hidden_normed=bool(data.get("teacher_hidden_normed", True)),
            tokenizer_name=data.get("tokenizer_name"),
            sglang_version=data.get("sglang_version"),
        )

    def identity(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def assert_compatible(self, other: FeatureContract) -> None:
        mismatches: list[str] = []
        for field in (
            "target_checkpoint_hash",
            "target_layer_ids",
            "target_hidden_size",
            "num_aux_hidden_states",
            "dtype",
            "teacher_hidden_normed",
        ):
            actual = getattr(self, field)
            expected = getattr(other, field)
            if actual != expected:
                mismatches.append(f"{field}: feature={actual!r} expected={expected!r}")
        if mismatches:
            raise ValueError("Incompatible EAGLE-3 feature contract: " + "; ".join(mismatches))
