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
_PAYLOAD_SAMPLE_BYTES = 32
_RAW_PAYLOAD_SAMPLE_BYTES = 4096


def _hash_payload_samples(
    digest: Any,
    stream: Any,
    file_size: int,
    *,
    payload_start: int,
    tensor_name: str,
    data_start: int,
    data_end: int,
) -> None:
    absolute_start = payload_start + data_start
    absolute_end = min(payload_start + data_end, file_size)
    length = absolute_end - absolute_start
    if length <= 0:
        return
    digest.update(b"\0tensor\0")
    digest.update(tensor_name.encode("utf-8"))
    digest.update(b"\0offsets\0")
    digest.update(f"{data_start}:{data_end}".encode("ascii"))
    sample_length = min(_PAYLOAD_SAMPLE_BYTES, length)
    positions = {0}
    if length > sample_length:
        positions.add((length - sample_length) // 2)
        positions.add(length - sample_length)
    for position in sorted(positions):
        stream.seek(absolute_start + position)
        digest.update(stream.read(sample_length))


def _hash_raw_samples(digest: Any, stream: Any, file_size: int) -> None:
    sample_length = min(_RAW_PAYLOAD_SAMPLE_BYTES, file_size)
    if sample_length <= 0:
        return
    positions = {0, max(0, (file_size - sample_length) // 2), max(0, file_size - sample_length)}
    for position in sorted(positions):
        stream.seek(position)
        digest.update(stream.read(sample_length))


def hash_target_checkpoint(checkpoint_dir: str | Path) -> str:
    """Hash a target checkpoint identity.

    The digest covers ``config.json``, each weight shard's safetensors header
    (dtype/shape/offset metadata), file size, and sampled payload bytes from
    every tensor (first/middle/last windows). Sampling keeps hashing a huge
    checkpoint cheap while distinguishing same-shape fine-tuned or RL
    checkpoints whose headers are identical.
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
        file_size = path.stat().st_size
        digest.update(b"\0file\0")
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0size\0")
        digest.update(str(file_size).encode("ascii"))
        if path.suffix == ".safetensors":
            with path.open("rb") as stream:
                header_length_bytes = stream.read(8)
                header_length = int.from_bytes(header_length_bytes, "little") if len(header_length_bytes) == 8 else 0
                if 0 < header_length <= 100 * 1024 * 1024 and 8 + header_length <= file_size:
                    header_bytes = stream.read(header_length)
                    digest.update(header_bytes)
                    try:
                        header = json.loads(header_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        header = None
                    if isinstance(header, dict):
                        payload_start = 8 + header_length
                        for name in sorted(header):
                            info = header[name]
                            if not isinstance(info, dict):
                                continue
                            offsets = info.get("data_offsets")
                            if not isinstance(offsets, list) or len(offsets) != 2:
                                continue
                            try:
                                data_start, data_end = int(offsets[0]), int(offsets[1])
                            except (TypeError, ValueError):
                                continue
                            if data_start < 0 or data_end < data_start:
                                continue
                            _hash_payload_samples(
                                digest,
                                stream,
                                file_size,
                                payload_start=payload_start,
                                tensor_name=name,
                                data_start=data_start,
                                data_end=data_end,
                            )
                    else:
                        _hash_raw_samples(digest, stream, file_size)
                else:
                    _hash_raw_samples(digest, stream, file_size)
        else:
            with path.open("rb") as stream:
                _hash_raw_samples(digest, stream, file_size)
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
        if any(second <= first for first, second in zip(layer_ids, layer_ids[1:], strict=False)):
            raise ValueError(f"target_layer_ids must be strictly increasing, got {layer_ids!r}")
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
        if not isinstance(self.teacher_hidden_normed, bool):
            raise ValueError(f"teacher_hidden_normed must be a bool, got {self.teacher_hidden_normed!r}")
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
            "teacher_hidden_normed",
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
            teacher_hidden_normed=data["teacher_hidden_normed"],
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
