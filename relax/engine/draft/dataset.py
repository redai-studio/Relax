# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Debug feature dataset for EAGLE-3 draft training.

Format (``--eagle3-feature-source debug``)::

    feature-dir/
    ├── index.json
    ├── shard-00000.safetensors
    ├── shard-00001.safetensors
    └── target_lm_head.safetensors   # optional, debug fixtures only

Each sample is stored as self-describing flat tensors keyed by ``<id>.<name>``
and validated against the feature contract on load. This is intentionally a
small debug/regression fixture path; online training streams features through
TransferQueue.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

from relax.engine.draft.feature_contract import FEATURE_SCHEMA_VERSION, FeatureContract


INDEX_FILENAME = "index.json"
TARGET_LM_HEAD_FILENAME = "target_lm_head.safetensors"
_SUPPORTED_FIXTURE_DTYPES = ("float32", "float16")
_REQUIRED_SAMPLE_KEYS = ("input_ids", "loss_mask", "aux_hidden_states", "teacher_hidden_states")


def _validate_sample(
    contract: FeatureContract,
    sample: dict[str, Any],
    *,
    require_stored_dtype: bool = False,
) -> dict[str, np.ndarray]:
    sample_id = sample.get("id")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"Feature sample id must be a non-empty string, got {sample_id!r}")
    missing = [key for key in _REQUIRED_SAMPLE_KEYS if key not in sample]
    if missing:
        raise ValueError(f"Feature sample {sample_id!r} is missing keys: {missing}")
    input_ids = np.asarray(sample["input_ids"], dtype=np.int64)
    if input_ids.ndim != 1 or input_ids.shape[0] == 0:
        raise ValueError(f"Feature sample {sample_id!r} input_ids must be 1-D with length >= 1")
    seq_len = int(input_ids.shape[0])
    loss_mask = np.asarray(sample["loss_mask"], dtype=np.float32)
    if loss_mask.shape != (seq_len,):
        raise ValueError(f"Feature sample {sample_id!r} loss_mask shape {loss_mask.shape} != {(seq_len,)}")
    if "attention_mask" in sample and sample["attention_mask"] is not None:
        attention_mask = np.asarray(sample["attention_mask"], dtype=np.uint8)
        if attention_mask.shape != (seq_len,):
            raise ValueError(
                f"Feature sample {sample_id!r} attention_mask shape {attention_mask.shape} != {(seq_len,)}"
            )
    else:
        attention_mask = np.ones(seq_len, dtype=np.uint8)
    feature_dtype = np.dtype(contract.dtype)
    aux_raw = np.asarray(sample["aux_hidden_states"])
    teacher_raw = np.asarray(sample["teacher_hidden_states"])
    if require_stored_dtype:
        if aux_raw.dtype != feature_dtype:
            raise ValueError(
                f"Feature sample {sample_id!r} aux_hidden_states dtype {aux_raw.dtype} != contract dtype {feature_dtype}"
            )
        if teacher_raw.dtype != feature_dtype:
            raise ValueError(
                f"Feature sample {sample_id!r} teacher_hidden_states dtype {teacher_raw.dtype} "
                f"!= contract dtype {feature_dtype}"
            )
        aux_hidden_states = aux_raw
        teacher_hidden_states = teacher_raw
    else:
        aux_hidden_states = aux_raw.astype(feature_dtype, copy=False)
        teacher_hidden_states = teacher_raw.astype(feature_dtype, copy=False)
    expected_aux_shape = (seq_len, contract.target_hidden_size * contract.num_aux_hidden_states)
    if aux_hidden_states.shape != expected_aux_shape:
        raise ValueError(
            f"Feature sample {sample_id!r} aux_hidden_states shape {aux_hidden_states.shape} != {expected_aux_shape}"
        )
    expected_teacher_shape = (seq_len, contract.target_hidden_size)
    if teacher_hidden_states.shape != expected_teacher_shape:
        raise ValueError(
            f"Feature sample {sample_id!r} teacher_hidden_states shape {teacher_hidden_states.shape} "
            f"!= {expected_teacher_shape}"
        )
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        "aux_hidden_states": aux_hidden_states,
        "teacher_hidden_states": teacher_hidden_states,
    }


def save_debug_feature_dataset(
    root: str | Path,
    contract: FeatureContract,
    samples: Sequence[dict[str, Any]],
    *,
    shard_max_samples: int = 64,
    target_lm_head: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write a debug feature fixture directory and return its index."""

    if shard_max_samples <= 0:
        raise ValueError(f"shard_max_samples must be positive, got {shard_max_samples}")
    if contract.dtype not in _SUPPORTED_FIXTURE_DTYPES:
        raise ValueError(f"Unsupported fixture dtype={contract.dtype!r}")
    if not samples:
        raise ValueError("Cannot write an empty debug feature dataset")
    root_path = Path(root)
    if root_path.exists() and any(root_path.iterdir()):
        raise FileExistsError(f"Feature output directory must be new or empty: {root_path}")
    root_path.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    entries: list[dict[str, Any]] = []
    for chunk_index in range(0, len(samples), shard_max_samples):
        chunk = samples[chunk_index : chunk_index + shard_max_samples]
        shard_name = f"shard-{chunk_index // shard_max_samples:05d}.safetensors"
        tensors: dict[str, np.ndarray] = {}
        for sample in chunk:
            sample_id = sample.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"Feature sample id must be a non-empty string, got {sample_id!r}")
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate feature sample id {sample_id!r}")
            seen_ids.add(sample_id)
            validated = _validate_sample(contract, sample)
            for name, value in validated.items():
                tensors[f"{sample_id}.{name}"] = np.ascontiguousarray(value)
            entries.append(
                {
                    "id": sample_id,
                    "shard": shard_name,
                    "length": int(validated["input_ids"].shape[0]),
                }
            )
        save_file(tensors, str(root_path / shard_name))

    target_lm_head_name: str | None = None
    if target_lm_head is not None:
        head = np.asarray(target_lm_head, dtype=np.float32)
        if head.ndim != 2 or head.shape[0] <= 0 or head.shape[1] != contract.target_hidden_size:
            raise ValueError(
                "target_lm_head must have shape [vocab_size, target_hidden_size], "
                f"got {head.shape} with target_hidden_size={contract.target_hidden_size}"
            )
        target_lm_head_name = TARGET_LM_HEAD_FILENAME
        save_file({"target_lm_head": np.ascontiguousarray(head)}, str(root_path / target_lm_head_name))

    index = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "feature_contract": contract.to_dict(),
        "samples": entries,
        "target_lm_head": target_lm_head_name,
    }
    (root_path / INDEX_FILENAME).write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return index


def collate_debug_samples(samples: Sequence[dict[str, Any]], *, pad_token_id: int = 0) -> dict[str, np.ndarray]:
    """Pad variable-length debug samples into one batch."""

    if not samples:
        raise ValueError("Cannot collate an empty sample list")
    lengths = [int(sample["input_ids"].shape[0]) for sample in samples]
    max_length = max(lengths)
    batch_size = len(samples)
    first = samples[0]
    input_ids = np.full((batch_size, max_length), pad_token_id, dtype=np.int64)
    loss_mask = np.zeros((batch_size, max_length), dtype=np.float32)
    attention_mask = np.zeros((batch_size, max_length), dtype=bool)
    aux_dtype = first["aux_hidden_states"].dtype
    teacher_dtype = first["teacher_hidden_states"].dtype
    aux_dim = int(first["aux_hidden_states"].shape[-1])
    teacher_dim = int(first["teacher_hidden_states"].shape[-1])
    aux_hidden_states = np.zeros((batch_size, max_length, aux_dim), dtype=aux_dtype)
    teacher_hidden_states = np.zeros((batch_size, max_length, teacher_dim), dtype=teacher_dtype)
    for row, sample in enumerate(samples):
        length = int(sample["input_ids"].shape[0])
        input_ids[row, :length] = sample["input_ids"]
        loss_mask[row, :length] = sample["loss_mask"]
        attention_mask[row, :length] = sample["attention_mask"].astype(bool)
        aux_hidden_states[row, :length] = sample["aux_hidden_states"]
        teacher_hidden_states[row, :length] = sample["teacher_hidden_states"]
    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        "aux_hidden_states": aux_hidden_states,
        "teacher_hidden_states": teacher_hidden_states,
    }


class DebugFeatureDataset:
    """Read and validate a debug feature fixture directory."""

    def __init__(self, root: str | Path, expected_contract: FeatureContract | None = None) -> None:
        self.root = Path(root)
        index_path = self.root / INDEX_FILENAME
        if not index_path.is_file():
            raise FileNotFoundError(f"Feature dataset index not found: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(index, dict):
            raise ValueError(f"Feature dataset index must be a mapping: {index_path}")
        if index.get("schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported feature dataset schema_version={index.get('schema_version')!r}; "
                f"expected {FEATURE_SCHEMA_VERSION}"
            )
        contract = FeatureContract.from_dict(index.get("feature_contract", {}))
        if expected_contract is not None:
            contract.assert_compatible(expected_contract)
        self.contract = contract
        entries = index.get("samples")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Feature dataset contains no samples: {index_path}")
        seen_ids: set[str] = set()
        validated_entries: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid sample entry in {index_path}: {entry!r}")
            sample_id = entry.get("id")
            shard = entry.get("shard")
            length = entry.get("length")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"Invalid sample id in {index_path}: {sample_id!r}")
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample id {sample_id!r} in {index_path}")
            seen_ids.add(sample_id)
            if not isinstance(shard, str) or not shard or Path(shard).name != shard:
                raise ValueError(f"Invalid shard name {shard!r} for sample {sample_id!r}")
            if not (self.root / shard).is_file():
                raise FileNotFoundError(f"Feature shard not found: {self.root / shard}")
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ValueError(f"Invalid sample length {length!r} for sample {sample_id!r}")
            validated_entries.append({"id": sample_id, "shard": shard, "length": length})
        self._entries = validated_entries
        self._shards: dict[str, dict[str, np.ndarray]] = {}
        target_lm_head_name = index.get("target_lm_head")
        if target_lm_head_name is not None and (
            not isinstance(target_lm_head_name, str) or Path(target_lm_head_name).name != target_lm_head_name
        ):
            raise ValueError(f"Invalid target_lm_head shard name: {target_lm_head_name!r}")
        self._target_lm_head_name = target_lm_head_name

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def sample_ids(self) -> list[str]:
        return [entry["id"] for entry in self._entries]

    def _load_shard(self, shard: str) -> dict[str, np.ndarray]:
        cached = self._shards.get(shard)
        if cached is None:
            cached = load_file(str(self.root / shard))
            self._shards[shard] = cached
        return cached

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self._entries[index]
        sample_id = entry["id"]
        shard = self._load_shard(entry["shard"])
        prefix = f"{sample_id}."
        missing = [key for key in _REQUIRED_SAMPLE_KEYS if f"{prefix}{key}" not in shard]
        if missing:
            raise ValueError(f"Feature sample {sample_id!r} is missing tensors: {missing}")
        result: dict[str, Any] = {"id": sample_id}
        for key in _REQUIRED_SAMPLE_KEYS:
            result[key] = shard[f"{prefix}{key}"]
        attention_key = f"{prefix}attention_mask"
        if attention_key in shard:
            result["attention_mask"] = shard[attention_key].astype(bool)
        else:
            result["attention_mask"] = np.ones(entry["length"], dtype=bool)
        validated = _validate_sample(self.contract, result, require_stored_dtype=True)
        if validated["input_ids"].shape[0] != entry["length"]:
            raise ValueError(
                f"Feature sample {sample_id!r} length {validated['input_ids'].shape[0]} "
                f"differs from index length {entry['length']}"
            )
        validated["attention_mask"] = validated["attention_mask"].astype(bool)
        validated["id"] = sample_id
        return validated

    def target_lm_head(self) -> np.ndarray | None:
        """Return the optional fixture LM head, if present."""

        if self._target_lm_head_name is None:
            return None
        shard = load_file(str(self.root / self._target_lm_head_name))
        if "target_lm_head" not in shard:
            raise ValueError(f"{self._target_lm_head_name} is missing the 'target_lm_head' tensor")
        head = shard["target_lm_head"]
        if head.ndim != 2 or head.shape[1] != self.contract.target_hidden_size:
            raise ValueError(
                f"target_lm_head shape {head.shape} is incompatible with target_hidden_size="
                f"{self.contract.target_hidden_size}"
            )
        return head

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 0,
    ) -> Iterator[dict[str, np.ndarray]]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        indices = list(range(len(self)))
        if shuffle:
            random.Random(seed).shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            samples = [self[index] for index in batch_indices]
            yield collate_debug_samples(samples)
