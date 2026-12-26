# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Load frozen target tensors without materializing the full checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


_LM_HEAD_EXACT_KEYS = (
    "lm_head.weight",
    "model.lm_head.weight",
    "language_model.lm_head.weight",
    "transformer.lm_head.weight",
    "output.weight",
)
_LM_HEAD_SUFFIXES = ("lm_head.weight",)
_EMBEDDING_EXACT_KEYS = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "embed_tokens.weight",
    "transformer.wte.weight",
)
_EMBEDDING_SUFFIXES = ("embed_tokens.weight", "wte.weight")


def _scan_shards(root: Path) -> dict[str, str]:
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"Target checkpoint has no safetensors shards: {root}")
    key_to_shard: dict[str, str] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in key_to_shard:
                    raise ValueError(f"Duplicate tensor key {key!r} across shards in {root}")
                key_to_shard[key] = str(shard)
    return key_to_shard


def _find_key(
    key_to_shard: dict[str, str],
    exact_keys: tuple[str, ...],
    suffixes: tuple[str, ...],
    description: str,
    root: Path,
) -> tuple[str, str]:
    for key in exact_keys:
        if key in key_to_shard:
            return key_to_shard[key], key
    suffix_matches = sorted(
        key for key in key_to_shard if any(key == suffix or key.endswith(f".{suffix}") for suffix in suffixes)
    )
    if len(suffix_matches) == 1:
        key = suffix_matches[0]
        return key_to_shard[key], key
    if len(suffix_matches) > 1:
        raise ValueError(
            f"Target checkpoint {root} has ambiguous {description} candidates: {suffix_matches}; "
            "rename or expose an exact expected key"
        )
    raise KeyError(f"Target checkpoint has no {description}: {root}")


def _read_tensor(shard: str, key: str, description: str) -> torch.Tensor:
    with safe_open(shard, framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(key)
    if tensor.ndim != 2:
        raise ValueError(f"Expected a 2-D {description} at {shard}:{key}, got shape {tuple(tensor.shape)}")
    return tensor.to(dtype=torch.float32, device="cpu")


def _load_candidate_tensor(
    root: Path,
    exact_keys: tuple[str, ...],
    suffixes: tuple[str, ...],
    description: str,
) -> torch.Tensor:
    key_to_shard = _scan_shards(root)
    shard, key = _find_key(key_to_shard, exact_keys, suffixes, description, root)
    return _read_tensor(shard, key, description)


def load_target_lm_head_tensor(target_checkpoint: str | Path) -> torch.Tensor:
    """Return the target ``lm_head`` weight as float32 ``[vocab, hidden]``.

    Tied-embedding checkpoints do not store ``lm_head.weight``; the token
    embedding table is then returned as the LM head weight.
    """

    root = Path(target_checkpoint)
    key_to_shard = _scan_shards(root)
    description = "lm_head.weight or embed_tokens.weight"
    for exact_keys, suffixes in (
        (_LM_HEAD_EXACT_KEYS, _LM_HEAD_SUFFIXES),
        (_EMBEDDING_EXACT_KEYS, _EMBEDDING_SUFFIXES),
    ):
        try:
            shard, key = _find_key(key_to_shard, exact_keys, suffixes, description, root)
        except KeyError:
            continue
        return _read_tensor(shard, key, description)
    raise KeyError(f"Target checkpoint has no {description}: {root}")


def load_target_lm_head(target_checkpoint: str | Path) -> np.ndarray:
    """Return the target ``lm_head`` weight as a float32 numpy array."""

    return load_target_lm_head_tensor(target_checkpoint).numpy().copy()


def load_target_embedding(target_checkpoint: str | Path) -> torch.Tensor:
    """Return the target token embedding weight as float32 ``[vocab, hidden]``."""

    return _load_candidate_tensor(
        Path(target_checkpoint),
        _EMBEDDING_EXACT_KEYS,
        _EMBEDDING_SUFFIXES,
        "token embedding weight",
    )
