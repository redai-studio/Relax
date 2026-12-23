# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Load frozen target tensors without materializing the full checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


_LM_HEAD_KEYS = ("lm_head.weight", "output.weight")
_EMBEDDING_KEYS = (
    "model.embed_tokens.weight",
    "embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "transformer.wte.weight",
)


def _load_tensor_by_suffixes(root: Path, suffixes: tuple[str, ...], description: str) -> torch.Tensor:
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"Target checkpoint has no safetensors shards: {root}")
    matches: list[tuple[int, str, str]] = []
    for suffix_rank, suffix in enumerate(suffixes):
        for shard in shards:
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                keys = sorted(key for key in handle.keys() if key == suffix or key.endswith(f".{suffix}"))
            for key in keys:
                matches.append((suffix_rank, str(shard), key))
    if not matches:
        raise KeyError(f"Target checkpoint has no {description}: {root}")
    matches.sort(key=lambda item: (item[0], item[1], item[2]))
    _, shard, key = matches[0]
    with safe_open(shard, framework="pt", device="cpu") as handle:
        tensor = handle.get_tensor(key)
    if tensor.ndim != 2:
        raise ValueError(f"Expected a 2-D {description} at {shard}:{key}, got shape {tuple(tensor.shape)}")
    return tensor.to(dtype=torch.float32, device="cpu")


def load_target_lm_head_tensor(target_checkpoint: str | Path) -> torch.Tensor:
    """Return the target ``lm_head`` weight as float32 ``[vocab, hidden]``.

    Tied-embedding checkpoints do not store ``lm_head.weight``; the token
    embedding table is then returned as the LM head weight.
    """

    return _load_tensor_by_suffixes(
        Path(target_checkpoint),
        _LM_HEAD_KEYS + _EMBEDDING_KEYS,
        "lm_head.weight or embed_tokens.weight",
    )


def load_target_lm_head(target_checkpoint: str | Path) -> np.ndarray:
    """Return the target ``lm_head`` weight as a float32 numpy array."""

    return load_target_lm_head_tensor(target_checkpoint).numpy().copy()


def load_target_embedding(target_checkpoint: str | Path) -> torch.Tensor:
    """Return the target token embedding weight as float32 ``[vocab, hidden]``."""

    return _load_tensor_by_suffixes(Path(target_checkpoint), _EMBEDDING_KEYS, "token embedding weight")
