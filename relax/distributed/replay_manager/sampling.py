# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Wire body for one finalized response: int64 offsets followed by int32
IDs."""

import numpy as np
import torch

from relax.utils.sampling_mask import SAMPLING_MASK_FIELDS, RolloutSamplingMask

from .ref_data import REFERENCE_FIELD, ReplayRef


def pack(mask: RolloutSamplingMask) -> np.ndarray:
    return np.concatenate(
        (mask.offsets.numpy().astype("<i8", copy=False).view("<i4"), mask.ids.numpy().astype("<i4", copy=False))
    )


def unpack(words: np.ndarray, response_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    split = 2 * (response_length + 1)
    if len(words) < split:
        raise ValueError("Incomplete sampling replay offsets")
    offsets, ids = words[:split].view("<i8"), words[split:]
    if offsets[0] != 0 or offsets[-1] != len(ids):
        raise ValueError("Sampling replay endpoints differ from the body size")
    return torch.from_numpy(ids), torch.from_numpy(offsets)


def materialize(batch: dict, region) -> None:
    refs = [ReplayRef.from_dict(entry["sampling"]) for entry in batch[REFERENCE_FIELD]]
    distinct = list(dict.fromkeys(refs))
    with region.reader(distinct) as reader:
        words = dict(zip(distinct, reader.read_sampling_words(), strict=True))
    pairs = [unpack(words[ref], length) for ref, length in zip(refs, batch["response_lengths"], strict=True)]
    ids_field, offsets_field = SAMPLING_MASK_FIELDS
    batch[ids_field] = [ids for ids, _ in pairs]
    batch[offsets_field] = [offsets for _, offsets in pairs]
