# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Batch identity for deferred rollout."""

from dataclasses import dataclass
from typing import Any, Sequence

from relax.utils.types import Sample


@dataclass(frozen=True)
class SampleRef:
    identity: Any
    sample_index: Any
    object_id: int
    response_length: int


def validate_scored_batch(refs: Sequence[SampleRef], samples: Sequence[Sample]) -> None:
    """Verify sample identity, order and response length against the sealed
    batch."""
    if len(samples) != len(refs):
        raise ValueError(f"batch size changed: sealed {len(refs)}, scored {len(samples)}")
    for ref, sample in zip(refs, samples, strict=True):
        if id(sample) != ref.object_id or sample.index != ref.sample_index:
            raise ValueError(f"sealed sample {ref.identity} changed")
        if int(sample.response_length or 0) != ref.response_length:
            raise ValueError(f"sample {ref.identity} response length changed")


def seal_batch(samples: Sequence[Sample], scoring_ids: Sequence[Any] | None = None) -> tuple[SampleRef, ...]:
    """Capture batch order before invoking scorers that can mutate the
    samples."""
    ids = [sample.index for sample in samples] if scoring_ids is None else scoring_ids
    if len(ids) != len(samples) or len(set(ids)) != len(samples) or len({id(s) for s in samples}) != len(samples):
        raise ValueError("A deferred batch needs one unique scoring identity per sample")
    return tuple(
        SampleRef(identity, sample.index, id(sample), int(sample.response_length or 0))
        for identity, sample in zip(ids, samples, strict=True)
    )
