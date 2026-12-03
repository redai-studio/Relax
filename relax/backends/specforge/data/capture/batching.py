# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Attribute SGLang prefill rows to requests for offline and online capture.

Host length metadata is preferred. A device-to-host fallback is permitted only
for explicit capture jobs, never on the normal rollout generation path.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class RowSlice:
    """One request's contiguous run of rows inside a batched forward."""

    rid: str
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


def extend_lengths(forward_batch) -> tuple[List[int], List[int], List[int]]:
    """Return ``(extend_seq_lens, extend_prefix_lens, total_seq_lens)`` as host
    lists.

    Prefers the `*_cpu` mirrors and falls back to a device-tensor `.tolist()`
    for the `gpu_only` path, where SGLang leaves the mirrors unset.

    ``total_seq_lens`` prefers ``ForwardBatch.orig_seq_lens``, the original
    prompt length. Older callers fall back to ``seq_lens`` or ``prefix +
    extend``; those describe a chunk end, so only the downstream driver length
    check can guarantee completeness there. Offline chunk capture uses its
    registered input length as the authoritative completion check.
    """
    seq_lens = forward_batch.extend_seq_lens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    if seq_lens is None:
        tensor = forward_batch.extend_seq_lens
        if tensor is None:
            raise ValueError("forward batch carries neither extend_seq_lens_cpu nor extend_seq_lens")
        seq_lens = tensor.tolist()
    if prefix_lens is None:
        tensor = getattr(forward_batch, "extend_prefix_lens", None)
        # A missing prefix tensor is treated as all-zero rather than as an
        # error: `extend_prefix_lens` is optional in the dataclass, and "no
        # prefix recorded" is the same thing as "nothing was cached" for our
        # purposes. Guessing wrong in the other direction (assuming chunked)
        # would silently drop every sample.
        prefix_lens = tensor.tolist() if tensor is not None else [0] * len(seq_lens)

    # SGLang seq_lens is the current chunk end, NOT the complete prompt.
    # Offline chunk assembly uses its registered input length independently.
    totals = getattr(forward_batch, "orig_seq_lens", None)
    if totals is None:
        totals = getattr(forward_batch, "seq_lens_cpu", None)
    if totals is None:
        totals = getattr(forward_batch, "seq_lens", None)
    totals = totals.tolist() if totals is not None and hasattr(totals, "tolist") else totals
    if not totals:
        totals = [p + s for p, s in zip(prefix_lens, seq_lens)]
    return list(seq_lens), list(prefix_lens), list(totals)


def slice_batch(
    rids: Optional[Sequence[str]],
    seq_lens: Sequence[int],
    prefix_lens: Sequence[int],
    total_seq_lens: Optional[Sequence[int]] = None,
    total_tokens: Optional[int] = None,
) -> tuple[List[RowSlice], List[str]]:
    """Split a batched extend forward into per-request row ranges.

    Returns ``(usable, skipped_rids)``. A request is usable only when *this*
    forward covers its whole sequence, which needs two conditions, not one:

    - ``prefix_len == 0`` — the forward starts at token 0. A nonzero prefix means
      earlier tokens went through a previous forward we cannot join up with.
    - ``extend_len == total_seq_len`` — the forward also reaches the end.

    The second condition is the one that is easy to miss, and its absence was a
    real bug: the *first* chunk of a chunked-prefill request has ``prefix_len ==
    0`` and is therefore indistinguishable from a complete short prefill by the
    prefix test alone. Capturing it yields a feature covering only the first
    chunk's tokens — which then fails the driver's length check, or worse would
    train on a silently truncated sample.

    A skipped request still consumes its rows, so later requests keep their
    correct offsets.

    ``total_tokens`` is the hidden-state row count when known; supplying it
    turns a metadata/tensor disagreement into an immediate error instead of an
    out-of-range slice that lands on another request's rows.
    """
    if rids is None:
        raise ValueError(
            "forward_batch.rids is None; without it rows cannot be attributed to requests. "
            "It is populated unconditionally in supported SGLang builds "
            "(forward_batch_info.py:803) — a None here means the capture hook is "
            "running against an incompatible version."
        )
    if not (len(rids) == len(seq_lens) == len(prefix_lens)):
        raise ValueError(
            f"batch metadata length mismatch: rids={len(rids)}, extend_seq_lens={len(seq_lens)}, "
            f"extend_prefix_lens={len(prefix_lens)}"
        )

    if total_tokens is not None and sum(seq_lens) != total_tokens:
        raise ValueError(
            f"extend_seq_lens sums to {sum(seq_lens)} but the captured tensors carry "
            f"{total_tokens} rows; slicing would cross request boundaries"
        )

    if total_seq_lens is None:
        # Vacuous completeness test: only the prefix condition applies. Kept as a
        # fallback so a missing field degrades to "may capture a first chunk"
        # (caught downstream) rather than "drop everything".
        total_seq_lens = [p + s for p, s in zip(prefix_lens, seq_lens)]
    if len(total_seq_lens) != len(rids):
        raise ValueError(f"seq_lens length {len(total_seq_lens)} does not match rids {len(rids)}")

    usable: List[RowSlice] = []
    skipped: List[str] = []
    offset = 0
    for rid, seq_len, prefix_len, total in zip(rids, seq_lens, prefix_lens, total_seq_lens):
        start, offset = offset, offset + seq_len
        if seq_len <= 0 or prefix_len or seq_len != total:
            # Not a whole-sequence prefill: either a continuation chunk
            # (prefix != 0), the first chunk of one (extend < total), or empty.
            skipped.append(rid)
            continue
        usable.append(RowSlice(rid=rid, start=start, end=offset))
    return usable, skipped
