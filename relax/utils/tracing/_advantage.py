# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Advantage result collection and span completion for each execution path."""

from __future__ import annotations

import atexit
import math
import os
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from relax.utils.agentic_obs.writers import BoundedWorker, best_effort
from relax.utils.tracing._sample_data import _export_id


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tensordict import TensorDict
    from torch import Tensor

    from relax.agentic.pipeline import GroupExport
    from relax.utils.tracing._runtime import Stage
    from relax.utils.types import RolloutBatch


@best_effort
def record_cpu_advantage_results(
    span: Stage,
    rollout_data: TensorDict | RolloutBatch,
    advantages_and_returns: Mapping[str, Tensor | Sequence[Tensor]],
) -> None:
    """Observe the standalone CPU advantage service without device
    transfers."""
    rows = _get_cpu_advantage_results(rollout_data, advantages_and_returns)
    if rows is not None:
        span.data("rl.advantage.results", rows)


@best_effort
def record_custom_advantage_results(span: Stage, group: GroupExport, accepted: bool) -> None:
    if span.span is None:
        return
    rows = []
    for sample in group.samples:
        row = {"export_id": _export_id(sample), "keep": accepted}
        index = getattr(sample, "index", None)
        if index is not None:
            row["sample_index"] = index
        if accepted:
            value = sample.custom_advantage
            values = value if isinstance(value, list) else [value] * sample.response_length
            mask = sample.loss_mask if sample.loss_mask is not None else [1] * sample.response_length
            count = sum(bool(m) for m in mask)
            row["token_count"] = count
            if count:
                row["mean"] = sum(float(v) * m for v, m in zip(values, mask, strict=True) if m) / sum(mask)
        rows.append(row)
    span.data("rl.advantage.results", rows)


_READER: BoundedWorker | None = None
_READER_PID: int | None = None


def _get_advantage_reader() -> BoundedWorker:
    global _READER, _READER_PID
    pid = os.getpid()
    if _READER is None or _READER_PID != pid:
        _READER = BoundedWorker(capacity=4096)
        _READER_PID = pid
        # The span has initialized its provider. Drain queued reads before exporter shutdown.
        atexit.register(partial(_READER.close, timeout=5.0))
    return _READER


@best_effort
def record_deferred_advantage_results(
    span: Stage, prepare_results: Callable[[], tuple[Callable[[], list[dict[str, Any]]], int] | None]
) -> None:
    """End the span after its CPU results arrive, or immediately if there is
    nothing to record."""
    deferred = False
    try:
        if span.span is None:
            return
        prepared = prepare_results()
        if prepared is None:
            return
        read, size_bytes = prepared
        deferred = _get_advantage_reader().submit(
            _finish_advantage_results, span, read, size_bytes=size_bytes, on_discard=span.end
        )
        if not deferred:
            raise RuntimeError("advantage reader queue is full")
    finally:
        if not deferred:
            span.end()


@best_effort
def _finish_advantage_results(span: Stage, read: Callable[[], list[dict[str, Any]]]) -> None:
    try:
        span.data("rl.advantage.results", read())
    finally:
        span.end()


@best_effort
def _get_cpu_advantage_results(
    rollout_data: TensorDict | RolloutBatch,
    advantages_and_returns: Mapping[str, Tensor | Sequence[Tensor]],
) -> list[dict[str, Any]] | None:
    """Return per-sample advantage summaries from complete CPU responses."""
    import torch

    rows = []
    identity_key = "export_id" if "sample_export_ids" in rollout_data else "sample_index"
    identities = rollout_data["sample_export_ids"] if identity_key == "export_id" else rollout_data["sample_indices"]
    for identity, advantage, mask in zip(
        identities, advantages_and_returns["advantages"], rollout_data["loss_masks"], strict=True
    ):
        tensors = [value for value in (identity, advantage, mask) if isinstance(value, torch.Tensor)]
        if any(value.device.type != "cpu" for value in tensors):
            raise ValueError("Standalone advantage observation requires CPU tensors")
        count = int((mask != 0).sum())
        row = {identity_key: str(int(identity)), "token_count": count}
        if count:
            mean = float((torch.where(mask != 0, advantage, 0.0) * mask).sum() / mask.sum())
            if math.isfinite(mean):
                row["mean"] = mean
        rows.append(row)
    return rows
