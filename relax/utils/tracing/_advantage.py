# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Advantage result collection and span completion for each execution path."""

from __future__ import annotations

import atexit
import math
import os
from argparse import Namespace
from concurrent.futures import Future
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


_READER: BoundedWorker | None = None
_DEFERRED_READER_PID: int | None = None


@best_effort
def record_megatron_advantage_results(span: Stage, args: Namespace, rollout_data: RolloutBatch) -> None:
    """Let the advantage reader write results and end this deferred span."""
    deferred = False
    try:
        if span.span is None:
            return
        future = _get_megatron_advantage_results(args, rollout_data)
        if future is None:
            return
        # Register after the real span initialized its provider, so the reader
        # drains before the provider's atexit shutdown closes the exporters.
        global _DEFERRED_READER_PID
        pid = os.getpid()
        if _DEFERRED_READER_PID != pid:
            atexit.register(partial(_get_advantage_reader().close, timeout=5.0))
            _DEFERRED_READER_PID = pid
        future.add_done_callback(partial(_finish_megatron_advantage_span, span))
        deferred = True
    finally:
        if not deferred:
            span.end()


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


def _get_advantage_reader() -> BoundedWorker:
    global _READER
    if _READER is None:
        _READER = BoundedWorker(capacity=4096)
    return _READER


@best_effort
def _get_megatron_advantage_results(
    args: Namespace, rollout_data: RolloutBatch
) -> Future[list[dict[str, Any]]] | None:
    """Collect CP-local summaries on TP0 of the last PP stage.

    Reduce and copy on the producer stream. The reader only waits for the copy
    and formats CPU values; it never consults live parallel state.
    """
    import torch
    from megatron.core import mpu

    from relax.backends.megatron.cp_utils import slice_log_prob_with_cp

    if mpu.get_tensor_model_parallel_rank() != 0 or not mpu.is_pipeline_last_stage(ignore_virtual=True):
        return None
    if rollout_data.get("__is_dummy__", False) or rollout_data.get("advantages") is None:
        return None
    ids, identity_key = rollout_data.get("sample_export_ids"), "export_id"
    if ids is None:
        ids, identity_key = rollout_data.get("sample_indices"), "sample_index"
    if ids is None:
        return None

    identities, statistics = [], []
    cp = {
        "dynamic_cp_size": rollout_data.get("dynamic_cp_size"),
        "dynamic_cp_rank": rollout_data.get("dynamic_cp_rank"),
    }
    for index, (identity, advantage, mask) in enumerate(
        zip(ids, rollout_data["advantages"], rollout_data["loss_masks"], strict=True)
    ):
        if isinstance(identity, torch.Tensor) and identity.device.type != "cpu":
            raise ValueError("Advantage identities must remain on CPU")
        identity = int(identity)
        if identity < 0:
            raise ValueError("Missing advantage sample identity")
        layout = (
            int(rollout_data["total_lengths"][index]),
            int(rollout_data["response_lengths"][index]),
            args.qkv_format,
            rollout_data["max_seq_lens"][index] if rollout_data.get("max_seq_lens") is not None else None,
            rollout_data["padded_total_lengths"][index]
            if rollout_data.get("padded_total_lengths") is not None
            else None,
        )
        local_mask = slice_log_prob_with_cp(mask.detach().float(), *layout, **cp)
        advantage = advantage.detach()
        if advantage.numel() == mask.numel() and advantage.numel() != local_mask.numel():
            advantage = slice_log_prob_with_cp(advantage, *layout, **cp)
        mean = local_mask.new_full((), float("nan"))
        if advantage.numel() == local_mask.numel():
            mean = (torch.where(local_mask != 0, advantage, 0.0) * local_mask).sum() / local_mask.sum()
        token_count = (local_mask != 0).sum().float()
        statistics.append(torch.stack((token_count, mean)))
        identities.append(str(identity))
    if not statistics:
        return None
    source = torch.stack(statistics).detach()
    event = None
    if source.is_cuda:
        values = torch.empty_like(source, device="cpu", pin_memory=True)
        values.copy_(source, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(source.device))
    else:
        values = source.clone()
    future: Future[list[dict[str, Any]]] = Future()

    def read() -> None:
        # Retain both buffers until the device copy finishes, even if cancelled.
        keep_alive = source
        if not future.set_running_or_notify_cancel():
            if event is not None:
                event.synchronize()
            return
        try:
            if event is not None:
                event.synchronize()
            rows = []
            for identity, (count, mean) in zip(identities, values.tolist(), strict=True):
                row = {identity_key: identity, "token_count": int(count)}
                if count and math.isfinite(mean):
                    row["mean"] = mean
                rows.append(row)
            future.set_result(rows)
        except Exception as error:
            future.set_exception(error)
        finally:
            del keep_alive

    def discard(message: str) -> None:
        if future.set_running_or_notify_cancel():
            future.set_exception(RuntimeError(message))

    if not _get_advantage_reader().submit(
        read,
        size_bytes=source.numel() * source.element_size() * 2,
        on_discard=partial(discard, "advantage reader closed"),
    ):
        discard("advantage reader queue is full")
    return future


@best_effort
def _finish_megatron_advantage_span(span: Stage, future: Future) -> None:
    try:
        span.data("rl.advantage.results", future.result())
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
