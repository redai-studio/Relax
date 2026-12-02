# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal


if TYPE_CHECKING:
    import torch
    import torch.distributed as dist


class PackingMetrics:
    """Accumulate host metadata once per microbatch on the final virtual PP
    stage.

    Dummy batches count because they execute computation. Pack sums are
    weighted by inverse *actual* CP size, so dynamic CP subdivisions count as
    distinct packs. Microbatch count is the mean number of forwards per static
    DP replica.
    """

    def __init__(self) -> None:
        self.microbatches = 0
        self.packs = 0.0
        self.tokens = 0.0
        self.max_tokens = 0
        self.head_rows: dict[str, int] = {}

    @contextmanager
    def collect_head_rows(self) -> Iterator[None]:
        """Collect projection shapes outside checkpoint replay closures."""
        token = _head_metrics.set(self)
        try:
            yield
        finally:
            _head_metrics.reset(token)

    def add(self, batch: dict[str, Any], static_cp_size: int) -> None:
        cp_size = batch.get("dynamic_cp_size", static_cp_size)
        tokens = batch["tokens"]
        # Bridge VL models repack unsplit inputs with different alignment from
        # the loss-side token tensor. Host boundaries describe that physical pack.
        vlm_params = batch.get("vlm_packed_seq_params")
        pack_tokens = vlm_params.cu_seqlens_q_cpu[-1] if vlm_params is not None else tokens.shape[-1] * cp_size
        num_packs = 1 if vlm_params is not None else tokens.shape[0]
        self.microbatches += 1
        self.packs += num_packs / cp_size
        self.tokens += num_packs * pack_tokens / cp_size
        self.max_tokens = max(self.max_tokens, pack_tokens)

    def reduce(self, process_group: dist.ProcessGroup, device: torch.device) -> dict[str, float]:
        """Called by all ranks in the final physical PP stage's DP+CP group."""
        import torch
        import torch.distributed as dist

        # Share storage across SUM and MAX for one upload and one readback.
        device = torch.device(device)
        host = torch.tensor(
            [
                self.microbatches,
                self.packs,
                self.tokens,
                self.head_rows.get("lm", 0),
                self.head_rows.get("mtp", 0),
                int("lm" in self.head_rows),
                int("mtp" in self.head_rows),
                self.max_tokens,
            ],
            dtype=torch.float64,
            device="cpu",
            pin_memory=device.type == "cuda",
        )
        stats = host.to(device, non_blocking=True)
        totals, maximum = stats[:-1], stats[-1]
        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=process_group)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=process_group)
        microbatches, packs, tokens, lm_rows, mtp_rows, lm_seen, mtp_seen, max_tokens = stats.tolist()
        result = {
            "num_microbatches_mean": microbatches / dist.get_world_size(process_group),
            "pack_tokens_mean": tokens / packs if packs else 0.0,
            "pack_tokens_max": max_tokens,
        }
        if lm_seen:
            result["lm_head_tokens"] = lm_rows
        if mtp_seen:
            result["mtp_head_tokens"] = mtp_rows
        return result


_head_metrics: ContextVar[PackingMetrics | None] = ContextVar("head_projection_metrics", default=None)


def record_head_rows(head: Literal["lm", "mtp"], rows: int) -> None:
    """Record host shape metadata only while the training schedule is
    active."""
    metrics = _head_metrics.get()
    if metrics is not None:
        metrics.head_rows[head] = metrics.head_rows.get(head, 0) + rows


def causal_pairs(length: int, window: int | None = None) -> int:
    width = min(length, window) if window is not None else length
    return width * length - width * (width - 1) // 2
