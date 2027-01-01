# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Bounded SFT source for variable-document optimizer updates."""

import hashlib
import json
from typing import Any

from relax.engine.sft.dataset.streaming import ProcessedSample, pack_planned_samples_for_tq
from relax.utils.data.greedy_packing import PackingBudget, PackingPlan
from relax.utils.data.packing_consumer import ConsumptionPlan, PackingStream


class PackedSFTProducer:
    def __init__(self, plan: PackingPlan, geometry: dict[str, int], dp_size: int, update_rounds: int):
        self.geometry = geometry
        alignment = geometry["cp"] * geometry["ratio"] if geometry["cp"] > 1 else 1
        self.stream = PackingStream(
            plan,
            PackingBudget(geometry["limit"], alignment),
            domain="sft",
            dp_size=dp_size,
            update_rounds=update_rounds,
        )
        self.rows: dict[int, ProcessedSample] = {}
        self.issued: ConsumptionPlan | None = None

    @classmethod
    def from_config(cls, args: Any) -> "PackedSFTProducer":
        if args.train_backend == "fsdp_turbo":
            from relax.backends.fsdp_turbo.turbo_config_utils import (
                get_turbo_dp_size,
                read_turbo_payload,
                sft_packing_geometry,
            )

            dp = get_turbo_dp_size(args)
            geometry = sft_packing_geometry(args, read_turbo_payload(args.turbo_config))
        else:
            from relax.backends.megatron.greedy_packing import geometry as megatron_geometry
            from relax.utils.utils import compute_dp_size

            dp = compute_dp_size(args)
            geometry = megatron_geometry(args)
        if args.global_batch_size <= 0 or args.global_batch_size % dp:
            raise ValueError("SFT greedy_fill GBS must be a positive multiple of DP")
        return cls(PackingPlan(args.greedy_fill_packing_window), geometry, dp, args.global_batch_size // dp)

    async def prepare(self, dataset: Any, step: int, **payload_options) -> tuple[list, dict, list[dict]]:
        if step != self.stream.update_id:
            raise ValueError("SFT update does not match the packing cursor")
        while not self.stream.ready:
            cursor = self.stream.source_cursor
            position = dataset.index_manager.position
            rows, _ = await dataset.get_batch_async(self.stream.plan.window_docs, stop_at_epoch=True)
            if not rows:
                if position in (0, dataset.index_manager.total_size):
                    raise ValueError("No usable SFT documents in a full epoch")
                continue
            self.stream.enqueue_window([int(row.total_length) for row in rows])
            self.rows.update(enumerate(rows, cursor))
        self.issued = self.stream.peek(iter(()))
        assert self.issued is not None
        ranks, payload, metadata = pack_planned_samples_for_tq(
            self.issued, self.rows, **self.geometry, **payload_options
        )
        return [self.rows[i] for ids in ranks for i in ids], payload, metadata

    def acknowledge(self) -> None:
        if self.issued is None:
            raise ValueError("No outstanding SFT update")
        self.stream.commit(self.issued.digest)
        for i in self.issued.lengths:
            del self.rows[i]
        self.issued = None

    def checkpoint(self) -> dict:
        """Store uncommitted state before PUT. Only a matching model save confirms the issued update."""
        if self.issued is None:
            raise ValueError("Checkpoint requires an issued update")
        issued = self.issued.lengths
        pending = [(i, int(row.source_idx)) for i, row in self.rows.items() if i not in issued]
        return dict(
            stream=self.stream.state_dict(),
            pending=pending,
            checksum=hashlib.sha256(json.dumps(pending).encode()).hexdigest(),
        )

    def restore(self, state: dict, dataset: Any, step: int) -> None:
        self.stream.load_state_dict(state["stream"])
        if not state["stream"]["state"]["issued"] or self.stream.update_id != step - 1:
            raise ValueError("Packing checkpoint does not match completed update")
        self.stream.commit(state["stream"]["state"]["issued"])
        pending = state["pending"]
        if state["checksum"] != hashlib.sha256(json.dumps(pending).encode()).hexdigest():
            raise ValueError("Corrupt pending SFT source indices")
        indices = [idx for _, idx in pending]
        rows = dataset.get_batch_by_indices(indices)
        if [r.source_idx for r in rows] != indices:
            raise ValueError("SFT checkpoint source order changed")
        self.rows = {i: row for (i, _), row in zip(pending, rows, strict=True)}
        lengths = {
            i: b - a for pack in self.stream.pending for i, a, b in zip(pack.ids, pack.offsets, pack.offsets[1:])
        }
        if {i: row.total_length for i, row in self.rows.items()} != lengths:
            raise ValueError("SFT checkpoint pending lengths changed")
