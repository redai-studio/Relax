# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Four-step outer-latency auto-selection between native FULL and BF16 Delta.

Lifecycle when ``auto_select=True`` (and neither ``full_only`` nor
``verify_every > 0`` is forced):
1. ``SEED``: Initial publish uses native FULL (not timed; populates the
   receiver's native parameter catalog).
2. ``PROBE_FULL``: First real optimizer step uses native FULL, records the
   outer Actor publication latency, and stages/commits the training-side
   baseline snapshot.
3. ``PROBE_DELTA``: Second real optimizer step runs BF16 Delta directly from
   that baseline snapshot (adopting the verified native catalog on SGLang
   without re-seeding) and records the outer Actor publication latency.
4. Decision: Rank 0 compares ``probe_delta_s < probe_full_s`` (ties and slower
   delta pick native FULL) and broadcasts the verdict to all training ranks.
   If native FULL wins, training snapshots are freed immediately while receiver
   ``retire`` is deferred to the next pause window (zero generation-time
   ``model_update_lock`` contention).
"""

from __future__ import annotations

from enum import Enum

import torch.distributed as dist

from relax.utils.logging_utils import get_logger

from .config import DeltaSyncConfig


logger = get_logger(__name__)


class AutoSelectPhase(str, Enum):
    SEED = "seed"
    PROBE_FULL = "probe_full"
    PROBE_DELTA = "probe_delta"
    DECIDED_DELTA = "decided_delta"
    DECIDED_FULL = "decided_full"


class AutoSelectController:
    """Rank-synchronized state machine for outer publication auto-selection."""

    def __init__(self, config: DeltaSyncConfig) -> None:
        self.enabled: bool = bool(config.auto_select and not config.full_only and config.verify_every == 0)
        self.phase: AutoSelectPhase = AutoSelectPhase.SEED if self.enabled else AutoSelectPhase.DECIDED_DELTA
        self.probe_full_s: float | None = None
        self.probe_delta_s: float | None = None
        self.pending_retire: bool = False

    @property
    def needs_native_rollout_group(self) -> bool:
        """Keep the native DCS rollout group alive until Delta wins."""
        return self.phase != AutoSelectPhase.DECIDED_DELTA

    def should_run_native_full(self) -> bool:
        return self.phase in (AutoSelectPhase.SEED, AutoSelectPhase.PROBE_FULL, AutoSelectPhase.DECIDED_FULL)

    def should_record_native_catalog(self) -> bool:
        return self.phase in (AutoSelectPhase.SEED, AutoSelectPhase.PROBE_FULL)

    def should_capture_baseline(self) -> bool:
        return self.phase == AutoSelectPhase.PROBE_FULL

    def on_topology_changed(self) -> None:
        """Drop in-progress calibration samples if engines changed mid-
        probe."""
        if self.phase in (AutoSelectPhase.PROBE_FULL, AutoSelectPhase.PROBE_DELTA):
            self.phase = AutoSelectPhase.SEED
            self.probe_full_s = None
            self.probe_delta_s = None

    def on_publication_aborted(self, *, used_delta: bool) -> None:
        """Exclude failed or unconfirmed publications from calibration."""
        if self.phase == AutoSelectPhase.PROBE_FULL:
            self.probe_full_s = None
        elif self.phase == AutoSelectPhase.PROBE_DELTA:
            self.probe_delta_s = None
            # Re-capture a clean native baseline before retrying delta probe.
            if used_delta:
                self.phase = AutoSelectPhase.PROBE_FULL
                self.probe_full_s = None

    def on_publication_committed(
        self,
        elapsed_s: float,
        *,
        used_delta: bool,
        group: dist.ProcessGroup,
    ) -> str | None:
        """Advance calibration state after a confirmed outer publication.

        Returns ``"delta"`` or ``"full"`` on the step where the permanent
        decision is made, and ``None`` on all other steps.
        """
        if not self.enabled or self.phase in (AutoSelectPhase.DECIDED_DELTA, AutoSelectPhase.DECIDED_FULL):
            return None

        rank = dist.get_rank(group)
        root = dist.get_process_group_ranks(group)[0]

        if self.phase == AutoSelectPhase.SEED:
            if not used_delta:
                self.phase = AutoSelectPhase.PROBE_FULL
                if rank == 0:
                    logger.info(
                        "Delta auto_select: SEED complete (%.3fs); next step will probe native FULL", elapsed_s
                    )
            return None

        if self.phase == AutoSelectPhase.PROBE_FULL:
            if used_delta:
                return None
            box: list[float] = [float(elapsed_s)]
            dist.broadcast_object_list(box, src=root, group=group)
            self.probe_full_s = box[0]
            self.phase = AutoSelectPhase.PROBE_DELTA
            if rank == 0:
                logger.info(
                    "Delta auto_select: PROBE_FULL recorded %.4fs; next step will probe BF16 Delta",
                    self.probe_full_s,
                )
            return None

        if self.phase == AutoSelectPhase.PROBE_DELTA:
            if not used_delta:
                return None
            verdict_box: list[tuple[float, str] | None] = [None]
            if rank == 0:
                delta_s = float(elapsed_s)
                full_s = float(self.probe_full_s if self.probe_full_s is not None else 0.0)
                # Ties and slower delta choose native FULL.
                choice = "delta" if delta_s < full_s else "full"
                verdict_box[0] = (delta_s, choice)
            dist.broadcast_object_list(verdict_box, src=root, group=group)
            assert verdict_box[0] is not None
            self.probe_delta_s, choice = verdict_box[0]
            if choice == "delta":
                self.phase = AutoSelectPhase.DECIDED_DELTA
                if rank == 0:
                    logger.info(
                        "Delta auto_select decided: DELTA (delta=%.4fs < full=%.4fs)",
                        self.probe_delta_s,
                        self.probe_full_s,
                    )
                return "delta"
            self.phase = AutoSelectPhase.DECIDED_FULL
            self.pending_retire = True
            if rank == 0:
                logger.info(
                    "Delta auto_select decided: FULL (delta=%.4fs >= full=%.4fs); "
                    "freed sender snapshots and deferred receiver retire to next pause window",
                    self.probe_delta_s,
                    self.probe_full_s,
                )
            return "full"

        return None
