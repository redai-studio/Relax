# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Cost model and reversible admission for the PP1 activation pool.

Times in milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass


PAGE = 2 << 20


def align(size: int) -> int:
    return ((size + PAGE - 1) // PAGE) * PAGE


def reservation(size: int) -> int:
    """Charge the same 10% headroom for trial transfers and the final plan."""
    return align((size * 11 + 9) // 10)


def probe_filter(kinds: list[str], sizes: list[int], capacity: int) -> list[str]:
    return [
        kind if size > 0 and 2 * reservation(size) <= capacity else "skip"
        for kind, size in zip(kinds, sizes, strict=True)
    ]


def probe_segments(kinds: list[str], microbatches: int, step: int, micro: int) -> set[int]:
    """Spread each probe over the two calibration steps, mixing attention and
    MoE."""
    if step not in (1, 2) or micro >= microbatches:
        return set()
    # An odd stride mixes attention and MoE at least three layers apart.
    # Use the last available microbatch to repeat the first cold probes.
    slots = max(7, 2 * microbatches - 1)
    slot = ((step - 1) * microbatches + micro) % slots
    return {i for i in range(slot, len(kinds) - 2, slots) if kinds[i] in ("GDN", "QSA", "MoE")}


@dataclass(frozen=True)
class Cost:
    kind: str
    size: int
    forward: float
    backward: float
    replay: float
    pack: float
    d2h: float
    h2d: float
    post_qkv: float = 0.0

    @property
    def gain(self) -> float:
        return self.replay - self.pack

    @property
    def score(self) -> float:
        return self.gain / (self.d2h + self.h2d) if self.size and self.d2h > 0 and self.h2d > 0 else 0.0


def combine(peers: list[list[Cost]]) -> list[Cost]:
    rows = []
    for group in zip(*peers, strict=True):
        if len({x.kind for x in group}) != 1:
            raise RuntimeError("Inconsistent S1 module order across ranks")
        size = max(x.size for x in group)
        complete = all(x.size and x.d2h > 0 and x.h2d > 0 and x.replay > 0 for x in group)
        # Charge maximum routed bytes at the slowest observed bandwidth in each direction.
        rows.append(
            Cost(
                group[0].kind,
                size if complete else 0,
                min(x.forward for x in group),
                min(x.backward for x in group),
                min(x.replay for x in group),
                max(x.pack for x in group),
                max(size * x.d2h / x.size for x in group) if complete else 0,
                max(size * x.h2d / x.size for x in group) if complete else 0,
                min(x.post_qkv for x in group),
            )
        )
    return rows


class Policy:
    """Rank attention and MoE jointly, reserving both transfer directions."""

    def __init__(self, rows: list[Cost], gpu: int, host: int) -> None:
        self.rows = rows
        self.gpu, self.host = gpu, host
        self.active: set[int] = set()
        self.blocked: set[int] = set()
        self.clean = 0
        self.order = sorted(range(len(rows)), key=lambda i: -rows[i].score)
        self.has_windows = any(row.kind == "QSA" and row.post_qkv > 0 for row in rows)

    def can_stage(self, idx: int, *, after_qkv: bool = False, selected: set[int] | None = None) -> bool:
        # Time the copy against the subsequent QSA forward, even if that layer recomputes.
        selected = self.active if selected is None else selected
        for start in range(idx // 2 * 2 + 2, len(self.rows), 2):
            row = self.rows[start]
            if row.kind == "QSA":
                window = min(row.post_qkv, row.forward) if after_qkv else row.forward
                return 0 < self.rows[idx].d2h <= 0.8 * window
            # Only one staged write may be outstanding. Never skip another capture.
            if start in selected or start + 1 in selected:
                return False
        return False

    def fits(self, selected: set[int]) -> bool:
        seq = sorted(selected)
        if not seq:
            return True
        if len({i // 2 for i in seq}) < len(seq):
            return False
        rows = self.rows
        # Backward uses two equal reservations for the consumer and the next prefetch.
        sizes = [reservation(rows[i].size) for i in seq]
        if 2 * max(sizes) > self.gpu or sum(sizes) > self.host * 0.9:
            return False
        # An extra capture can push the preceding write out of attention and onto expert dispatch.
        if self.has_windows and any(not self.can_stage(i, selected=selected) for i in seq):
            return False
        # The decoder output hook starts the final prefetch before the tail layers replay.
        for i, j in zip(seq, [*seq[1:], len(rows)], strict=True):
            # Both choices pack at layer exit. Charge only intervening work and the next layer.
            forward = sum(x.forward for x in rows[i // 2 * 2 + 2 : j // 2 * 2 + 2])
            # Previous block is prefetched from the next selected layer's output hook.
            # Exclude both boundary layers from the backward estimate.
            backward = sum(rows[k].backward for k in range(i // 2 * 2 + 2, j // 2 * 2, 2))
            if rows[i].d2h > 0.8 * forward or rows[i].h2d > 0.8 * backward:
                return False
        return True

    def grow(self) -> bool:
        for i in self.order:
            c = self.rows[i]
            if i in self.active or i in self.blocked or c.score <= 0 or c.kind not in ("QSA", "GDN", "MoE"):
                continue
            if self.fits(self.active | {i}):
                self.active.add(i)
                return True
        return False

    def seed(self) -> None:
        while self.grow():
            pass

    def observe(self, peers: list) -> None:
        missed = set().union(*(m for _, m in peers))
        worst = max((sum(t for t, _ in w.values()) for w, _ in peers), default=0)
        peaks = {i: max((w.get(i, (0, 0))[1] for w, _ in peers), default=0) for i in self.active}
        self.feedback(worst, peaks, missed)

    def feedback(self, total: float, peaks: dict[int, float], missed: set[int]) -> None:
        bad = self.active & (missed | {i for i, peak in peaks.items() if peak > 0.1})
        if total > 1 and not bad and self.active:
            bad.add(min(self.active, key=lambda i: (self.rows[i].score, i)))
        if bad:
            self.blocked.update(bad)
            self.active.difference_update(bad)
            # Removing the last item can only shorten the CPU live set. Revalidate spacing too.
            while self.active and not self.fits(self.active):
                self.active.remove(min(self.active, key=lambda i: (self.rows[i].score, i)))
            self.clean = 0
        else:
            self.clean += 1
            if self.clean >= 2:
                self.grow()
                self.clean = 0
