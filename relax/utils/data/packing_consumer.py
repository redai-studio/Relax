# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU admission, scheduling and commit boundaries for already sealed documents."""

import hashlib
import json
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import islice

from relax.utils.data.greedy_packing import PackingBudget, PackingPlan, SealedPack, greedy_fill, iter_packs


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class ConsumptionPlan:
    domain: str
    update_id: int
    ranks: tuple[tuple[SealedPack, ...], ...]

    @property
    def digest(self) -> str:
        return _digest((self.domain, self.update_id, self.ranks))

    @property
    def lengths(self) -> dict[int, int]:
        return {
            identity: end - start
            for rank in self.ranks
            for pack in rank
            for identity, start, end in zip(pack.ids, pack.offsets, pack.offsets[1:])
        }

    @property
    def loads(self) -> tuple[int, ...]:
        return tuple(sum(pack.physical_tokens for pack in rank) for rank in self.ranks)


def _assign(packs: Sequence[SealedPack], loads: Sequence[int], domain: str, update: int) -> ConsumptionPlan:
    """Place heavier packs on lighter ranks within each already grouped round."""
    dp = len(loads)
    ranks = [[] for _ in loads]
    totals = list(loads)
    for start in range(0, len(packs), dp):
        group = packs[start : start + dp]
        order = list(range(dp))
        group = sorted(group, key=lambda p: -p.physical_tokens)
        order.sort(key=totals.__getitem__)
        for rank, pack in zip(order, group, strict=True):
            ranks[rank].append(pack)
            totals[rank] += pack.physical_tokens
    return ConsumptionPlan(domain, update, tuple(tuple(row) for row in ranks))


class PackingStream:
    """Consume a single ordered SFT domain, irrespective of its source batch sizes.

    The input starts at source_cursor on resume. Ordinals refer to the original
    encoded rows. Retain or reload those rows until commit. Neither the source
    iterator nor tensors are part of the planner checkpoint.
    """

    def __init__(self, plan: PackingPlan, budget: PackingBudget, *, domain: str, dp_size: int, update_rounds: int):
        if (
            not domain
            or type(dp_size) is not int
            or dp_size < 1
            or type(update_rounds) is not int
            or update_rounds < 1
        ):
            raise ValueError("A domain, positive DP size and explicit positive update_rounds are required")
        self.plan, self.budget, self.domain = plan, budget, domain
        self._count = dp_size * update_rounds
        self._loads = (0,) * dp_size
        self.source_cursor = self.committed_docs = self.update_id = 0
        self._queue: deque[SealedPack] = deque()
        self._in_flight: ConsumptionPlan | None = None
        self._last_digest: str | None = None

    @property
    def pending(self) -> tuple[SealedPack, ...]:
        """Includes issued but not yet acknowledged packs."""
        return tuple(self._queue)

    def _issue(self) -> ConsumptionPlan:
        return _assign(list(islice(self._queue, self._count)), self._loads, self.domain, self.update_id)

    @property
    def ready(self) -> bool:
        return len(self._queue) >= self._count

    def enqueue_window(self, lengths: Sequence[int]) -> None:
        """Seal one complete window, possibly short at the end of a source epoch."""
        if self.ready or not 0 < len(lengths) <= self.plan.window_docs:
            raise ValueError("Drain ready updates before enqueuing a nonempty bounded window")
        window = list(enumerate(lengths, self.source_cursor))
        packs = list(greedy_fill(window, self.budget))
        self._queue.extend(packs)
        # Only sort the oldest complete prefix. Never leave an old short pack behind.
        cut = len(self._queue) // self._count * self._count
        if cut:
            combined = list(self._queue)
            combined[:cut] = sorted(combined[:cut], key=lambda pack: pack.physical_tokens)
            self._queue = deque(combined)
        self.source_cursor += len(lengths)

    def peek(self, source: Iterator[int]) -> ConsumptionPlan | None:
        """Read complete windows until an update is ready. Retry returns the same update.

        Pass the same iterator between calls. Exhaustion closes the domain. This
        backend has no authorized zero-weight slots, so keep an incomplete final
        update in the checkpoint and signal the caller instead of dropping it.
        """
        if self._in_flight is not None:
            return self._in_flight
        if iter(source) is not source:
            raise TypeError("Pass a persistent iterator of document lengths")
        while len(self._queue) < self._count:
            window = list(islice(source, self.plan.window_docs))
            if not window:
                if self._queue:
                    raise ValueError("Incomplete final update: checkpoint pending packs before stopping")
                return None
            self.enqueue_window(window)
        self._in_flight = self._issue()
        return self._in_flight

    def commit(self, digest: str) -> None:
        """Call only after successful optimizer completion. The latest ack may be retried."""
        if self._last_digest is not None and digest == self._last_digest:
            return
        if self._in_flight is None or self._in_flight.digest != digest:
            raise ValueError("No matching in-flight packing update")
        self._loads = tuple(a + b for a, b in zip(self._loads, self._in_flight.loads))
        for _ in range(self._count):
            self.committed_docs += len(self._queue.popleft().ids)
        self.update_id += 1
        self._last_digest, self._in_flight = digest, None

    def _geometry(self) -> tuple:
        return self.domain, asdict(self.plan), asdict(self.budget), len(self._loads), self._count

    def state_dict(self) -> dict:
        state = dict(
            version=1,
            geometry=self._geometry(),
            cursor=self.source_cursor,
            committed=self.committed_docs,
            update=self.update_id,
            loads=self._loads,
            pending=self.pending,
            issued=self._in_flight.digest if self._in_flight else None,
            last=self._last_digest,
        )
        return {"state": state, "checksum": _digest(state)}

    def load_state_dict(self, checkpoint: Mapping) -> None:
        state = checkpoint["state"]
        if state["version"] != 1 or checkpoint["checksum"] != _digest(state):
            raise ValueError("Corrupt packing checkpoint")
        if _digest(state["geometry"]) != _digest(self._geometry()):
            raise ValueError("Packing domain, geometry or configuration changed")
        self._queue = deque(SealedPack(tuple(ids), tuple(offsets), n) for ids, offsets, n in state["pending"])
        self.source_cursor, self.committed_docs = state["cursor"], state["committed"]
        self._loads, self.update_id, self._last_digest = tuple(state["loads"]), state["update"], state["last"]
        self._in_flight = self._issue() if state["issued"] else None
        if self._in_flight and self._in_flight.digest != state["issued"]:
            raise ValueError("Cannot reproduce in-flight update")


def plan_rollout(
    lengths: Mapping[int, int],
    versions: Mapping[int, str],
    plan: PackingPlan,
    budget: PackingBudget,
    *,
    version: str,
    dp_size: int,
    update_id: int,
) -> ConsumptionPlan:
    """Issue one complete, statistically ready RL cohort atomically, including all response groups."""
    if not lengths or not version or lengths.keys() != versions.keys() or any(v != version for v in versions.values()):
        raise ValueError("Expected one complete rollout identity set at the requested policy version")
    if type(dp_size) is not int or dp_size < 1 or type(update_id) is not int or update_id < 0:
        raise ValueError("Invalid rollout geometry")
    packs = list(iter_packs(lengths.items(), plan, budget))
    if len(packs) % dp_size:
        raise ValueError("Incomplete rollout: no safe tail round for this policy version")
    packs.sort(key=lambda p: p.physical_tokens)
    return _assign(packs, [0] * dp_size, version, update_id)
