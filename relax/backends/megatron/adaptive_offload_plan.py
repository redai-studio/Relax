# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Global activation scheduling on the PP1 forward and reverse timelines."""

from __future__ import annotations

from collections import Counter, deque
from typing import NamedTuple


Key = tuple[int, str]
MIB = 1 << 20


def resident_gain(mib: float, replay_ms: float, *, copies: int = 2) -> float:
    """Saved compute after device-local staging."""
    return replay_ms - copies * mib / 2500


def net_gain(mib: float, replay_ms: float, speeds: tuple[float, float], *, copies: int = 2) -> float:
    """Use the same measured cost screen in training and offline trace
    replay."""
    gain = resident_gain(mib, replay_ms, copies=copies)
    return gain if gain > 0.05 * mib * sum(speeds) else 0.0


class Candidate(NamedTuple):
    size: int  # bytes, including alignment
    gain: float  # net ms after staging overhead
    slack: float  # ms from production to the first replay
    replay: float  # ms removed from the backward timeline
    resident_gain: float = 0.0  # Can be positive even below the CPU transfer threshold.


class Schedule(NamedTuple):
    plan: dict[Key, int]
    trigger: dict[int, int]
    offsets: dict[int, int]


def _fits_forward(items: list[Candidate], gpu: int, rate: float) -> bool:
    """Replay FIFO writes in production order, including ring wrap padding."""
    pending = deque()
    tail = 0
    done = float("-inf")
    for c in items:
        now = -c.slack * 0.85
        while pending and pending[0][0] <= now:
            pending.popleft()
        if not pending:
            tail = 0
        if tail % gpu + c.size > gpu:
            tail += gpu - tail % gpu
        head = pending[0][1] if pending else tail
        end = tail + c.size
        if end - head > gpu:
            return False
        done = max(now, done) + rate * c.size / MIB + 0.015
        if done > 0:
            return False
        pending.append((done, tail))
        tail = end
    return True


def _schedule(
    selected: dict[Key, Candidate], gaps: list[float], speeds: tuple[float, float], gpu: int, width: int
) -> Schedule | None:
    ordered = sorted(selected, key=lambda key: (-selected[key].slack, key))
    if not _fits_forward([selected[key] for key in ordered], gpu, speeds[0]):
        return None

    plan = {key: (key[0] - 1) // width for key in ordered}
    sizes, saved = Counter(), Counter()
    for key, group in plan.items():
        sizes[group] += selected[key].size
        saved[group] += selected[key].replay

    # Entry to the next checkpoint releases the preceding checkpoint's readers.
    # Account for the fact that skipping replay shortens the prefetch lead time.
    deadline = [0.0] * len(gaps)
    for g in range(len(gaps) - 1, 0, -1):
        deadline[g - 1] = deadline[g] + 0.85 * max(0.0, gaps[g] - saved[g])

    # Schedule backwards from each deadline on a single H2D stream. Multiple
    # transfers may share a launch boundary, in descending checkpoint order.
    trigger = {}
    latest = float("inf")
    for g in sorted(sizes):
        latest = min(latest, deadline[g]) - speeds[1] * sizes[g] / MIB - 0.015
        start = g + 1
        while start < len(gaps) and deadline[start] > latest:
            start += 1
        if start >= len(gaps):
            return None
        trigger[g] = start

    # A group occupies one contiguous span from launch through its full
    # backward. Spans are reused only after the consumer has retired.
    offsets = {}
    for g in sorted(sizes, reverse=True):
        pos = 0
        for a, b in sorted((x, x + sizes[h]) for h, x in offsets.items() if h <= trigger[g]):
            if pos + sizes[g] <= a:
                break
            pos = b
        if pos + sizes[g] > gpu:
            return None
        offsets[g] = pos
    return Schedule(plan, trigger, offsets)


def _merge(left: dict, right: dict, capacity: int) -> dict:
    """Keep only placements with strictly improving saved time as byte cost
    increases."""
    states = {}
    for a, (x, u) in left.items():
        for b, (y, v) in right.items():
            n = a + b
            if n <= capacity and (n not in states or x + y > states[n][0]):
                states[n] = (x + y, u + v)
    best = -1
    result = {}
    for n in sorted(states):
        if states[n][0] > best:
            best = states[n][0]
            result[n] = states[n]
    return result


def choose(
    costs: dict[Key, Candidate], gaps: list[float], speeds: tuple[float, float], gpu: int, host: int, width: int = 1
) -> Schedule:
    """Prefer saved time per byte, checking both complete timelines on
    admission."""
    if gpu <= 0 or host <= 0 or width <= 0 or min(speeds) <= 0:
        return Schedule({}, {}, {})
    # The final checkpoint has no earlier replay in which to hide its prefetch.
    candidates = {
        k: c
        for k, c in costs.items()
        if 0 < k[0] <= (len(gaps) - 1) * width and c.size > 0 and c.gain > 0 and c.slack > 0
    }
    if sum(c.size for c in candidates.values()) <= host:
        full = _schedule(candidates, gaps, speeds, gpu, width)
        if full is not None:
            return full

    else:
        # Only solve the host knapsack when pinned storage actually binds.
        states = {0: (0.0, ())}
        for key, c in sorted(candidates.items()):
            states = _merge(states, {0: (0.0, ()), c.size: (c.gain, (key,))}, host)
        best = max(states.values(), key=lambda row: row[0])[1]
        full = _schedule({k: costs[k] for k in best}, gaps, speeds, gpu, width)
        if full is not None:
            return full

    def admit(order: list[Key]) -> Schedule:
        selected = {}
        result = Schedule({}, {}, {})
        remaining = host
        for key in order:
            if costs[key].size > remaining:
                continue
            selected[key] = costs[key]
            trial = _schedule(selected, gaps, speeds, gpu, width)
            if trial is None:
                del selected[key]
            else:
                remaining -= costs[key].size
                result = trial
        return result

    # A large high-value kernel can otherwise be crowded out by tiny copies.
    dense = admit(sorted(candidates, key=lambda k: (-costs[k].gain / costs[k].size, k)))
    large = admit(sorted(candidates, key=lambda k: (-costs[k].gain, k)))
    return max((dense, large), key=lambda trial: sum(costs[k].gain for k in trial.plan))


def choose_tiers(
    costs: dict[Key, Candidate],
    gaps: list[float],
    speeds: tuple[float, float],
    ring: int,
    host: int,
    resident: int,
    width: int = 1,
) -> tuple[Schedule, dict[Key, int]]:
    """Keep profitable DMA coverage. Spend HBM on additional avoided replay.

    With PP1 every saved output can be live at the forward/backward boundary.
    Resident offsets are therefore disjoint for the entire microbatch.
    """
    dma = choose(costs, gaps, speeds, ring, host, width)
    if resident <= 0:
        return dma, {}
    transfers = {key: costs[key] for key in dma.plan}
    available = {
        key: c
        for key, c in costs.items()
        if key not in transfers and 0 < key[0] <= len(gaps) * width and 0 < c.size <= resident and c.resident_gain > 0
    }
    offsets: dict[Key, int] = {}
    remaining = list(gaps)
    end = 0

    for key, item in sorted(
        available.items(), key=lambda kv: (-kv[1].resident_gain / kv[1].size, -kv[1].resident_gain, kv[0])
    ):
        if end + item.size > resident:
            continue
        # Skipping replay shortens the time other layers have to prefetch.
        trial = remaining.copy()
        trial[(key[0] - 1) // width] -= item.replay
        updated = _schedule(transfers, trial, speeds, ring, width)
        if updated is None:
            continue
        dma, remaining = updated, trial
        offsets[key] = end
        end += item.size
    return dma, offsets
