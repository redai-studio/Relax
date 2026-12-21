# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""PP1 admission across overlapping QSA regions and individual operations."""

from collections import defaultdict


Key = tuple[int, str]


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


def choose(costs: dict[Key, tuple[int, float]], windows: list[int], host: int) -> tuple:
    """Maximize net replay ms within the copy windows and shared pinned cap.

    Each window has one QSA at most. Whole attention displaces core, qin and
    qout. S43 checkpoints the sibling MoE separately, so it can use verified
    fine entries.
    """
    empty = {0: (0.0, ())}
    groups = defaultdict(list)
    for key, (n, ms) in costs.items():
        if 0 <= key[0] // 4 < len(windows) and ms > 0 and 0 < n <= windows[key[0] // 4]:
            groups[key[0] // 4].append((key, n, ms))
    combined = empty
    bids = {}
    for w, items in sorted(groups.items()):
        fine = rest = empty
        whole = None
        for key, n, ms in sorted(items, key=lambda x: -x[2] / x[1]):
            if key[1] == "whole":
                whole = (n, ms, key)
                continue
            item = {0: (0.0, ()), n: (ms, (key,))}
            if key[1] in ("core", "qin", "qout"):
                fine = _merge(fine, item, windows[w])
            else:
                rest = _merge(rest, item, windows[w])
        bids[w] = (round(max(x[0] for x in fine.values()), 4), round(whole[1], 4) if whole else None)
        if whole:
            n, ms, key = whole
            if n not in fine or ms > fine[n][0]:
                fine[n] = (ms, (key,))
        options = _merge(fine, rest, windows[w])
        combined = _merge(combined, options, host)
    ms, keys = max(combined.values(), key=lambda row: row[0])
    return set(keys), ms, bids
