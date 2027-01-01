# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU-only greedy trial and length balancing for one disjoint window."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate, islice
from typing import NamedTuple


@dataclass(frozen=True)
class PackingPlan:
    window_docs: int = 1000

    def __post_init__(self) -> None:
        if type(self.window_docs) is not int or self.window_docs <= 0:
            raise ValueError("--greedy-fill-packing-window must be a positive integer")


@dataclass(frozen=True)
class PackingBudget:
    hard_limit: int
    alignment: int = 1

    def __post_init__(self) -> None:
        if type(self.hard_limit) is not int or self.hard_limit < 1:
            raise ValueError("Invalid physical packing limit")
        if type(self.alignment) is not int or not 1 <= self.alignment <= self.hard_limit:
            raise ValueError("Invalid document alignment")


class SealedPack(NamedTuple):
    ids: tuple[int, ...]
    offsets: tuple[int, ...]
    physical_tokens: int

    @property
    def valid_tokens(self) -> int:
        return self.offsets[-1]


def _trial(sizes: list[int], limit: int) -> list[list[int]]:
    left = sorted((n, i) for i, n in enumerate(sizes))
    groups = []
    while left:
        group = []
        room = limit
        while left:
            j = bisect_right(left, (room, len(sizes)))
            if not j:
                break
            size, index = left.pop(j - 1)
            room -= size
            group.append(index)
        groups.append(group)
    return groups


def _to_mean(sizes: list[int], indices: list[int], count: int, limit: int) -> list[list[int]] | None:
    """Fit the remaining mean without floating point or changing the number of packs."""
    left = sorted((sizes[i], i) for i in indices)
    total = sum(sizes[i] for i in indices)
    groups = []
    for n in range(count, 0, -1):
        if len(left) < n or total > n * limit:
            return None
        used, index = left.pop()
        group = [index]
        while len(left) >= n and n * used < total:
            gap = total - n * used
            j = bisect_right(left, (gap // n, len(sizes)))
            distance = gap - (n * left[j - 1][0] if j else 0)
            must_add = not j and total - used > (n - 1) * limit
            if j < len(left) and used + left[j][0] <= limit and (n * left[j][0] - gap < distance or must_add):
                j += 1
            if not j:
                break
            size, index = left.pop(j - 1)
            used += size
            group.append(index)
        total -= used
        if total > (n - 1) * limit or used > limit:
            return None
        groups.append(group)
    return groups if not left else None


def _balance(sizes: list[int], limit: int) -> list[list[int]]:
    groups = _trial(sizes, limit)
    initial = [sum(sizes[i] for i in p) for p in groups]
    count = len(groups)
    while count > 1:
        indices = [i for p in groups[-count:] for i in p]
        candidate = _to_mean(sizes, indices, count, limit)
        if candidate:
            lengths = [sum(sizes[i] for i in p) for p in candidate]
            lo, hi = min(initial[-count:]), max(initial[-count:])
            if min(lengths) >= lo and max(lengths) <= hi and max(lengths) - min(lengths) < hi - lo:
                return groups[:-count] + candidate
        count //= 2
    return groups


def greedy_fill(window: Sequence[tuple[int, int]], budget: PackingBudget) -> Iterator[SealedPack]:
    """Balance physical lengths and retain logical offsets for labels and attention."""
    align = budget.alignment
    seen = set()
    sizes = []
    for identity, length in window:
        if type(identity) is not int or identity in seen:
            raise ValueError(f"Invalid or duplicate document ID {identity}")
        seen.add(identity)
        if type(length) is not int or not 0 < length <= budget.hard_limit // align * align:
            raise ValueError(f"Document {identity} exceeds capacity after alignment or has invalid length: {length}")
        sizes.append((length + align - 1) // align * align)
    for group in _balance(sizes, budget.hard_limit):
        yield SealedPack(
            tuple(window[i][0] for i in group),
            tuple(accumulate((window[i][1] for i in group), initial=0)),
            sum(sizes[i] for i in group),
        )


def iter_packs(documents: Iterable[tuple[int, int]], plan: PackingPlan, budget: PackingBudget) -> Iterator[SealedPack]:
    source = iter(documents)
    while window := list(islice(source, plan.window_docs)):
        yield from greedy_fill(window, budget)
