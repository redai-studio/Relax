# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Per-engine admission with prefix placement.

No answer or score is cached.
"""

import asyncio
from array import array
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager
from hashlib import blake2b
from math import isfinite


# The 910C recipe uses 128-token KV pages. Only fingerprints survive a request.
_PAGE_TOKENS = 128


def _prefixes(tokens: Sequence[int]) -> Iterator[bytes]:
    """Hash complete KV pages before the final token."""
    token_array = array("I", tokens)
    block = _PAGE_TOKENS * token_array.itemsize
    buf = memoryview(token_array).cast("B")
    h = blake2b(digest_size=16)
    for end in range(block, len(buf), block):
        h.update(buf[end - block : end])
        yield h.digest()


class Admission:
    """Group requests already available on this event loop.

    One instance per engine.
    """

    def __init__(
        self,
        lanes: int = 8,
        limit: int = 256,
        refill: int = 183,
        initial_wait: float = 1.2,
        max_wait: float = 64.0,
        pages: int = 768,
        priority_prefix: str | None = None,
        balance_priority: bool = False,
    ) -> None:
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in (lanes, limit, refill, pages)):
            raise ValueError("GenRM lane, request and page counts must be integers")
        if not (0 < lanes <= refill <= limit and 0 <= initial_wait <= max_wait and isfinite(max_wait) and pages > 0):
            raise ValueError("Invalid GenRM admission limits")
        self.lanes = lanes
        self.limit = limit
        self.refill = refill
        self.initial_wait = initial_wait
        self.max_wait = max_wait
        self.pages = pages
        self.priority_prefix = bytes.fromhex(priority_prefix) if priority_prefix else None
        if self.priority_prefix is not None and len(self.priority_prefix) != 16:
            raise ValueError("Expected a 128-bit task template fingerprint")
        self.balance_priority = balance_priority
        self._history = [OrderedDict() for _ in range(lanes)]
        self._queue = deque()
        self._active = 0
        self._alarm = None
        self._due = None

    @property
    def idle(self) -> bool:
        return self._active == 0 and not self._queue

    def _prioritize(self, tokens: Sequence[int]) -> bool:
        # Only match the invariant template. An unknown or changed template stays in FIFO order.
        if self.priority_prefix is None or len(tokens) < _PAGE_TOKENS:
            return False
        return blake2b(array("I", tokens[:_PAGE_TOKENS]), digest_size=16).digest() == self.priority_prefix

    def _take(self, size: int) -> list:
        q = self._queue
        if not self.priority_prefix or len(q) <= size:
            window = []
            while q and len(window) < size:
                req = q.popleft()
                if not req[0].cancelled():
                    window.append(req)
            return window
        now = asyncio.get_running_loop().time()
        urgent, other = [], []
        for req in q:
            if req[0].cancelled():
                continue
            if now - req[2] >= self.max_wait or self._prioritize(req[1]):
                urgent.append(req)
            else:
                other.append(req)
        window = (urgent + other)[:size]
        chosen = {r[0] for r in window}
        # Preserve FIFO aging of everything still pending, including excess priority requests.
        self._queue = deque(r for r in q if not r[0].cancelled() and r[0] not in chosen)
        return window

    def _plan(self, window: list) -> list[tuple[asyncio.Future, int]]:
        lanes = self.lanes
        capacity = (len(window) + lanes - 1) // lanes
        # Estimate prefill work per window. Favor reusable pages while capping
        # the number of requests on each rank. The costs are in token units.
        groups = [[] for _ in range(lanes)]
        load = [0] * lanes
        priority = set()
        for future, tokens, _ in sorted(window, key=lambda row: -len(row[1])):
            keys = list(_prefixes(tokens))
            if self.balance_priority and self._prioritize(tokens):
                priority.add(future)

            def cost(lane: int) -> tuple[float, int, int, int]:
                seen = self._history[lane]
                shared = 0
                for key in keys:
                    if key not in seen:
                        break
                    shared += _PAGE_TOKENS
                return load[lane] - 1.4 * shared, len(groups[lane]), lane, shared

            _, _, lane, shared = min(cost(i) for i in range(lanes) if len(groups[i]) < capacity)
            groups[lane].append(future)
            # Reserve decode work for every request and extra room for long templates.
            load[lane] += len(tokens) - shared + 512
            if future in priority:
                load[lane] += 1536
            seen = self._history[lane]
            for key in keys:
                seen[key] = None
                seen.move_to_end(key)
            while len(seen) > self.pages:
                seen.popitem(last=False)

        if priority:
            for g in groups:
                g.sort(key=lambda f: f not in priority)
        return [(g[pos], lane) for pos in range(capacity) for lane, g in enumerate(groups) if pos < len(g)]

    def _arm(self) -> None:
        while self._queue and self._queue[0][0].cancelled():
            self._queue.popleft()
        if not self._queue or self._active >= self.limit:
            if self._alarm:
                self._alarm.cancel()
            self._alarm = self._due = None
            return
        loop = asyncio.get_running_loop()
        size = self.refill if self._active else self.limit
        # Coalesce the initial burst from its first arrival. During a refill,
        # wait for a quiet period or the oldest deadline while slots are free.
        free = self.limit - self._active
        oldest = self._queue[0][2]
        due = oldest + self.max_wait
        if free >= size:
            if len(self._queue) >= size:
                due = 0.0
            elif not self._active:
                due = min(due, oldest + self.initial_wait)
            else:
                due = min(due, self._queue[-1][2] + self.initial_wait)
        if self._due == due:
            return
        if self._alarm:
            self._alarm.cancel()
        self._due = due
        if due <= loop.time():
            self._alarm = loop.call_soon(self._dispatch)
        else:
            self._alarm = loop.call_at(due, self._dispatch)

    def _dispatch(self) -> None:
        self._alarm = self._due = None
        size = min(self.limit - self._active, self.refill if self._active else self.limit)
        window = self._take(size)
        if window:
            try:
                plan = self._plan(window)
            except Exception as exc:
                for future, _, _ in window:
                    future.set_exception(exc)
            else:
                self._active += len(plan)
                for future, lane in plan:
                    future.set_result(lane)
        self._arm()

    @asynccontextmanager
    async def admit(self, tokens: Sequence[int]) -> AsyncIterator[int]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._queue.append((future, tokens, loop.time()))
        self._arm()
        try:
            yield await future
        finally:
            # Includes cancellation after dispatch but before the coroutine wakes.
            if future.done() and not future.cancelled() and future.exception() is None:
                self._active -= 1
            self._arm()
