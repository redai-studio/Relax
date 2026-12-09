# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One bounded CPU-only encoded read, admitted and consumed by the model
thread.

The caller owns layout validation, transport selection and reader leases. It
must drain before releasing a participating reader. Workers only invoke the CPU
loader; GPU transfers and cache publication stay on the model thread.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class _EncodedWindow:
    owner: object
    keys: tuple[str, ...]
    reserved_bytes: int
    future: Future[list[Any]]
    batches: tuple[tuple[tuple[str, ...], Future[list[Any]]], ...] = ()
    consumed: set[str] = field(default_factory=set)


class _EncodedReadAhead:
    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes < 0:
            raise ValueError("Encoded prefetch capacity must be nonnegative")
        self.capacity_bytes = capacity_bytes
        self.pending: _EncodedWindow | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False

    @property
    def reserved_bytes(self) -> int:
        return self.pending.reserved_bytes if self.pending is not None else 0

    def schedule(
        self,
        owner: object,
        keys: tuple[str, ...],
        reserved_bytes: int,
        loader: Callable[[], list[Any]],
    ) -> bool:
        if self._closed:
            raise RuntimeError("Encoded read-ahead is closed")
        if not isinstance(keys, tuple) or not keys or len(set(keys)) != len(keys) or reserved_bytes <= 0:
            raise ValueError("Encoded prefetch requires unique keys and a positive byte reservation")
        if self.pending is not None or reserved_bytes > self.capacity_bytes:
            return False
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-encoded-read")

        def load() -> list[Any]:
            import numpy as np

            values = loader()
            if any(not isinstance(value, np.ndarray) for value in values):
                del values
                raise ValueError("Encoded CPU prefetch requires NumPy bodies")
            if sum(value.nbytes for value in values) > reserved_bytes:
                # Do not retain an oversized payload in the exception's frame.
                del values
                raise ValueError("Encoded CPU prefetch body exceeds its byte reservation")
            return values

        future = self._executor.submit(load)
        self.pending = _EncodedWindow(owner, keys, reserved_bytes, future)
        return True

    def schedule_batches(
        self,
        owner: object,
        batches: tuple[tuple[tuple[str, ...], int], ...],
        loader: Callable[[tuple[str, ...]], list[Any]],
    ) -> bool:
        """Overlap a bounded layer using independently ready transport batches.

        The complete reservation remains charged until finish/drain, including
        buffers retained by completed futures. Only one window may be live.
        """
        if self._closed:
            raise RuntimeError("Encoded read-ahead is closed")
        keys = tuple(key for batch, _ in batches for key in batch)
        reserved = sum(size for _, size in batches)
        if not keys or len(set(keys)) != len(keys) or any(not batch or size <= 0 for batch, size in batches):
            raise ValueError("Encoded prefetch requires unique keys and positive batch reservations")
        if self.pending is not None or reserved > self.capacity_bytes:
            return False
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-encoded-read")
        ready = tuple((batch, Future()) for batch, _ in batches)

        def load() -> list[Any]:
            import numpy as np

            # Do not duplicate body ownership in an aggregate result. Each
            # ready future owns just its transport batch until window drain.
            try:
                for (batch, size), (_, future) in zip(batches, ready, strict=True):
                    values = loader(batch)
                    if len(values) != len(batch) or any(not isinstance(value, np.ndarray) for value in values):
                        del values
                        raise ValueError("Encoded CPU prefetch returned invalid bodies")
                    if sum(value.nbytes for value in values) > size:
                        del values
                        raise ValueError("Encoded CPU prefetch body exceeds its byte reservation")
                    future.set_result(values)
                    del values
            except BaseException as error:
                for _, future in ready:
                    if not future.done():
                        future.set_exception(error)
                raise
            return []

        future = self._executor.submit(load)
        self.pending = _EncodedWindow(owner, keys, reserved, future, ready)
        return True

    def take_some(self, owner: object, keys: tuple[str, ...]) -> dict[str, Any]:
        """Consume matching keys without dropping later ready/in-flight
        batches."""
        window = self.pending
        if window is None or window.owner is not owner:
            return {}
        if window.future.done():
            window.future.result()  # A later failed batch invalidates warm hits too.
        wanted = set(keys) - window.consumed
        batches = window.batches or ((window.keys, window.future),)
        result = {}
        for batch, ready in batches:
            if not wanted.intersection(batch):
                continue
            values = ready.result()
            if len(values) != len(batch):
                raise ValueError("Encoded prefetch returned a missing body")
            for index, key in enumerate(batch):
                if key in wanted:
                    result[key] = values[index]
                    window.consumed.add(key)
                    # The caller owns this body now. Clear the ready future's
                    # reference while retaining the conservative reservation.
                    values[index] = None
        if window.future.done():
            window.future.result()
        if len(window.consumed) == len(window.keys):
            self.drain()
        return result

    def finish(self, owner: object) -> None:
        """Join an owner's remaining reads, including cache-hit/skipped
        keys."""
        if self.pending is not None and self.pending.owner is owner:
            self.drain()

    def take(self, owner: object, keys: tuple[str, ...]) -> list[Any] | None:
        window = self.pending
        if window is None or window.owner is not owner or window.keys != keys:
            return None
        try:
            if window.batches:
                values = [value for _, ready in window.batches for value in ready.result()]
                window.future.result()
                return values
            return window.future.result()
        finally:
            # A failed read cannot be retried from stale data or hold its lease
            # through a forgotten pending window.
            self.pending = None

    def drain(self) -> None:
        window = self.pending
        if window is not None:
            try:
                window.future.result()
            finally:
                self.pending = None

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.drain()
        finally:
            self._closed = True
            executor, self._executor = self._executor, None
            if executor is not None:
                executor.shutdown(wait=True)
