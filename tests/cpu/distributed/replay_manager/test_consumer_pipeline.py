# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from relax.distributed.replay_manager._consumer_pipeline import OrderedPrefetch


def test_ready_lookahead_is_bounded_ordered_and_fresh_across_passes():
    sources = [SimpleNamespace(index=i) for i in range(3)]
    second_entered, unblock = Event(), Event()
    calls = [0, 0, 0]

    def load(source):
        calls[source.index] += 1
        if source.index == 1 and calls[1] == 1:
            second_entered.set()
            assert unblock.wait(5)
        return np.array([source.index, calls[source.index]])

    pipeline = OrderedPrefetch(sources, load, size_of=lambda source: 16, capacity_bytes=32)
    try:
        assert second_entered.wait(5)
        # First result is consumable while the second transfer is blocked.
        first = pipeline.take(sources[0])
        np.testing.assert_array_equal(first, [0, 1])
        first[:] = -1
        with pytest.raises(RuntimeError, match="order changed"):
            pipeline.take(sources[0])
        unblock.set()
        np.testing.assert_array_equal(pipeline.take(sources[1]), [1, 1])
        np.testing.assert_array_equal(pipeline.take(sources[2]), [2, 1])
        for source in sources:
            np.testing.assert_array_equal(pipeline.take(source), [source.index, 2])
        assert pipeline.peak_bytes <= 32
        assert pipeline.reserved_bytes == 0
    finally:
        unblock.set()
        pipeline.close()


def test_ready_lookahead_propagates_unconsumed_background_failure_on_close():
    sources = [SimpleNamespace(index=i) for i in range(2)]

    def load(source):
        if source.index == 1:
            raise RuntimeError("background body read failed")
        return np.array([4, 7])

    pipeline = OrderedPrefetch(sources, load, size_of=lambda source: 16, capacity_bytes=32)
    np.testing.assert_array_equal(pipeline.take(sources[0]), [4, 7])
    with pytest.raises(RuntimeError, match="background body read failed"):
        pipeline.close()
    assert pipeline.closed and pipeline.reserved_bytes == 0
    pipeline.close()


def test_ready_budget_uses_per_source_sizes_and_source_count():
    sources = [SimpleNamespace(size=size) for size in (3, 5, 7)]
    pipeline = OrderedPrefetch(
        sources,
        lambda source: source.size,
        size_of=lambda source: source.size,
        capacity_bytes=10,
        max_sources=2,
    )
    try:
        assert pipeline.reserved_bytes == 8
        assert pipeline.peak_sources == 2
        for source in sources:
            assert pipeline.take(source) == source.size
        assert pipeline.peak_bytes <= 10
        assert pipeline.peak_sources <= 2

    finally:
        pipeline.close()


def test_ready_budget_rejects_oversize_source_before_starting_worker():
    with pytest.raises(BufferError, match="budget"):
        OrderedPrefetch([11], lambda source: source, size_of=lambda source: source, capacity_bytes=10)
