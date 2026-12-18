# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Run against a patched FSDPTurbo checkout with its root on PYTHONPATH."""

import pytest
from fsdp_turbo.memory.swap_optimizer.swap_optimizer import _D2HWindow


class _Event:
    def __init__(self) -> None:
        self.waited = False

    def synchronize(self) -> None:
        assert not self.waited
        self.waited = True


class _Stream:
    def __init__(self) -> None:
        self.events = []

    def record_event(self) -> _Event:
        event = _Event()
        self.events.append(event)
        return event


@pytest.mark.parametrize("limit", [1, 2, 4])
def test_fifo_retains_only_the_unfinished_tail_across_steps(limit: int) -> None:
    window = _D2HWindow(limit)
    stream = _Stream()
    for chunks in (3, 0, 5):
        for _ in range(chunks):
            window.record(stream)
            retired = max(0, len(stream.events) - limit + 1)
            assert all(event.waited for event in stream.events[:retired])
            assert not any(event.waited for event in stream.events[retired:])
            assert list(window.pending) == stream.events[retired:]


def test_negative_limit_is_invalid() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        _D2HWindow(-1)
