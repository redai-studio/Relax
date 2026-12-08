# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from relax.utils import memory_utils


PEAKS = {"device": "3", "peak_allocated_GB": 2.0, "peak_reserved_GB": 3.0}


@pytest.fixture
def allocator(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, Mock]:
    device = SimpleNamespace(
        current_device=lambda: 3,
        reset_peak_memory_stats=Mock(),
        max_memory_allocated=lambda _device: 2 * 1024**3,
        max_memory_reserved=lambda _device: 3 * 1024**3,
    )
    log = Mock()
    monkeypatch.setattr(memory_utils, "device_module", device)
    monkeypatch.setattr(memory_utils, "logger", log)
    return device, log


def test_log_step_peak_memory_records_event_deltas(allocator: tuple[SimpleNamespace, Mock]) -> None:
    device, log = allocator
    device.memory_stats = Mock(
        side_effect=[{"num_alloc_retries": 7, "num_ooms": 2}, {"num_alloc_retries": 9, "num_ooms": 2}]
    )

    with memory_utils.log_step_peak_memory(rollout_id=2, step=3, ranks={"global_rank": 27}):
        device.memory_stats.assert_called_once_with(3)

    device.reset_peak_memory_stats.assert_called_once_with(3)
    assert device.memory_stats.call_args_list == [call(3), call(3)]
    assert log.info.call_args.args[-3] == "complete"
    assert log.info.call_args.args[-1] == {
        **PEAKS,
        "num_alloc_retries_cumulative": 9,
        "num_alloc_retries_step_delta": 2,
        "num_ooms_cumulative": 2,
        "num_ooms_step_delta": 0,
    }


def test_log_step_peak_memory_records_failed_iteration(allocator: tuple[SimpleNamespace, Mock]) -> None:
    device, log = allocator
    device.memory_stats = Mock(
        side_effect=[{"num_alloc_retries": 0, "num_ooms": 0}, {"num_alloc_retries": 1, "num_ooms": 1}]
    )
    error = RuntimeError("training failed")

    with pytest.raises(RuntimeError) as raised:
        with memory_utils.log_step_peak_memory(rollout_id=2, step=3, ranks={"global_rank": 27}):
            raise error

    assert raised.value is error
    assert log.info.call_args.args[-3] == "failed"
    assert log.info.call_args.args[-1] == {
        **PEAKS,
        "num_alloc_retries_cumulative": 1,
        "num_alloc_retries_step_delta": 1,
        "num_ooms_cumulative": 1,
        "num_ooms_step_delta": 1,
    }


@pytest.mark.parametrize("stats", [None, [{}, {}], [NotImplementedError(), NotImplementedError()]])
def test_log_step_peak_memory_keeps_peaks_without_event_counts(
    allocator: tuple[SimpleNamespace, Mock], stats: list[dict[str, int] | Exception] | None
) -> None:
    device, log = allocator
    if stats is not None:
        device.memory_stats = Mock(side_effect=stats)

    with memory_utils.log_step_peak_memory(rollout_id=2, step=3, ranks={"global_rank": 27}):
        pass

    assert log.info.call_args.args[-1] == PEAKS


def test_log_step_peak_memory_omits_delta_without_valid_baseline(allocator: tuple[SimpleNamespace, Mock]) -> None:
    device, log = allocator
    device.memory_stats = Mock(side_effect=[{"num_alloc_retries": 7}, {"num_alloc_retries": 0, "num_ooms": 0}])

    with memory_utils.log_step_peak_memory(rollout_id=2, step=3, ranks={"global_rank": 27}):
        pass

    assert log.info.call_args.args[-1] == {**PEAKS, "num_alloc_retries_cumulative": 0, "num_ooms_cumulative": 0}
