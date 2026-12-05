# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from relax.agentic.startup_metrics import FirstRequestMetrics, aggregate_first_request_metrics
from relax.utils.metrics.adapters.clearml import _ClearMLAdapter


def test_startup_window_preserves_pending_age_and_separates_timeouts_and_eval():
    now = 100.0
    observer = FirstRequestMetrics(clock=lambda: now)
    observer.start("ready", "train")
    observer.start("waiting", "train")
    observer.start("timed-out", "train")
    observer.start("eval", "eval")
    now = 112.0
    observer.arrive("ready")
    observer.arrive("ready")  # A later model turn must not count a second startup.
    observer.arrive("eval")
    now = 1900.0
    observer.timeout("timed-out")
    snapshot = observer.snapshot("train", reset=True)
    assert snapshot == {
        "latencies_s": [12.0],
        "ready_count": 1,
        "timeout_count": 1,
        "sample_dropped_count": 0,
        "waiting_count": 1,
        "waiting_max_s": 1800.0,
    }
    now = 1905.0
    assert observer.snapshot("train")["waiting_max_s"] == 1805.0
    assert observer.snapshot("train")["ready_count"] == 0
    assert observer.snapshot("train")["timeout_count"] == 0
    assert observer.snapshot("eval")["latencies_s"] == [12.0]
    observer.discard("waiting")
    assert observer.snapshot("train")["waiting_count"] == 0


def test_global_startup_quantiles_merge_samples_and_reach_clearml_agentic_category():
    # Three observations on one Shard and one on another: averaging Shard
    # medians would give 25 rather than the correct global median of 15.
    snapshots = []
    for durations in ([0.0, 10.0, 20.0], [40.0]):
        now = 0.0
        observer = FirstRequestMetrics(clock=lambda: now)
        for index, duration in enumerate(durations):
            now = 0.0
            observer.start(str(index), "train")
            now = duration
            observer.arrive(str(index))
        snapshots.append(observer.snapshot("train"))
    metrics = aggregate_first_request_metrics(snapshots)
    prefix = "agentic/startup/first_ir_latency_s_"
    assert metrics[prefix + "mean"] == 17.5
    assert metrics[prefix + "p50"] == 15.0
    assert metrics[prefix + "p95"] == pytest.approx(37.0)
    assert metrics[prefix + "max"] == 40.0

    logger = Mock()
    adapter = object.__new__(_ClearMLAdapter)
    adapter._task = SimpleNamespace(get_logger=lambda: logger)
    adapter.log({prefix + "p95": metrics[prefix + "p95"]}, step=39)
    assert logger.report_scalar.call_args_list == [
        call(title="agentic", series="startup/first_ir_latency_s_p95", value=pytest.approx(37.0), iteration=39)
    ]


def test_startup_sample_storage_is_bounded_and_empty_windows_do_not_claim_zero_latency():
    now = 0.0
    observer = FirstRequestMetrics(clock=lambda: now, capacity=2)
    for index, duration in enumerate((1.0, 2.0, 9.0)):
        now = 0.0
        observer.start(str(index), "train")
        now = duration
        observer.arrive(str(index))
    snapshot = observer.snapshot("train", reset=True)
    assert snapshot["latencies_s"] == [2.0, 9.0]
    assert snapshot["ready_count"] == 3
    assert snapshot["sample_dropped_count"] == 1
    empty = aggregate_first_request_metrics([observer.snapshot("train")])
    assert empty["agentic/startup/first_ir_ready_count"] == 0
    assert not any("latency_s_" in key for key in empty)


def test_cursor_read_survives_lost_delivery_and_handles_retirement_and_observer_restart():
    now = 0.0
    observer = FirstRequestMetrics(clock=lambda: now, capacity=2)
    observer.start("a", "eval-a")
    now = 1.0
    observer.arrive("a")
    observer.read("eval-a")  # RPC computed a reply, but the consumer never received it.
    observer.start("b", "eval-a")
    now = 3.0
    observer.arrive("b")
    delivered = observer.read("eval-a")
    assert delivered["ready_count"] == 2 and delivered["latencies_s"] == [1.0, 2.0]
    assert observer.read("eval-a", delivered["cursor"])["ready_count"] == 0
    observer.start("waiting", "eval-a")
    observer.retire("eval-a")
    observer.start("late", "eval-a")
    observer.arrive("late")
    retired = observer.read("eval-a", delivered["cursor"])
    assert retired["ready_count"] == retired["waiting_count"] == 0
    replacement = FirstRequestMetrics(clock=lambda: now)
    replacement.start("new", "eval-a")
    now = 4.0
    replacement.arrive("new")
    assert replacement.read("eval-a", delivered["cursor"])["ready_count"] == 1
