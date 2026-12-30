# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Tests for the async old-log-prob recompute timing reconciliation.

The wall-clock ``log_probs`` interval stops at kernel enqueue while the
forward tail still executes on the device; the pending tail is drained by
the sync points inside the restarted ``actor_train`` interval, inflating
``perf/actor_train_time`` and deflating ``perf/log_probs_time``. Device
events around the recompute measure the true span and
``_reconcile_log_probs_device_span`` moves the overflow back from
actor_train into log_probs once actor_train closes.
"""

import pytest
import torch

from relax.utils.timer import Timer


class _FakeEvent:
    """Stands in for an accelerator Event with a fixed host-side timestamp."""

    def __init__(self, ts_ms: float) -> None:
        self._ts_ms = ts_ms

    def record(self) -> None:
        return None

    def synchronize(self) -> None:
        return None

    def elapsed_time(self, other: "_FakeEvent") -> float:
        return other._ts_ms - self._ts_ms


@pytest.fixture(autouse=True)
def _clean_timer_singleton():
    timer = Timer()
    timer.reset()
    timer.start_time.clear()
    timer.records.clear()
    yield
    timer.reset()
    timer.start_time.clear()
    timer.records.clear()


def _make_actor():
    from relax.backends.fsdp_turbo.actor import FSDPTurboTrainRayActor

    return FSDPTurboTrainRayActor.__new__(FSDPTurboTrainRayActor)


def test_reconcile_moves_async_overflow_into_log_probs():
    # Device span 2.0s vs 0.5s wall-clock: the 1.5s tail drained inside the
    # restarted actor_train must move back. Dropping the add, flipping the
    # actor_train subtraction, or failing to clear the span (double count on
    # the next reconcile) all fail here.
    actor = _make_actor()
    actor._log_probs_device_span = (7, _FakeEvent(0.0), _FakeEvent(2000.0), 0.5)
    Timer().add("log_probs", 0.5)
    Timer().add("actor_train", 10.0)

    actor._reconcile_log_probs_device_span(7, 10.0)

    assert Timer().timers["log_probs"] == pytest.approx(2.0)
    assert Timer().timers["actor_train"] == pytest.approx(8.5)
    # The span is consumed: a second reconcile must not re-apply the overflow.
    actor._reconcile_log_probs_device_span(7, 10.0)
    assert Timer().timers["log_probs"] == pytest.approx(2.0)
    assert Timer().timers["actor_train"] == pytest.approx(8.5)


def test_reconcile_overflow_capped_at_closed_actor_train_interval():
    # The deduction can only come from the post-recompute segment: the
    # accumulated actor_train timer also holds the pre-recompute segment (the
    # 1s difference here), and capping at the accumulated total instead would
    # eat into it. The cap binds at exactly the just-closed interval, and the
    # overflow itself never drives actor_train negative (negative time would
    # poison perf/actor_train_tflops).
    actor = _make_actor()
    actor._log_probs_device_span = (7, _FakeEvent(0.0), _FakeEvent(100_000.0), 0.5)
    Timer().add("log_probs", 0.5)
    Timer().add("actor_train", 4.0)

    actor._reconcile_log_probs_device_span(7, 3.0)

    assert Timer().timers["log_probs"] == pytest.approx(3.5)
    assert Timer().timers["actor_train"] == pytest.approx(1.0)


def test_reconcile_without_overflow_keeps_timers_untouched():
    # The device finished inside the wall-clock window (events recorded but
    # the forward drained early): no adjustment may be applied.
    actor = _make_actor()
    actor._log_probs_device_span = (7, _FakeEvent(0.0), _FakeEvent(400.0), 0.5)
    Timer().add("log_probs", 0.5)
    Timer().add("actor_train", 10.0)

    actor._reconcile_log_probs_device_span(7, 10.0)

    assert Timer().timers["log_probs"] == pytest.approx(0.5)
    assert Timer().timers["actor_train"] == pytest.approx(10.0)


def test_reconcile_drops_span_from_a_previous_step():
    # A step that failed after the recompute (grpo_microbatch_loss raising,
    # worker reused after Actor.train returned success=False) leaves its
    # span behind; the next step must drop it instead of capping the old
    # overflow with its own actor_train interval.
    actor = _make_actor()
    actor._log_probs_device_span = (6, _FakeEvent(0.0), _FakeEvent(2000.0), 0.5)
    Timer().add("log_probs", 0.5)
    Timer().add("actor_train", 10.0)

    actor._reconcile_log_probs_device_span(7, 10.0)

    assert Timer().timers["log_probs"] == pytest.approx(0.5)
    assert Timer().timers["actor_train"] == pytest.approx(10.0)
    # Dropped, not deferred: even a reconcile carrying the stale span's own
    # step number (6) must find nothing left — a retained span would match
    # here and move the timers to 2.0/8.5.
    actor._reconcile_log_probs_device_span(6, 10.0)
    assert Timer().timers["log_probs"] == pytest.approx(0.5)
    assert Timer().timers["actor_train"] == pytest.approx(10.0)


def test_device_timing_event_is_none_on_cpu():
    # CPU steps never produce device events, so no span may be pending there
    # and reconcile must stay a no-op.
    from relax.backends.fsdp_turbo.actor import _device_timing_event

    assert _device_timing_event(torch.device("cpu")) is None


def test_train_actor_entry_drops_failed_step_residues(monkeypatch):
    # A step failing inside compute_rollout_log_probs already closed its
    # first actor_train segment into the accumulator (the recompute split)
    # and its log_probs interval; the failed step bypasses the perf logger's
    # read-and-reset, so the next step's entry must drop both residues.
    # Clearing only log_probs would bill the failed step's train segment
    # into the next step's perf/actor_train_time.
    from types import SimpleNamespace
    from unittest.mock import Mock

    from relax.backends.fsdp_turbo import actor as actor_mod

    monkeypatch.setattr(actor_mod, "make_current_torch_device", lambda: "cpu")
    monkeypatch.setattr(actor_mod, "is_sft_mode", lambda _: True)
    monkeypatch.setattr(actor_mod, "should_save_checkpoint", lambda *_: False)
    monkeypatch.setattr(actor_mod, "dist", Mock(is_initialized=lambda: True, get_rank=lambda: 1))
    trainer = _make_actor()
    trainer.args = SimpleNamespace(num_rollout=2, max_tokens_per_gpu=32, debug_train_only=False)
    trainer._manual_gc = None
    trainer._phase_offload = False
    trainer._turbo_profiler = Mock()
    trainer._turbo_memory_snapshot = Mock()
    trainer._aligned_microbatches = Mock(return_value=[[0]])
    trainer._mean_data_count = Mock(return_value=1)
    trainer._train_sft = Mock(return_value=({}, True))
    trainer.optimizer = Mock(param_groups=[{"lr": 0.0}])
    trainer.rollout_manager = None
    # The perf logger aggregates over Gloo, which this single-process test
    # never initializes; the entry guard under test runs long before it.
    trainer._log_rollout_and_perf = Mock()
    trainer._await_final_evaluation = Mock()
    Timer().add("actor_train", 5.0)
    Timer().add("log_probs", 1.0)

    trainer._train_actor(0, {"total_lengths": [1]})

    assert "log_probs" not in Timer().timers
    assert Timer().timers["actor_train"] < 5.0
