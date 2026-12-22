# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU tests for P1-E policy-aware async shadow scheduling and wait
breakdown."""

from __future__ import annotations

import unittest

from relax.utils.async_scheduling import (
    PartitionDelayBreakdown,
    PartitionWaitBottleneck,
    ShadowAction,
    ShadowSchedulerConfig,
    ShadowSchedulingController,
    ShadowWindowObservation,
    TrajectoryDriftSample,
    compute_normalized_ess,
    compute_robust_drift_score,
    replay_async_trace,
    summarize_drift_batch,
)


def _make_drift_summary(
    *,
    engine_diff: float,
    policy_diff: float,
    count: int = 8,
    include_same_version: bool = True,
    behavior_version: int = 10,
    consumer_version: int = 12,
):
    samples = []
    for i in range(count):
        rollout_lp = [-1.0, -1.2, -0.8, -1.5]
        train_b_lp = [v + engine_diff for v in rollout_lp]
        train_u_lp = [v + policy_diff for v in train_b_lp]
        samples.append(
            TrajectoryDriftSample(
                trajectory_id=f"traj_{i}",
                behavior_version=behavior_version,
                consumer_version=consumer_version,
                train_curr_logprobs=train_u_lp,
                rollout_logprobs=rollout_lp,
                loss_mask=[1, 1, 1, 0],
                train_behavior_logprobs=train_b_lp if include_same_version else None,
            )
        )
    return summarize_drift_batch(samples, clip_nats=2.0, zero_lag_total_baseline=0.05)


class TestAsyncShadowScheduling(unittest.TestCase):
    def test_robust_drift_clips_outliers_and_respects_mask(self) -> None:
        stat = compute_robust_drift_score(
            lhs_logprobs=[-1.0, 9.0, -2.0, float("nan")],
            rhs_logprobs=[-1.2, -1.0, -2.0, -1.0],
            loss_mask=[1, 1, 0, 1],
            clip_nats=2.0,
        )
        # Valid tokens: idx 0 (|0.2|), idx 1 (min(|10.0|, 2.0)=2.0). idx 2 masked; idx 3 non-finite.
        self.assertEqual(stat.valid_tokens, 2)
        self.assertEqual(stat.clipped_tokens, 1)
        self.assertEqual(stat.nonfinite_tokens, 1)
        self.assertAlmostEqual(stat.score, 1.1, places=6)
        self.assertAlmostEqual(stat.clip_fraction, 0.5, places=6)

    def test_normalized_ess_bounded_under_outlier(self) -> None:
        ness_clean = compute_normalized_ess([0.0, 0.0, 0.0, 0.0], clip_nats=2.0)
        self.assertAlmostEqual(ness_clean, 1.0, places=6)
        # Single huge log-ratio is clipped at 2.0 rather than collapsing ESS to 1/N.
        ness_outlier = compute_normalized_ess([0.0, 0.0, 0.0, 50.0], clip_nats=2.0)
        self.assertIsNotNone(ness_outlier)
        self.assertGreater(ness_outlier, 0.3)
        self.assertLessEqual(ness_outlier, 1.0)

    def test_partition_delay_breakdown_excludes_request_tail_and_weight_sync(self) -> None:
        req_tail = PartitionDelayBreakdown(
            partition_id="train_5",
            actor_wait_s=12.0,
            decode_s=10.0,
            reward_s=1.5,
            admission_wait_s=0.5,
        )
        self.assertEqual(req_tail.dominant_bottleneck(), PartitionWaitBottleneck.REQUEST_TAIL)
        self.assertFalse(req_tail.actionable_by_admission_window())

        ws_pause = PartitionDelayBreakdown(
            partition_id="train_6",
            actor_wait_s=8.0,
            weight_sync_s=7.0,
            admission_wait_s=1.0,
        )
        self.assertEqual(ws_pause.dominant_bottleneck(), PartitionWaitBottleneck.WEIGHT_SYNC)
        self.assertFalse(ws_pause.actionable_by_admission_window())

        throttled = PartitionDelayBreakdown(
            partition_id="train_7",
            actor_wait_s=4.0,
            admission_wait_s=3.5,
            decode_s=0.5,
        )
        self.assertEqual(throttled.dominant_bottleneck(), PartitionWaitBottleneck.ADMISSION_THROTTLE)
        self.assertTrue(throttled.actionable_by_admission_window())

    def test_engine_mismatch_spike_never_triggers_tightening(self) -> None:
        cfg = ShadowSchedulerConfig(user_max_staleness=4, tighten_streak=2, cooldown_windows=3)
        ctrl = ShadowSchedulingController(cfg)
        # High engine mismatch (0.50) even with high policy drift -> must stay static.
        drift = _make_drift_summary(engine_diff=0.50, policy_diff=0.40, count=8)
        for wid in range(5):
            dec = ctrl.observe(
                ShadowWindowObservation(
                    window_id=wid,
                    current_rollout_id=10 + wid,
                    active_partition_steps=[8 + wid],
                    drift=drift,
                )
            )
            self.assertEqual(dec.action, ShadowAction.STATIC_FALLBACK)
            self.assertIn("engine_mismatch_spike", dec.reason)
            self.assertEqual(dec.recommended_effective_staleness, 4)

    def test_missing_same_version_evidence_stays_static(self) -> None:
        cfg = ShadowSchedulerConfig(user_max_staleness=3, tighten_streak=1)
        ctrl = ShadowSchedulingController(cfg)
        drift = _make_drift_summary(engine_diff=0.0, policy_diff=0.5, include_same_version=False)
        self.assertFalse(drift.has_same_version_evidence)
        self.assertIsNotNone(drift.zero_lag_baseline_delta)
        dec = ctrl.observe(
            ShadowWindowObservation(
                window_id=0,
                current_rollout_id=5,
                active_partition_steps=[4],
                drift=drift,
            )
        )
        self.assertEqual(dec.action, ShadowAction.STATIC_FALLBACK)
        self.assertEqual(dec.recommended_effective_staleness, 3)

    def test_hysteresis_tighten_cooldown_and_relax(self) -> None:
        cfg = ShadowSchedulerConfig(
            user_max_staleness=4,
            min_staleness=1,
            drift_high_threshold=0.25,
            drift_low_threshold=0.08,
            engine_mismatch_threshold=0.15,
            tighten_streak=3,
            relax_streak=3,
            cooldown_windows=2,
        )
        ctrl = ShadowSchedulingController(cfg)
        high_drift = _make_drift_summary(engine_diff=0.02, policy_diff=0.35)
        low_drift = _make_drift_summary(engine_diff=0.02, policy_diff=0.03)
        wait_throttled = PartitionDelayBreakdown(
            partition_id="train_x", actor_wait_s=2.0, admission_wait_s=1.8, decode_s=0.2
        )

        # 3 consecutive high-drift windows -> tighten 4 -> 3 on window 2.
        actions = [ctrl.observe(ShadowWindowObservation(i, 10 + i, [9 + i], high_drift)).action for i in range(3)]
        self.assertEqual(actions, [ShadowAction.HOLD, ShadowAction.HOLD, ShadowAction.TIGHTEN])
        self.assertEqual(ctrl.effective_staleness, 3)

        # Next 2 windows are in cooldown even if drift stays high.
        for i in range(3, 5):
            dec = ctrl.observe(ShadowWindowObservation(i, 10 + i, [9 + i], high_drift))
            self.assertEqual(dec.action, ShadowAction.HOLD)
            self.assertEqual(ctrl.effective_staleness, 3)

        # 3 consecutive low-drift windows with actionable actor wait -> relax 3 -> 4.
        relax_actions = [
            ctrl.observe(ShadowWindowObservation(i, 10 + i, [9 + i], low_drift, wait_throttled)).action
            for i in range(5, 8)
        ]
        self.assertEqual(relax_actions, [ShadowAction.HOLD, ShadowAction.HOLD, ShadowAction.RELAX])
        self.assertEqual(ctrl.effective_staleness, 4)

    def test_backfill_debt_never_blocked_by_tighter_shadow_window(self) -> None:
        cfg = ShadowSchedulerConfig(user_max_staleness=4, tighten_streak=1, cooldown_windows=0)
        ctrl = ShadowSchedulingController(cfg)
        high_drift = _make_drift_summary(engine_diff=0.01, policy_diff=0.4)

        # Tighten effective_staleness from 4 -> 3 -> 2.
        ctrl.observe(ShadowWindowObservation(0, 10, [9], high_drift))
        ctrl.observe(ShadowWindowObservation(1, 11, [10], high_drift))
        self.assertEqual(ctrl.effective_staleness, 2)

        # Now active partition lags by 4 (live admitted under user_max=4) AND backfill debt > 0.
        dec = ctrl.observe(
            ShadowWindowObservation(
                window_id=2,
                current_rollout_id=12,
                active_partition_steps=[9],  # 12 + 1 - 9 = 4 <= user_max_staleness (4), > 2
                drift=high_drift,
                pending_backfill_deficit=3,
            )
        )
        self.assertEqual(dec.action, ShadowAction.STATIC_FALLBACK)
        self.assertTrue(dec.live_admitted)
        self.assertTrue(dec.shadow_admitted)
        self.assertEqual(dec.recommended_effective_staleness, 4)

    def test_final_backfill_always_admits_live_and_shadow_consistently(self) -> None:
        cfg = ShadowSchedulerConfig(user_max_staleness=2, tighten_streak=1, cooldown_windows=0)
        ctrl = ShadowSchedulingController(cfg)
        high_drift = _make_drift_summary(engine_diff=0.01, policy_diff=0.4)
        ctrl.observe(ShadowWindowObservation(0, 10, [9], high_drift))
        self.assertEqual(ctrl.effective_staleness, 1)

        # Final backfill step lags beyond user_max_staleness (12 + 1 - 8 = 5 > 2),
        # yet rollout_done allows live completion and shadow must stay aligned.
        dec = ctrl.observe(
            ShadowWindowObservation(
                window_id=1,
                current_rollout_id=12,
                active_partition_steps=[8],
                drift=high_drift,
                is_final_backfill=True,
            )
        )
        self.assertEqual(dec.action, ShadowAction.STATIC_FALLBACK)
        self.assertTrue(dec.live_admitted)
        self.assertTrue(dec.shadow_admitted)
        self.assertEqual(dec.recommended_effective_staleness, 2)

    def test_replay_detects_non_progressing_shadow_deadlock(self) -> None:
        cfg = ShadowSchedulerConfig(user_max_staleness=4, min_staleness=1, tighten_streak=1, cooldown_windows=0)
        high_drift = _make_drift_summary(engine_diff=0.01, policy_diff=0.4)
        # Tighten 4 -> 3 -> 2 on windows 0..1, then active partition [10] stalls
        # at staleness=4 (live admitted under 4, shadow blocked under 2) for 5 windows.
        windows = [
            ShadowWindowObservation(0, 10, [9], high_drift),
            ShadowWindowObservation(1, 11, [10], high_drift),
            *[ShadowWindowObservation(2 + k, 13, [10], high_drift) for k in range(5)],
        ]
        result = replay_async_trace(windows, cfg, deadlock_stall_windows=5)
        self.assertTrue(result.deadlock_detected)
        self.assertFalse(result.passed_safety_invariants)

    def test_from_args_allows_fully_async_single_step_true_on_policy_mode(self) -> None:
        args = type(
            "Args",
            (),
            {
                "max_staleness": 4,
                "async_shadow_drift_high": 0.25,
                "async_shadow_drift_low": 0.08,
                "async_shadow_engine_mismatch_threshold": 0.15,
                "async_shadow_streak": 1,
                "async_shadow_cooldown": 0,
                "true_on_policy_mode": True,
            },
        )()
        cfg = ShadowSchedulerConfig.from_args(args)
        self.assertFalse(cfg.strict_on_policy)
        ctrl = ShadowSchedulingController(cfg)
        dec = ctrl.observe(ShadowWindowObservation(0, 10, [9], _make_drift_summary(engine_diff=0.01, policy_diff=0.4)))
        self.assertEqual(dec.action, ShadowAction.TIGHTEN)
        self.assertEqual(dec.recommended_effective_staleness, 3)

    def test_offline_replay_passes_all_safety_invariants(self) -> None:
        cfg = ShadowSchedulerConfig(
            user_max_staleness=3,
            min_staleness=1,
            tighten_streak=2,
            relax_streak=2,
            cooldown_windows=2,
        )
        high_drift = _make_drift_summary(engine_diff=0.02, policy_diff=0.35)
        low_drift = _make_drift_summary(engine_diff=0.02, policy_diff=0.03)
        mismatch_spike = _make_drift_summary(engine_diff=0.45, policy_diff=0.40)
        wait_throttled = PartitionDelayBreakdown("p", actor_wait_s=2.5, admission_wait_s=2.0, decode_s=0.5)

        windows = [
            ShadowWindowObservation(0, 10, [9], high_drift),
            ShadowWindowObservation(1, 11, [10], high_drift),  # tighten 3 -> 2
            ShadowWindowObservation(2, 12, [10], high_drift, pending_backfill_deficit=2),  # debt safe
            ShadowWindowObservation(3, 13, [12], mismatch_spike),  # mismatch ignored
            ShadowWindowObservation(4, 14, [13], low_drift, wait_throttled),  # cooldown ends
            ShadowWindowObservation(5, 15, [14], low_drift, wait_throttled),
            ShadowWindowObservation(6, 16, [15], low_drift, wait_throttled),  # relax 2 -> 3
            ShadowWindowObservation(7, 17, [16], low_drift, is_recovering=True),  # recovery static
        ]
        result = replay_async_trace(windows, cfg)
        self.assertTrue(result.passed_safety_invariants)
        self.assertEqual(result.tighten_count, 1)
        self.assertEqual(result.relax_count, 1)
        self.assertGreaterEqual(result.static_fallback_count, 3)
        self.assertGreater(result.total_estimated_wait_saved_s, 0.0)

    def test_from_args_validation_and_missing_engine_mismatch_guard(self) -> None:
        args = type(
            "Args",
            (),
            {
                "max_staleness": 3,
                "async_shadow_drift_high": 0.3,
                "async_shadow_drift_low": 0.1,
                "async_shadow_engine_mismatch_threshold": 0.15,
                "async_shadow_streak": 2,
                "async_shadow_cooldown": 4,
                "true_on_policy_mode": False,
            },
        )()
        cfg = ShadowSchedulerConfig.from_args(args)
        self.assertEqual(cfg.user_max_staleness, 3)
        self.assertEqual(cfg.tighten_streak, 2)
        self.assertEqual(cfg.cooldown_windows, 4)

        bad_args = type(
            "Args",
            (),
            {"max_staleness": 3, "async_shadow_drift_high": 0.05, "async_shadow_drift_low": 0.1},
        )()
        with self.assertRaises(ValueError):
            ShadowSchedulerConfig.from_args(bad_args)

        # Missing same-version reference logprobs must fall back to static.
        ctrl = ShadowSchedulingController(cfg)
        no_ref_drift = _make_drift_summary(engine_diff=0.0, policy_diff=0.4, include_same_version=False)
        dec = ctrl.observe(ShadowWindowObservation(0, 5, [4], no_ref_drift))
        self.assertEqual(dec.action, ShadowAction.STATIC_FALLBACK)
        self.assertIn("missing_same_version_drift_evidence", dec.reason)

    def test_online_cpu_telemetry_extraction_guards_and_arg_validation(self) -> None:
        from relax.utils.async_scheduling import (
            attach_weight_sync_delay,
            build_drift_summary_from_rollout_data,
            build_shadow_telemetry_snapshot,
            extract_sample_behavior_version,
            validate_async_shadow_scheduling_args,
        )

        # 1. Verify CUDA-like tensors are skipped without calling .cpu() / .tolist().
        class _CudaGuardTensor:
            is_cuda = True

            def detach(self):
                raise AssertionError("CUDA tensor must never be detached/copied on hot path")

            def tolist(self):
                raise AssertionError("CUDA tensor must never be copied to host on hot path")

        cuda_data = {
            "log_probs": [_CudaGuardTensor()],
            "rollout_log_probs": [[-1.0, -1.0]],
            "loss_masks": [[1, 1]],
            "behavior_versions": [5],
        }
        self.assertIsNone(build_drift_summary_from_rollout_data(cuda_data, consumer_version=5))

        # 2. Verify zero-lag same-version identity (behavior_version == consumer_version)
        # populates same-version evidence and separates engine mismatch from policy drift.
        cpu_data = {
            "log_probs": [[-1.02, -1.02, -1.02, -1.02] for _ in range(4)],
            "rollout_log_probs": [[-1.0, -1.0, -1.0, -1.0] for _ in range(4)],
            "loss_masks": [[1, 1, 1, 1] for _ in range(4)],
            "behavior_versions": [7, 7, 7, 7],
        }
        snap = build_shadow_telemetry_snapshot(
            step=7,
            rollout_data=cpu_data,
            consumer_version="7",
            measured_actor_wait_s=None,
        )
        self.assertIsNotNone(snap.drift)
        assert snap.drift is not None
        self.assertTrue(snap.drift.has_same_version_evidence)
        self.assertEqual(snap.drift.same_version_trajectories, 4)
        self.assertAlmostEqual(snap.drift.engine_mismatch_p90 or 0.0, 0.02, places=6)
        self.assertAlmostEqual(snap.drift.policy_drift_p90 or 0.0, 0.0, places=6)
        # Unmeasured wait must remain None (never fabricated as actor_wait_s=0.0).
        self.assertIsNone(snap.wait_breakdown)

        # Attaching measured weight_sync_s builds a clean WEIGHT_SYNC wait breakdown.
        snap_sync = attach_weight_sync_delay(snap, step=7, weight_sync_s=1.25)
        self.assertIsNotNone(snap_sync)
        assert snap_sync is not None and snap_sync.wait_breakdown is not None
        self.assertAlmostEqual(snap_sync.wait_breakdown.weight_sync_s, 1.25, places=6)
        self.assertEqual(snap_sync.wait_breakdown.dominant_bottleneck(), PartitionWaitBottleneck.WEIGHT_SYNC)

        # Sample behavior version extraction handles strings, lists, and missing versions.
        sample_ok = type("Sample", (), {"weight_versions": ["3", "4"]})()
        sample_empty = type("Sample", (), {"weight_versions": []})()
        self.assertEqual(extract_sample_behavior_version(sample_ok), 4)
        self.assertEqual(extract_sample_behavior_version(sample_empty), -1)

        # CLI arg validation requires --fully-async or --hybrid and valid thresholds.
        sync_args = type("Args", (), {"fully_async": False, "hybrid": False, "max_staleness": 2})()
        with self.assertRaises(ValueError):
            validate_async_shadow_scheduling_args(sync_args)
        bad_thr_args = type(
            "Args",
            (),
            {
                "fully_async": True,
                "max_staleness": 2,
                "async_shadow_drift_high": 0.05,
                "async_shadow_drift_low": 0.1,
            },
        )()
        with self.assertRaises(ValueError):
            validate_async_shadow_scheduling_args(bad_thr_args)
        good_args = type(
            "Args",
            (),
            {
                "fully_async": True,
                "max_staleness": 3,
                "async_shadow_drift_high": 0.25,
                "async_shadow_drift_low": 0.08,
                "async_shadow_engine_mismatch_threshold": 0.15,
                "async_shadow_streak": 3,
                "async_shadow_cooldown": 5,
            },
        )()
        validate_async_shadow_scheduling_args(good_args)

    def test_online_async_observer_fetches_actor_telemetry_and_respects_backfill_and_recovery(self) -> None:
        import asyncio

        from relax.utils.async_scheduling import ShadowTelemetrySnapshot, observe_shadow_window_async

        high_drift = _make_drift_summary(engine_diff=0.02, policy_diff=0.35)
        snap = ShadowTelemetrySnapshot(step=10, partition_id="train_10", drift=high_drift, wait_breakdown=None)

        class _FakeRemoteMethod:
            def __init__(self, payload: object) -> None:
                self._payload = payload

            def remote(self):
                async def _coro():
                    return self._payload

                return _coro()

        class _FakeActorHandle:
            def __init__(self, payload: object) -> None:
                self.get_latest_shadow_telemetry = _FakeRemoteMethod(payload)

        ctrl = ShadowSchedulingController(
            ShadowSchedulerConfig(user_max_staleness=3, min_staleness=1, tighten_streak=2, cooldown_windows=2)
        )
        source = _FakeActorHandle(snap)

        # Backfill debt (partition_complete=False) forces static fallback even under high drift.
        dec_debt = asyncio.run(
            observe_shadow_window_async(
                ctrl,
                telemetry_source=source,
                local_step=10,
                partition_list=["train_8", "train_9"],
                partition_complete=False,
            )
        )
        self.assertEqual(dec_debt.action, ShadowAction.STATIC_FALLBACK)
        self.assertIn("backfill_debt", dec_debt.reason)

        # Recovery forces static fallback.
        dec_rec = asyncio.run(
            observe_shadow_window_async(
                ctrl,
                telemetry_source=source,
                local_step=11,
                partition_list=["train_9", "train_10"],
                partition_complete=True,
                is_recovering=True,
            )
        )
        self.assertEqual(dec_rec.action, ShadowAction.STATIC_FALLBACK)
        self.assertIn("recovery", dec_rec.reason)

        # Two consecutive clean high-drift windows recommend tightening 3 -> 2.
        dec1 = asyncio.run(
            observe_shadow_window_async(
                ctrl,
                telemetry_source=source,
                local_step=12,
                partition_list=["train_10", "train_11"],
                partition_complete=True,
            )
        )
        dec2 = asyncio.run(
            observe_shadow_window_async(
                ctrl,
                telemetry_source=source,
                local_step=13,
                partition_list=["train_11", "train_12"],
                partition_complete=True,
            )
        )
        self.assertEqual(dec1.action, ShadowAction.HOLD)
        self.assertEqual(dec2.action, ShadowAction.TIGHTEN)
        self.assertEqual(dec2.recommended_effective_staleness, 2)


if __name__ == "__main__":
    unittest.main()
