# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU tests for P1-H runtime-aware microbatch cost model and cross-DP
balancing."""

from __future__ import annotations

import random
import unittest

from relax.utils.data.runtime_balancing import (
    CostBucketKey,
    LayerMixProfile,
    MicrobatchObservation,
    MicrobatchRuntimeCostModel,
    MicrobatchTimingCollector,
    SampleCostSpec,
    extract_microbatch_features,
    fit_nonnegative_huber_ridge,
    pack_local_runtime_balanced_microbatches,
    plan_dp_runtime_balanced_partitions,
    validate_runtime_balancing_args,
)


class TestRuntimeBalancing(unittest.TestCase):
    def test_feature_extraction_uses_sum_of_squares_and_layer_mix(self) -> None:
        samples = [SampleCostSpec(0, 1000, vision_patches=500), SampleCostSpec(1, 3000, vision_patches=1500)]
        dense = extract_microbatch_features(samples, layer_mix=LayerMixProfile(dense_attn_fraction=1.0))
        hybrid = extract_microbatch_features(
            samples, layer_mix=LayerMixProfile(dense_attn_fraction=0.25, linear_attn_fraction=0.75)
        )
        # sum(L_i) = 4000 -> 4.0; sum(L_i^2) = 10^6 + 9*10^6 = 10*10^6 -> 10.0 (not 16.0!).
        self.assertAlmostEqual(dense[1], 4.0, places=6)
        self.assertAlmostEqual(dense[2], 10.0, places=6)
        self.assertAlmostEqual(hybrid[2], 2.5, places=6)
        self.assertAlmostEqual(dense[4], 2.0, places=6)

    def test_nonnegative_huber_ridge_resists_outliers_and_stays_nonnegative(self) -> None:
        true_beta = (2.0, 4.0, 1.5, 0.0, 3.0, 0.2)
        prior_beta = (1.0, 2.0, 0.5, 0.0, 0.5, 0.1)
        rng = random.Random(42)

        xs = []
        ys = []
        for i in range(60):
            s = [
                SampleCostSpec(0, rng.randint(500, 4000), vision_patches=rng.randint(0, 2000)),
                SampleCostSpec(1, rng.randint(500, 2000), vision_patches=rng.randint(0, 1000)),
            ]
            x = extract_microbatch_features(s)
            y = sum(a * b for a, b in zip(x, true_beta, strict=True)) + rng.uniform(-0.2, 0.2)
            # Inject 5 massive GC/network spikes.
            if i in (5, 17, 29, 41, 53):
                y += 500.0
            xs.append(x)
            ys.append(y)

        fitted = fit_nonnegative_huber_ridge(xs, ys, prior_beta, huber_delta=2.0, prior_reg=1e-3)
        self.assertTrue(all(v >= 0.0 for v in fitted))
        # Verify close recovery of dominant coefficients despite 500ms outliers.
        self.assertAlmostEqual(fitted[1], true_beta[1], delta=0.4)
        self.assertAlmostEqual(fitted[2], true_beta[2], delta=0.2)
        self.assertAlmostEqual(fitted[4], true_beta[4], delta=0.4)

    def test_cold_start_and_holdout_gate_fallback(self) -> None:
        bucket = CostBucketKey(model_type="qwen3_vl", tp_size=2)
        model = MicrobatchRuntimeCostModel(min_fit_samples=10, prior_reg=1e-2)
        collector = MicrobatchTimingCollector(warmup_steps=2)

        # Feed warmup + insufficient samples -> bucket remains not ready.
        for i in range(8):
            feats = extract_microbatch_features([SampleCostSpec(0, 1000 + i * 200)])
            collector.record_cpu_timing(model, bucket, feats, 10.0 + i)
        passed, _, _ = model.fit(bucket)
        self.assertFalse(passed)
        self.assertFalse(model.is_bucket_ready(bucket))

        # Planner must cleanly fall back when model is not ready.
        specs = [SampleCostSpec(i, 1024 + (i % 4) * 512) for i in range(8)]
        plan = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=model, bucket=bucket
        )
        self.assertFalse(plan.used_runtime_model)
        self.assertEqual(plan.fallback_reason, "bucket_model_not_ready_using_seqlen_fallback")

    def test_cross_dp_runtime_balancing_beats_seqlen_only_on_heterogeneous_multimodal(self) -> None:
        # True runtime has heavy vision cost + quadratic dense attention cost.
        true_beta = (1.0, 1.0, 2.0, 0.0, 8.0, 0.0)
        bucket = CostBucketKey(model_type="qwen3_vl_heavy_vit")
        model = MicrobatchRuntimeCostModel(
            prior_beta=(1.0, 1.0, 0.1, 0.0, 0.1, 0.0),
            min_fit_samples=12,
            huber_delta=2.0,
            prior_reg=1e-3,
        )
        rng = random.Random(7)
        for _ in range(40):
            s = [
                SampleCostSpec(0, rng.randint(500, 3500), vision_patches=rng.randint(0, 3000)),
                SampleCostSpec(1, rng.randint(500, 2000), vision_patches=rng.randint(0, 2000)),
            ]
            x = extract_microbatch_features(s)
            y = sum(a * b for a, b in zip(x, true_beta, strict=True))
            model.record(bucket, MicrobatchObservation(features=x, duration_ms=y))
        passed, fitted_mae, prior_mae = model.fit(bucket)
        self.assertTrue(passed)
        assert fitted_mae is not None and prior_mae is not None
        self.assertLess(fitted_mae, prior_mae)

        # Construct heterogeneous batch: all samples have the SAME seq_len=2000,
        # but half have heavy vision patches (3000) and half are text-only (0).
        specs = [SampleCostSpec(i, seq_len=2000, vision_patches=3000 if i < 4 else 0) for i in range(8)]
        # Naive seqlen-only split puts samples 0..3 (all heavy vision) on rank 0
        # and 4..7 (text only) on rank 1 -> severe makespan imbalance.
        naive_rank0_ms = sum(
            sum(a * b for a, b in zip(extract_microbatch_features([s]), true_beta, strict=True)) for s in specs[:4]
        )
        plan = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=model, bucket=bucket
        )
        self.assertTrue(plan.used_runtime_model)
        self.assertEqual(len(plan.rank_microbatches[0]), plan.num_microbatches)
        self.assertEqual(len(plan.rank_microbatches[1]), plan.num_microbatches)
        # Runtime-aware plan splits the 4 heavy-vision samples evenly (2 per rank).
        heavy_per_rank = [sum(1 for idx in r if idx < 4) for r in plan.rank_sample_indices]
        self.assertEqual(heavy_per_rank, [2, 2])
        self.assertLess(plan.predicted_makespan_ms, naive_rank0_ms * 0.75)

    def test_vpp_alignment_oversized_singleton_and_exact_sample_conservation(self) -> None:
        model = MicrobatchRuntimeCostModel()
        specs = [
            SampleCostSpec(0, seq_len=6000),  # oversized singleton (> capacity=4096)
            SampleCostSpec(1, seq_len=2000),
            SampleCostSpec(2, seq_len=1500),
            SampleCostSpec(3, seq_len=1000),
            SampleCostSpec(4, seq_len=1200),
            SampleCostSpec(5, seq_len=800),
        ]
        plan = plan_dp_runtime_balanced_partitions(
            specs,
            dp_size=2,
            token_capacity=4096,
            cost_model=model,
            vpp_group_size=4,
            require_fitted_model=False,
        )
        # num_microbatches must be aligned to vpp_group_size=4 on every rank.
        self.assertEqual(plan.num_microbatches % 4, 0)
        self.assertEqual(len(plan.rank_microbatches[0]), plan.num_microbatches)
        self.assertEqual(len(plan.rank_microbatches[1]), plan.num_microbatches)

        # Oversized sample 0 must be isolated as a singleton in its microbatch.
        spec_by_id = {s.sample_idx: s for s in specs}
        all_real_indices: list[int] = []
        for rank_mbs, dummies in zip(plan.rank_microbatches, plan.rank_dummy_offsets, strict=True):
            for offset, mb in enumerate(rank_mbs):
                tot = sum(spec_by_id[i].seq_len for i in mb)
                if tot > 4096:
                    self.assertEqual(len(mb), 1)
                    self.assertEqual(mb[0], 0)
                if offset not in dummies:
                    all_real_indices.extend(mb)
        self.assertEqual(sorted(all_real_indices), [0, 1, 2, 3, 4, 5])

    def test_cross_dp_state_sync_and_pending_cap_and_arg_validation(self) -> None:
        bucket = CostBucketKey(model_type="qwen4_moe", tp_size=8)
        rank0 = MicrobatchRuntimeCostModel(min_fit_samples=10, prior_reg=1e-3)
        rank1 = MicrobatchRuntimeCostModel(min_fit_samples=10, prior_reg=1e-3)
        true_beta = (1.0, 2.0, 0.5, 0.0, 5.0, 0.0)
        obs = []
        for i in range(20):
            s = [SampleCostSpec(0, 1000 + i * 100, vision_patches=(i % 4) * 512)]
            x = extract_microbatch_features(s)
            y = sum(a * b for a, b in zip(x, true_beta, strict=True))
            obs.append(MicrobatchObservation(features=x, duration_ms=y))
        rank0.merge_observations(bucket, obs)
        passed, _, _ = rank0.fit(bucket)
        self.assertTrue(passed)
        # Broadcast state from rank 0 to rank 1 -> identical plans on both ranks.
        rank1.import_state(rank0.export_state())
        specs = [SampleCostSpec(i, 2000, vision_patches=(i % 2) * 2048) for i in range(8)]
        p0 = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=rank0, bucket=bucket
        )
        p1 = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=rank1, bucket=bucket
        )
        self.assertEqual(p0, p1)

        local_mbs, local_dummies = pack_local_runtime_balanced_microbatches(
            specs[:4], num_microbatches=2, token_capacity=4096, cost_model=rank1, bucket=bucket
        )
        self.assertEqual(len(local_mbs), 2)
        self.assertEqual(local_dummies, set())

        # Pending CUDA event buffer is bounded by max_pending.
        class _DummyEv:
            def record(self) -> None:
                pass

        collector = MicrobatchTimingCollector(max_pending=2)
        for i in range(5):
            collector.end_cuda_microbatch((bucket, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), _DummyEv(), _DummyEv(), False))
        self.assertEqual(len(collector._pending), 2)

        # Startup argument validation rejects invalid flags.
        bad_args = type("Args", (), {"runtime_balance_huber_delta": -1.0})()
        with self.assertRaises(ValueError):
            validate_runtime_balancing_args(bad_args)


if __name__ == "__main__":
    unittest.main()
