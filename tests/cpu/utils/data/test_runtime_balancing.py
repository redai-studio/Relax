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

    def test_irls_converges_to_exact_analytical_huber_optimum(self) -> None:
        # Exact 1D Huber optimum for [10, 10, 1000], delta=5, prior_reg=0:
        # 2 * (beta - 10) - 5 = 0 => beta = 12.5.
        fitted_1d = fit_nonnegative_huber_ridge(
            [[1.0], [1.0], [1.0]],
            [10.0, 10.0, 1000.0],
            [1.0],
            huber_delta=5.0,
            prior_reg=0.0,
        )
        self.assertAlmostEqual(fitted_1d[0], 12.5, places=3)

        # Exact Huber optimum for ten 100ms points + one 1000ms outlier, delta=2, prior_reg=0:
        # 10 * (pred - 100) - 2 = 0 => pred = 100.2ms.
        feat = extract_microbatch_features([SampleCostSpec(0, 1000)])
        fitted_multi = fit_nonnegative_huber_ridge(
            [feat] * 11,
            [100.0] * 10 + [1000.0],
            (1.0, 2.0, 0.5, 0.1, 0.3, 0.1),
            huber_delta=2.0,
            prior_reg=0.0,
        )
        pred = sum(a * b for a, b in zip(feat, fitted_multi, strict=True))
        self.assertAlmostEqual(pred, 100.2, delta=0.05)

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
            if i in (5, 17, 29, 41, 53):
                y += 500.0
            xs.append(x)
            ys.append(y)

        fitted = fit_nonnegative_huber_ridge(xs, ys, prior_beta, huber_delta=2.0, prior_reg=1e-3)
        self.assertTrue(all(v >= 0.0 for v in fitted))
        self.assertAlmostEqual(fitted[1], true_beta[1], delta=0.4)
        self.assertAlmostEqual(fitted[2], true_beta[2], delta=0.2)
        self.assertAlmostEqual(fitted[4], true_beta[4], delta=0.4)

    def test_cold_start_and_strict_holdout_gate_rejection(self) -> None:
        bucket = CostBucketKey(model_type="qwen3_vl", tp_size=2)
        model = MicrobatchRuntimeCostModel(min_fit_samples=10, prior_reg=1e-2)
        collector = MicrobatchTimingCollector(warmup_steps=2)

        for i in range(8):
            feats = extract_microbatch_features([SampleCostSpec(0, 1000 + i * 200)])
            collector.record_cpu_timing(model, bucket, feats, 10.0 + i)
        passed, _, _ = model.fit(bucket)
        self.assertFalse(passed)
        self.assertFalse(model.is_bucket_ready(bucket))

        specs = [SampleCostSpec(i, 1024 + (i % 4) * 512) for i in range(8)]
        plan = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=model, bucket=bucket
        )
        self.assertFalse(plan.used_runtime_model)
        self.assertEqual(plan.fallback_reason, "bucket_model_not_ready_using_seqlen_fallback")

        # Strict chronological holdout gate rejects fitted models that degrade vs prior.
        drift_model = MicrobatchRuntimeCostModel(min_fit_samples=4)
        drift_bucket = CostBucketKey(model_type="drift_reject")
        feat_1k = extract_microbatch_features([SampleCostSpec(0, 1000)])  # prior predicts 3.5ms
        for duration in (3.53, 3.53, 2.5, 2.5):
            drift_model.record(drift_bucket, MicrobatchObservation(features=feat_1k, duration_ms=duration))
        passed_drift, fitted_mae, prior_mae = drift_model.fit(drift_bucket)
        self.assertFalse(passed_drift)
        self.assertFalse(drift_model.is_bucket_ready(drift_bucket))
        assert fitted_mae is not None and prior_mae is not None
        self.assertGreaterEqual(fitted_mae, prior_mae)

    def test_ffd_fallback_prevents_packing_overflow_on_adversarial_batches(self) -> None:
        model = MicrobatchRuntimeCostModel()
        # Case 1: capacity=10, lengths=[7, 6, 3, 2, 2] -> FFD fits in 2 bins ([7,3], [6,2,2]).
        specs_a = [SampleCostSpec(i, length) for i, length in enumerate([7, 6, 3, 2, 2])]
        plan_a = plan_dp_runtime_balanced_partitions(
            specs_a, dp_size=1, token_capacity=10, cost_model=model, require_fitted_model=False
        )
        self.assertEqual(plan_a.num_microbatches, 2)
        local_mbs, local_dummies = pack_local_runtime_balanced_microbatches(
            specs_a, num_microbatches=2, token_capacity=10, cost_model=model
        )
        self.assertEqual(len(local_mbs), 2)
        self.assertEqual(local_dummies, set())

        # Case 2: cold-start 2-DP batch where worst-fit-by-cost would need 3 bins while FFD needs 2.
        specs_b = [
            SampleCostSpec(i, length)
            for i, length in enumerate([6000, 6000, 5000, 5000, 4000, 4000, 3000, 3000, 2000, 2000])
        ]
        plan_b = plan_dp_runtime_balanced_partitions(
            specs_b, dp_size=2, token_capacity=10000, cost_model=model, require_fitted_model=True
        )
        self.assertFalse(plan_b.used_runtime_model)
        self.assertEqual(plan_b.num_microbatches, 2)

    def test_cross_dp_runtime_balancing_beats_real_lpt_fallback_on_heterogeneous_multimodal(self) -> None:
        true_beta = (1.0, 1.0, 0.5, 0.0, 15.0, 0.0)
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

        # Short-text + heavy-vision samples paired with long-text + text-only samples:
        # seqlen-only LPT puts the two long text-only samples on rank 0 & 1 and then
        # stacks the heavy-vision short samples unevenly, creating true runtime imbalance.
        specs = [
            SampleCostSpec(0, seq_len=3600, vision_patches=0),
            SampleCostSpec(1, seq_len=3500, vision_patches=0),
            SampleCostSpec(2, seq_len=3400, vision_patches=0),
            SampleCostSpec(3, seq_len=1200, vision_patches=4000),
            SampleCostSpec(4, seq_len=1100, vision_patches=4000),
            SampleCostSpec(5, seq_len=1000, vision_patches=4000),
            SampleCostSpec(6, seq_len=900, vision_patches=4000),
            SampleCostSpec(7, seq_len=800, vision_patches=0),
        ]
        spec_by_id = {s.sample_idx: s for s in specs}

        def true_plan_makespan_ms(plan) -> float:
            rank_times = []
            for rank_mbs in plan.rank_microbatches:
                total = 0.0
                for mb in rank_mbs:
                    x = extract_microbatch_features([spec_by_id[idx] for idx in mb])
                    total += sum(a * b for a, b in zip(x, true_beta, strict=True))
                rank_times.append(total)
            return max(rank_times)

        cold_model = MicrobatchRuntimeCostModel()
        fallback_plan = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=cold_model, bucket=bucket
        )
        runtime_plan = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=model, bucket=bucket
        )
        self.assertFalse(fallback_plan.used_runtime_model)
        self.assertTrue(runtime_plan.used_runtime_model)
        self.assertLess(true_plan_makespan_ms(runtime_plan), true_plan_makespan_ms(fallback_plan))

    def test_low_row_repair_eliminates_long_tail_dummy_duplication(self) -> None:
        model = MicrobatchRuntimeCostModel()
        specs = [
            SampleCostSpec(0, seq_len=8000),
            SampleCostSpec(1, seq_len=3000),
            SampleCostSpec(2, seq_len=3000),
            SampleCostSpec(3, seq_len=3000),
        ]
        plan = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=8000, cost_model=model, require_fitted_model=False
        )
        self.assertEqual(plan.num_microbatches, 2)
        # Low-row repair moves one 3000-token sample to rank 0 so neither rank needs dummy duplication.
        self.assertEqual(plan.rank_dummy_offsets, (frozenset(), frozenset()))
        self.assertLess(plan.predicted_makespan_ms, 70.0)

    def test_vpp_alignment_oversized_singleton_and_exact_sample_conservation(self) -> None:
        model = MicrobatchRuntimeCostModel()
        specs = [
            SampleCostSpec(0, seq_len=6000),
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
        self.assertEqual(plan.num_microbatches % 4, 0)
        self.assertEqual(len(plan.rank_microbatches[0]), plan.num_microbatches)
        self.assertEqual(len(plan.rank_microbatches[1]), plan.num_microbatches)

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

    def test_cross_dp_state_sync_public_pending_cap_and_arg_validation(self) -> None:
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
        rank1.import_state(rank0.export_state())
        specs = [SampleCostSpec(i, 2000, vision_patches=(i % 2) * 2048) for i in range(8)]
        p0 = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=rank0, bucket=bucket
        )
        p1 = plan_dp_runtime_balanced_partitions(
            specs, dp_size=2, token_capacity=4096, cost_model=rank1, bucket=bucket
        )
        self.assertEqual(p0, p1)

        # Verify bounded pending capacity via public flush_cuda_events (not private _pending).
        class _DummyEv:
            def __init__(self, duration_ms: float) -> None:
                self._duration_ms = duration_ms

            def record(self) -> None:
                pass

            def query(self) -> bool:
                return True

            def elapsed_time(self, end_ev: _DummyEv) -> float:
                return end_ev._duration_ms

        cap_model = MicrobatchRuntimeCostModel(min_fit_samples=10)
        collector = MicrobatchTimingCollector(warmup_steps=0, max_pending=2)
        for dur in (10.0, 20.0, 30.0, 40.0, 50.0):
            collector.end_cuda_microbatch(
                (bucket, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0), _DummyEv(0.0), _DummyEv(dur), False, 1.0)
            )
        new_obs = collector.flush_cuda_observations(cap_model)
        self.assertEqual(len(new_obs), 2)
        self.assertEqual(cap_model.observation_count(bucket), 2)
        # Only the 2 latest durations (40ms, 50ms) survived eviction.
        self.assertEqual([o.duration_ms for o in new_obs], [40.0, 50.0])

        # Verify per-handle divisor is preserved across steps, warmup does not mutate
        # existing observations, and max_history saturation still yields new observations.
        ep_bucket = CostBucketKey(model_type="moe", tp_size=2, cp_size=1, pp_size=2, ep_size=4)
        sat_model = MicrobatchRuntimeCostModel(min_fit_samples=4, max_history=3)
        sat_model.record(
            ep_bucket,
            MicrobatchObservation(features=(1.0, 1.0, 0.0, 0.0, 0.0, 0.0), duration_ms=20.0),
        )
        warm_collector = MicrobatchTimingCollector(warmup_steps=1, max_pending=8)
        # First event is warmup (must be dropped without rescaling existing 20.0 ms observation).
        warm_collector.end_cuda_microbatch(
            (ep_bucket, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0), _DummyEv(0.0), _DummyEv(999.0), False, 4.0)
        )
        self.assertEqual(warm_collector.flush_cuda_observations(sat_model), [])
        self.assertEqual(sat_model.observation_count(ep_bucket), 1)
        # Events carry their own divisor (100/2=50, 120/4=30, 80/2=40, 100/5=20) even past max_history=3.
        for raw_ms, div in ((100.0, 2.0), (120.0, 4.0), (80.0, 2.0), (100.0, 5.0)):
            warm_collector.end_cuda_microbatch(
                (ep_bucket, (1.0, 1.0, 0.0, 0.0, 0.0, 0.0), _DummyEv(0.0), _DummyEv(raw_ms), False, div)
            )
            emitted = warm_collector.flush_cuda_observations(sat_model)
            self.assertEqual(len(emitted), 1)
            self.assertAlmostEqual(emitted[0].duration_ms, raw_ms / div, places=6)
        self.assertEqual(sat_model.observation_count(ep_bucket), 3)

        bad_args = type("Args", (), {"runtime_balance_huber_delta": -1.0, "use_dynamic_batch_size": True})()
        with self.assertRaises(ValueError):
            validate_runtime_balancing_args(bad_args)
        no_dbs_args = type("Args", (), {"train_backend": "megatron", "use_dynamic_batch_size": False})()
        with self.assertRaises(ValueError):
            validate_runtime_balancing_args(no_dbs_args)
        bad_backend_args = type("Args", (), {"train_backend": "fsdp", "use_dynamic_batch_size": True})()
        with self.assertRaises(ValueError):
            validate_runtime_balancing_args(bad_backend_args)
        turbo_no_budget = type(
            "Args", (), {"train_backend": "fsdp_turbo", "use_dynamic_batch_size": False, "max_tokens_per_gpu": None}
        )()
        with self.assertRaises(ValueError):
            validate_runtime_balancing_args(turbo_no_budget)
        valid_megatron = type(
            "Args", (), {"train_backend": "megatron", "use_dynamic_batch_size": True, "fully_async": True}
        )()
        validate_runtime_balancing_args(valid_megatron)
        valid_turbo = type(
            "Args", (), {"train_backend": "fsdp_turbo", "use_dynamic_batch_size": False, "max_tokens_per_gpu": 8192}
        )()
        validate_runtime_balancing_args(valid_turbo)

    def test_padded_microbatch_packing_and_cross_dp_cost_weights(self) -> None:
        from relax.utils.data.runtime_balancing import (
            compute_sample_runtime_weight,
            pack_padded_runtime_balanced_microbatches,
        )

        bucket = CostBucketKey(model_type="qwen3_vl", backend="fsdp_turbo", tp_size=2)
        model = MicrobatchRuntimeCostModel(min_fit_samples=10, prior_reg=1e-3)
        self.assertIsNone(model.export_cost_weights(bucket))

        true_beta = (2.0, 1.5, 0.4, 0.0, 8.0, 0.5)
        for i in range(20):
            s = [SampleCostSpec(0, 512 + (i % 5) * 256, vision_patches=(i % 3) * 1024)]
            x = extract_microbatch_features(s, extra_padding_tokens=(i % 4) * 128)
            y = sum(a * b for a, b in zip(x, true_beta, strict=True))
            model.record(bucket, MicrobatchObservation(features=x, duration_ms=y))
        passed, _, _ = model.fit(bucket)
        self.assertTrue(passed)
        exported = model.export_cost_weights(bucket)
        self.assertIsNotNone(exported)
        assert exported is not None
        self.assertEqual(len(exported), 6)

        # Verify padded-tensor packing obeys len(mb) * max(seq_len) <= max_tokens_per_gpu
        # and conserves every sample exactly (including oversized singletons).
        specs = [
            SampleCostSpec(0, 5000, vision_patches=0),  # oversized singleton (> 4096)
            SampleCostSpec(1, 2000, vision_patches=4096),
            SampleCostSpec(2, 2000, vision_patches=0),
            SampleCostSpec(3, 1000, vision_patches=2048),
            SampleCostSpec(4, 1000, vision_patches=0),
            SampleCostSpec(5, 1000, vision_patches=0),
        ]
        mbs = pack_padded_runtime_balanced_microbatches(
            specs, max_tokens_per_gpu=4096, cost_model=model, bucket=bucket
        )
        lengths_by_idx = {s.sample_idx: s.seq_len for s in specs}
        self.assertEqual(sorted(idx for mb in mbs for idx in mb), [0, 1, 2, 3, 4, 5])
        for mb in mbs:
            self.assertTrue(mb)
            if len(mb) > 1:
                self.assertLessEqual(len(mb) * max(lengths_by_idx[i] for i in mb), 4096)

        # Verify compute_sample_runtime_weight separates vision-heavy vs text-only
        # samples of equal token length using exported cost weights.
        w_text = compute_sample_runtime_weight({"total_lengths": 1024, "vision_patches": 0}, cost_weights=exported)
        w_vision = compute_sample_runtime_weight(
            {"total_lengths": 1024, "vision_patches": 8192}, cost_weights=exported
        )
        self.assertGreater(w_vision, w_text)
        # Legacy fallback when cost_weights is None returns raw total_lengths.
        self.assertEqual(compute_sample_runtime_weight({"total_lengths": 1024}, cost_weights=None), 1024)

    def test_identity_window_sampler_cross_dp_runtime_cost_placement(self) -> None:
        import sys
        import types

        # Provide a lightweight stub for transfer_queue if not installed in CPU lint venv.
        injected_tq = False
        if "transfer_queue" not in sys.modules:
            try:
                import transfer_queue  # noqa: F401
            except ImportError:
                tq_mod = types.ModuleType("transfer_queue")

                class _BaseStub:
                    def __init__(self, n_samples_per_prompt: int = 1, balance_unit_multiplier: int = 1) -> None:
                        self.n_samples_per_prompt = n_samples_per_prompt
                        self.balance_unit_multiplier = balance_unit_multiplier
                        self._states: dict = {}
                        self._dummy_rounds: dict = {}
                        self._assigned_global: dict = {}
                        self._dispatched: dict = {}

                    def _cache_result(self, pid, tn, dp_rank, batch_index, result):
                        self._states.setdefault(pid, {}).setdefault(tn, {}).setdefault(dp_rank, {})[batch_index] = (
                            result
                        )

                    def _select_up_to_budget(self, bucket, resolved_lengths, token_budget):
                        total = 0
                        count = 0
                        for idx in bucket:
                            total += resolved_lengths[idx]
                            count += 1
                            if total >= token_budget:
                                break
                        return count

                    def sample(
                        self,
                        ready_indexes,
                        batch_size,
                        task_name="",
                        partition_id="",
                        *args,
                        **kwargs,
                    ):
                        self._prepare_batch_index(
                            partition_id,
                            task_name,
                            kwargs["batch_index"],
                            kwargs["dp_size"],
                            kwargs["token_budget"],
                            kwargs.get("allow_underfill", True),
                            ready_indexes,
                            kwargs["partition"],
                            production_done=kwargs.get("production_done", False),
                            window_id=kwargs.get("window_id"),
                            window_quota=kwargs.get("window_quota"),
                        )
                        return self._states[partition_id][task_name][kwargs["dp_rank"]][kwargs["batch_index"]]

                tq_mod.StreamingTokenBudgetSampler = _BaseStub  # type: ignore[attr-defined]
                sys.modules["transfer_queue"] = tq_mod
                injected_tq = True

        try:
            from relax.utils.data.identity_window_sampler import IdentityWindowSampler

            class _FakePartition:
                def __init__(self, meta: dict[int, dict]) -> None:
                    self._meta = meta
                    self.global_indexes = set(meta.keys())

                def get_custom_meta(self, idxs):
                    return {i: self._meta[i] for i in idxs}

            # Four equal-token samples: indices 0 and 1 carry heavy vision_patches,
            # indices 2 and 3 are text-only. With vision-weighted cost_weights,
            # balanced placement across 2 DPs must split the two vision-heavy
            # samples onto DIFFERENT DP ranks!
            meta = {
                0: {"sample_index": 0, "total_lengths": 1000, "vision_patches": 8192},
                1: {"sample_index": 1, "total_lengths": 1000, "vision_patches": 8192},
                2: {"sample_index": 2, "total_lengths": 1000, "vision_patches": 0},
                3: {"sample_index": 3, "total_lengths": 1000, "vision_patches": 0},
            }
            part = _FakePartition(meta)
            vision_weights = (0.0, 1.0, 0.0, 0.0, 50.0, 0.0)

            bal_sampler = IdentityWindowSampler(dp_size=2, placement="balanced")
            r0, _ = bal_sampler.sample(
                [0, 1, 2, 3],
                batch_size=2,
                task_name="actor_train",
                partition_id="train_0",
                dp_rank=0,
                batch_index=0,
                partition=part,
                cost_weights=vision_weights,
            )
            r1, _ = bal_sampler.sample(
                [0, 1, 2, 3],
                batch_size=2,
                task_name="actor_train",
                partition_id="train_0",
                dp_rank=1,
                batch_index=0,
                partition=part,
                cost_weights=vision_weights,
            )
            self.assertEqual(sorted(r0 + r1), [0, 1, 2, 3])
            self.assertEqual(sum(1 for i in r0 if i in (0, 1)), 1)
            self.assertEqual(sum(1 for i in r1 if i in (0, 1)), 1)

            # Streaming placement also respects runtime cost_weights while keeping
            # token_budget strictly on raw total_lengths (2000 tokens per DP).
            stream_sampler = IdentityWindowSampler(dp_size=2, placement="streaming", balance_unit_multiplier=2)
            s0, _ = stream_sampler.sample(
                [0, 1, 2, 3],
                batch_size=2,
                task_name="actor_train",
                partition_id="train_1",
                dp_rank=0,
                dp_size=2,
                token_budget=2000,
                batch_index=0,
                partition=part,
                production_done=True,
                cost_weights=vision_weights,
            )
            s1, _ = stream_sampler.sample(
                [0, 1, 2, 3],
                batch_size=2,
                task_name="actor_train",
                partition_id="train_1",
                dp_rank=1,
                dp_size=2,
                token_budget=2000,
                batch_index=0,
                partition=part,
                production_done=True,
                cost_weights=vision_weights,
            )
            self.assertEqual(sorted(s0 + s1), [0, 1, 2, 3])
            self.assertEqual(sum(1 for i in s0 if i in (0, 1)), 1)
            self.assertEqual(sum(1 for i in s1 if i in (0, 1)), 1)
        finally:
            if injected_tq:
                sys.modules.pop("transfer_queue", None)
                sys.modules.pop("relax.utils.data.identity_window_sampler", None)


if __name__ == "__main__":
    unittest.main()
