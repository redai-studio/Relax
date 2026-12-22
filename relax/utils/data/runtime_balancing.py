# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Runtime-aware microbatch cost model and cross-DP load balancer (V4 P1-H).

Design highlights:
- Microbatch-level additive feature vector (no post-hoc communication inputs):
    x_b = [1, sum(L_i), dense_frac * sum(L_i^2), sparse_frac * sum(L_i * k_i),
           sum(vision_patches), padding_tokens]
- Non-negative robust regression via IRLS + projected coordinate descent:
    min_{beta >= 0} sum_b Huber_delta(t_b - x_b^T beta) + lam * ||beta - beta_0||^2
  where beta_0 comes from a calibrated analytical FLOPs prior.
- Holdout validation gate: automatically falls back to KK / first-fit whenever
  bucket data is cold, holdout error degrades, or any capacity / DP microbatch
  alignment / VPP invariant fails.
- Cross-DP assignment optimizer that minimizes predicted makespan max_r T_r
  while strictly preserving token capacity, oversized-singleton isolation,
  exact sample conservation, and uniform microbatch counts across all DP ranks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class CostBucketKey:
    """Bucket key isolating cost parameters per runtime regime."""

    model_type: str = "default"
    hardware: str = "default"
    backend: str = "megatron"
    tp_size: int = 1
    pp_size: int = 1
    cp_size: int = 1
    ep_size: int = 1
    precision: str = "bf16"
    phase: str = "train"


@dataclass(frozen=True)
class LayerMixProfile:
    """Layer composition weights for hybrid dense / linear (GDN) / sparse
    (QSA/DSA) models."""

    dense_attn_fraction: float = 1.0
    linear_attn_fraction: float = 0.0
    sparse_attn_fraction: float = 0.0

    def __post_init__(self) -> None:
        for val in (self.dense_attn_fraction, self.linear_attn_fraction, self.sparse_attn_fraction):
            if val < 0.0 or not math.isfinite(val):
                raise ValueError("LayerMixProfile fractions must be finite and non-negative")


@dataclass(frozen=True)
class SampleCostSpec:
    """Pre-execution observable cost attributes for a single packed sample."""

    sample_idx: int
    seq_len: int
    vision_patches: int = 0
    sparse_budget: int = 0
    padding_tokens: int = 0

    def __post_init__(self) -> None:
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if self.vision_patches < 0 or self.sparse_budget < 0 or self.padding_tokens < 0:
            raise ValueError("vision_patches, sparse_budget and padding_tokens must be >= 0")


FEATURE_SCALES: tuple[float, ...] = (
    1.0,  # bias (constant per-microbatch launch overhead)
    1e3,  # sum(L_i) in k-tokens
    1e6,  # dense_frac * sum(L_i^2) in (k-tokens)^2
    1e6,  # sparse_frac * sum(L_i * sparse_budget) in M-ops
    1e3,  # sum(vision_patches) in k-patches
    1e3,  # padding_tokens in k-tokens
)


def extract_microbatch_features(
    samples: Sequence[SampleCostSpec],
    *,
    layer_mix: LayerMixProfile = LayerMixProfile(),
    extra_padding_tokens: int = 0,
) -> tuple[float, ...]:
    """Build scaled, non-negative microbatch feature vector x_b."""
    sum_l = sum(s.seq_len for s in samples)
    sum_l2 = sum(s.seq_len * s.seq_len for s in samples)
    sum_sparse = sum(s.seq_len * s.sparse_budget for s in samples)
    sum_vision = sum(s.vision_patches for s in samples)
    sum_pad = sum(s.padding_tokens for s in samples) + max(0, int(extra_padding_tokens))

    raw = (
        1.0,
        float(sum_l),
        float(sum_l2) * layer_mix.dense_attn_fraction,
        float(sum_sparse) * layer_mix.sparse_attn_fraction,
        float(sum_vision),
        float(sum_pad),
    )
    return tuple(val / scale for val, scale in zip(raw, FEATURE_SCALES, strict=True))


@dataclass(frozen=True)
class MicrobatchObservation:
    """Measured microbatch forward/backward duration (in milliseconds)."""

    features: tuple[float, ...]
    duration_ms: float
    is_warmup: bool = False
    is_anomalous: bool = False


def fit_nonnegative_huber_ridge(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    prior_beta: Sequence[float],
    *,
    huber_delta: float = 5.0,
    prior_reg: float = 1e-2,
    irls_iters: int = 20,
    cd_iters: int = 40,
) -> tuple[float, ...]:
    """Solve min_{beta >= 0} sum_b Huber_delta(t_b - x_b^T beta) + lam * ||beta - beta_0||^2.

    Pure-Python IRLS + projected Gauss-Seidel solver (zero external deps).
    Guarantees beta_j >= 0 for all j and shrinks cleanly toward prior_beta when
    observations are scarce or collinear.
    """
    n_samples = len(features)
    n_dim = len(prior_beta)
    if n_samples != len(targets):
        raise ValueError("features and targets length mismatch")
    if huber_delta <= 0.0 or prior_reg < 0.0:
        raise ValueError("huber_delta must be > 0 and prior_reg >= 0")

    beta0 = [max(0.0, float(v)) for v in prior_beta]
    if n_samples == 0:
        return tuple(beta0)

    beta = list(beta0)
    lam = float(prior_reg)

    for _ in range(irls_iters):
        outer_prev_beta = list(beta)
        # Compute IRLS weights for Huber loss: w_i = 1 if |r_i| <= delta else delta / |r_i|.
        weights: list[float] = []
        for x, y in zip(features, targets, strict=True):
            pred = math.fsum(bj * xj for bj, xj in zip(beta, x, strict=True))
            resid = abs(y - pred)
            weights.append(1.0 if resid <= huber_delta else huber_delta / resid)

        # Solve weighted non-negative ridge subproblem via projected coordinate descent:
        #   min_{beta >= 0} 0.5 * sum_i w_i (y_i - x_i^T beta)^2 + 0.5 * lam * ||beta - beta0||^2
        # Maintain residuals r_i = y_i - x_i^T beta for O(N * D) sweeps.
        residuals = [
            y - math.fsum(bj * xj for bj, xj in zip(beta, x, strict=True))
            for x, y in zip(features, targets, strict=True)
        ]
        for _ in range(cd_iters):
            sweep_delta = 0.0
            for j in range(n_dim):
                denom = lam
                numer = lam * beta0[j]
                old_bj = beta[j]
                for i in range(n_samples):
                    x_ij = features[i][j]
                    if x_ij == 0.0:
                        continue
                    w_i = weights[i]
                    denom += w_i * x_ij * x_ij
                    numer += w_i * x_ij * (residuals[i] + old_bj * x_ij)
                if denom <= 0.0:
                    continue
                new_bj = max(0.0, numer / denom)
                diff = new_bj - old_bj
                if diff != 0.0:
                    beta[j] = new_bj
                    for i in range(n_samples):
                        x_ij = features[i][j]
                        if x_ij != 0.0:
                            residuals[i] -= diff * x_ij
                    sweep_delta = max(sweep_delta, abs(diff))
            if sweep_delta < 1e-8:
                break
        outer_delta = max(abs(a - b) for a, b in zip(beta, outer_prev_beta, strict=True))
        if outer_delta < 1e-7:
            break

    return tuple(beta)


class MicrobatchRuntimeCostModel:
    """Bucketed runtime cost estimator with analytical prior and holdout
    gating."""

    def __init__(
        self,
        *,
        prior_beta: Sequence[float] = (1.0, 2.0, 0.5, 0.1, 0.3, 0.1),
        layer_mix: LayerMixProfile = LayerMixProfile(),
        huber_delta: float = 5.0,
        prior_reg: float = 1e-1,
        min_fit_samples: int = 16,
        max_history: int = 256,
        holdout_fraction: float = 0.2,
    ) -> None:
        if len(prior_beta) != len(FEATURE_SCALES):
            raise ValueError(f"prior_beta must have {len(FEATURE_SCALES)} elements")
        if min_fit_samples < 4:
            raise ValueError("min_fit_samples must be >= 4")
        self.prior_beta = tuple(max(0.0, float(v)) for v in prior_beta)
        self.layer_mix = layer_mix
        self.huber_delta = huber_delta
        self.prior_reg = prior_reg
        self.min_fit_samples = min_fit_samples
        self.max_history = max_history
        self.holdout_fraction = holdout_fraction

        self._observations: dict[CostBucketKey, list[MicrobatchObservation]] = {}
        self._fitted_beta: dict[CostBucketKey, tuple[float, ...]] = {}
        self._holdout_passed: dict[CostBucketKey, bool] = {}

    def record(self, bucket: CostBucketKey, obs: MicrobatchObservation) -> None:
        if obs.is_warmup or obs.is_anomalous:
            return
        if not math.isfinite(obs.duration_ms) or obs.duration_ms <= 0.0:
            return
        if len(obs.features) != len(FEATURE_SCALES):
            raise ValueError("observation feature length mismatch")
        hist = self._observations.setdefault(bucket, [])
        hist.append(obs)
        if len(hist) > self.max_history:
            del hist[: -self.max_history]

    def fit(self, bucket: CostBucketKey) -> tuple[bool, float | None, float | None]:
        """Fit bucket parameters and run chronological holdout validation.

        Returns ``(passed_holdout, fitted_mae, prior_mae)``.
        """
        hist = self._observations.get(bucket, [])
        if len(hist) < self.min_fit_samples:
            self._fitted_beta.pop(bucket, None)
            self._holdout_passed[bucket] = False
            return False, None, None

        holdout_n = max(2, int(round(len(hist) * self.holdout_fraction)))
        train_obs = hist[:-holdout_n]
        val_obs = hist[-holdout_n:]
        if len(train_obs) < 2:
            self._holdout_passed[bucket] = False
            return False, None, None

        beta = fit_nonnegative_huber_ridge(
            [o.features for o in train_obs],
            [o.duration_ms for o in train_obs],
            self.prior_beta,
            huber_delta=self.huber_delta,
            prior_reg=self.prior_reg,
        )

        fitted_mae = sum(abs(o.duration_ms - self._dot(o.features, beta)) for o in val_obs) / len(val_obs)
        prior_mae = sum(abs(o.duration_ms - self._dot(o.features, self.prior_beta)) for o in val_obs) / len(val_obs)

        # Require fitted model to strictly beat the analytical prior on holdout MAE.
        passed = math.isfinite(fitted_mae) and math.isfinite(prior_mae) and fitted_mae < prior_mae
        self._holdout_passed[bucket] = passed
        if passed:
            # Refit on all observations once holdout gate passes.
            self._fitted_beta[bucket] = fit_nonnegative_huber_ridge(
                [o.features for o in hist],
                [o.duration_ms for o in hist],
                self.prior_beta,
                huber_delta=self.huber_delta,
                prior_reg=self.prior_reg,
            )
        else:
            self._fitted_beta.pop(bucket, None)
        return passed, fitted_mae, prior_mae

    def merge_observations(
        self,
        bucket: CostBucketKey,
        observations: Sequence[MicrobatchObservation],
    ) -> None:
        """Append observations gathered from peer DP ranks into ``bucket``."""
        for obs in observations:
            self.record(bucket, obs)

    def export_state(self) -> dict[str, Any]:
        """Serialize fitted parameters and holdout flags for cross-DP
        broadcast.

        Callers in distributed training should fit on DP rank 0 and broadcast
        this payload to all peer DP ranks so every rank produces identical
        plans.
        """
        return {
            "fitted_beta": {k: list(v) for k, v in self._fitted_beta.items()},
            "holdout_passed": dict(self._holdout_passed),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        """Load fitted parameters broadcast from DP rank 0."""
        self._fitted_beta = {k: tuple(float(x) for x in v) for k, v in state.get("fitted_beta", {}).items()}
        self._holdout_passed = {k: bool(v) for k, v in state.get("holdout_passed", {}).items()}

    def is_bucket_ready(self, bucket: CostBucketKey) -> bool:
        return bool(self._holdout_passed.get(bucket, False) and bucket in self._fitted_beta)

    def export_cost_weights(self, bucket: CostBucketKey) -> tuple[float, ...] | None:
        """Return validated 6-element cost weights for cross-DP TransferQueue
        samplers, or ``None`` while cold-starting / falling back."""
        if not self.is_bucket_ready(bucket):
            return None
        return self._fitted_beta[bucket]

    def observation_count(self, bucket: CostBucketKey) -> int:
        return len(self._observations.get(bucket, ()))

    def get_beta(self, bucket: CostBucketKey) -> tuple[float, ...]:
        return self._fitted_beta.get(bucket, self.prior_beta)

    def predict_microbatch_ms(
        self,
        samples: Sequence[SampleCostSpec],
        *,
        bucket: CostBucketKey = CostBucketKey(),
        extra_padding_tokens: int = 0,
    ) -> float:
        feats = extract_microbatch_features(
            samples, layer_mix=self.layer_mix, extra_padding_tokens=extra_padding_tokens
        )
        return self._dot(feats, self.get_beta(bucket))

    def predict_sample_marginal_ms(
        self,
        sample: SampleCostSpec,
        *,
        bucket: CostBucketKey = CostBucketKey(),
    ) -> float:
        """Marginal cost of one sample excluding constant per-microbatch launch
        bias."""
        feats = extract_microbatch_features([sample], layer_mix=self.layer_mix)
        beta = self.get_beta(bucket)
        return math.fsum(f * b for f, b in zip(feats[1:], beta[1:], strict=True))

    @staticmethod
    def _dot(x: Sequence[float], beta: Sequence[float]) -> float:
        return math.fsum(xi * bi for xi, bi in zip(x, beta, strict=True))


class MicrobatchTimingCollector:
    """Async CUDA-Event (or injected clock) microbatch duration collector."""

    def __init__(self, *, warmup_steps: int = 2, max_pending: int = 256) -> None:
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self.warmup_steps = max(0, warmup_steps)
        self.max_pending = max_pending
        self._step_count = 0
        self._pending: list[tuple[CostBucketKey, tuple[float, ...], Any, Any, bool, float]] = []

    def record_cpu_timing(
        self,
        model: MicrobatchRuntimeCostModel,
        bucket: CostBucketKey,
        features: tuple[float, ...],
        duration_ms: float,
        *,
        is_anomalous: bool = False,
        divisor: float = 1.0,
    ) -> MicrobatchObservation | None:
        is_warmup = self._step_count < self.warmup_steps
        self._step_count += 1
        scale = float(divisor) if divisor > 0.0 and math.isfinite(divisor) else 1.0
        scaled_ms = float(duration_ms) / scale
        obs = MicrobatchObservation(
            features=features,
            duration_ms=scaled_ms,
            is_warmup=is_warmup,
            is_anomalous=is_anomalous,
        )
        model.record(bucket, obs)
        if obs.is_warmup or obs.is_anomalous or not math.isfinite(obs.duration_ms) or obs.duration_ms <= 0.0:
            return None
        return obs

    def start_cuda_microbatch(
        self,
        bucket: CostBucketKey,
        features: tuple[float, ...],
        *,
        is_anomalous: bool = False,
        divisor: float = 1.0,
    ) -> Any:
        """Record start CUDA event on current stream; returns opaque handle."""
        import torch

        if not torch.cuda.is_available():
            return None
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        scale = float(divisor) if divisor > 0.0 and math.isfinite(divisor) else 1.0
        return (bucket, features, start_ev, end_ev, is_anomalous, scale)

    def end_cuda_microbatch(self, handle: Any) -> None:
        if handle is None:
            return
        if len(handle) == 5:
            bucket, features, start_ev, end_ev, is_anomalous = handle
            handle = (bucket, features, start_ev, end_ev, is_anomalous, 1.0)
        else:
            _, _, _, end_ev, _, _ = handle
        end_ev.record()
        self._pending.append(handle)
        if len(self._pending) > self.max_pending:
            del self._pending[: len(self._pending) - self.max_pending]

    def flush_cuda_observations(self, model: MicrobatchRuntimeCostModel) -> list[MicrobatchObservation]:
        """Harvest completed CUDA events without stalling active kernels.

        Returns the list of newly accepted (non-warmup, non-anomalous)
        observations recorded into ``model`` during this flush.
        """
        if not self._pending:
            return []
        accepted: list[MicrobatchObservation] = []
        remaining = []
        for item in self._pending:
            bucket, features, start_ev, end_ev, is_anomalous, divisor = item
            if end_ev.query():
                elapsed_ms = float(start_ev.elapsed_time(end_ev))
                obs = self.record_cpu_timing(
                    model,
                    bucket,
                    features,
                    elapsed_ms,
                    is_anomalous=is_anomalous,
                    divisor=divisor,
                )
                if obs is not None:
                    accepted.append(obs)
            else:
                remaining.append(item)
        self._pending = remaining
        return accepted

    def flush_cuda_events(self, model: MicrobatchRuntimeCostModel) -> int:
        """Harvest completed CUDA events and return accepted observation
        count."""
        return len(self.flush_cuda_observations(model))


@dataclass(frozen=True)
class DPBalancingPlan:
    """Validated cross-DP sample assignment and synchronized microbatch
    plan."""

    rank_sample_indices: tuple[tuple[int, ...], ...]
    rank_microbatches: tuple[tuple[tuple[int, ...], ...], ...]
    rank_dummy_offsets: tuple[frozenset[int], ...]
    num_microbatches: int
    predicted_rank_ms: tuple[float, ...]
    used_runtime_model: bool
    fallback_reason: str | None = None

    @property
    def predicted_makespan_ms(self) -> float:
        return max(self.predicted_rank_ms, default=0.0)


def _pack_ffd_capacity_safe(specs: Sequence[SampleCostSpec], capacity: int) -> list[list[SampleCostSpec]]:
    """Deterministic seqlen First-Fit Decreasing (FFD) capacity-safe
    packing."""
    ordered = sorted(specs, key=lambda s: (s.seq_len, -s.sample_idx), reverse=True)
    packs: list[list[SampleCostSpec]] = []
    pack_tokens: list[int] = []
    for s in ordered:
        placed = False
        for idx, tok in enumerate(pack_tokens):
            if tok + s.seq_len <= capacity and pack_tokens[idx] <= capacity:
                packs[idx].append(s)
                pack_tokens[idx] += s.seq_len
                placed = True
                break
        if not placed:
            packs.append([s])
            pack_tokens.append(s.seq_len)
    return packs


def _pack_rank_first_fit_capacity_safe(
    specs: Sequence[SampleCostSpec],
    capacity: int,
    num_microbatches: int,
    cost_model: MicrobatchRuntimeCostModel,
    bucket: CostBucketKey,
    *,
    use_runtime_cost: bool = True,
) -> tuple[list[list[SampleCostSpec]], set[int]]:
    """Pack samples into exactly ``num_microbatches`` capacity-safe
    microbatches.

    Oversized singletons (> capacity) are isolated into their own microbatch.
    If cost-based worst-fit packing exceeds ``num_microbatches``, automatically
    falls back to capacity-safe seqlen FFD so feasible batches never abort. If
    fewer real packs are created than ``num_microbatches``, splittable packs
    are split first before padding with dummy copies of the cheapest pack.
    """
    if not specs:
        raise ValueError("each DP rank must receive at least one sample")

    if use_runtime_cost:
        ordered = sorted(
            specs,
            key=lambda s: (cost_model.predict_sample_marginal_ms(s, bucket=bucket), s.seq_len, -s.sample_idx),
            reverse=True,
        )
        packs: list[list[SampleCostSpec]] = []
        pack_tokens: list[int] = []
        pack_costs: list[float] = []

        for s in ordered:
            s_cost = cost_model.predict_sample_marginal_ms(s, bucket=bucket)
            best_idx = None
            for idx, tok in enumerate(pack_tokens):
                if tok + s.seq_len <= capacity and (len(packs[idx]) == 0 or pack_tokens[idx] <= capacity):
                    if best_idx is None or pack_costs[idx] < pack_costs[best_idx]:
                        best_idx = idx
            if best_idx is None:
                packs.append([s])
                pack_tokens.append(s.seq_len)
                pack_costs.append(s_cost)
            else:
                packs[best_idx].append(s)
                pack_tokens[best_idx] += s.seq_len
                pack_costs[best_idx] += s_cost

        if len(packs) > num_microbatches:
            packs = _pack_ffd_capacity_safe(specs, capacity)
            pack_tokens = [sum(s.seq_len for s in p) for p in packs]
            pack_costs = [sum(cost_model.predict_sample_marginal_ms(s, bucket=bucket) for s in p) for p in packs]
    else:
        packs = _pack_ffd_capacity_safe(specs, capacity)
        pack_tokens = [sum(s.seq_len for s in p) for p in packs]
        pack_costs = [float(t) for t in pack_tokens]

    if len(packs) > num_microbatches:
        raise ValueError(f"capacity-safe packing needs {len(packs)} > num_microbatches={num_microbatches}")

    # Split heaviest multi-sample packs before resorting to dummy padding.
    while len(packs) < num_microbatches:
        splittable = [idx for idx, p in enumerate(packs) if len(p) > 1]
        if not splittable:
            break
        heaviest = max(splittable, key=lambda idx: (pack_costs[idx], pack_tokens[idx]))
        moved = packs[heaviest].pop()
        moved_cost = (
            cost_model.predict_sample_marginal_ms(moved, bucket=bucket) if use_runtime_cost else float(moved.seq_len)
        )
        pack_tokens[heaviest] -= moved.seq_len
        pack_costs[heaviest] -= moved_cost
        packs.append([moved])
        pack_tokens.append(moved.seq_len)
        pack_costs.append(moved_cost)

    dummy_offsets: set[int] = set()
    if len(packs) < num_microbatches:
        cheapest_idx = min(range(len(packs)), key=lambda idx: (pack_costs[idx], pack_tokens[idx]))
        cheapest_pack = list(packs[cheapest_idx])
        for offset in range(len(packs), num_microbatches):
            packs.append(list(cheapest_pack))
            dummy_offsets.add(offset)

    # Strict capacity verification (non-singleton packs must never exceed capacity).
    for p in packs:
        tot = sum(s.seq_len for s in p)
        if tot > capacity and len(p) > 1:
            raise RuntimeError(f"packed microbatch overflow: {tot} > {capacity}")

    return packs, dummy_offsets


def _min_required_microbatches(specs: Sequence[SampleCostSpec], capacity: int) -> int:
    return max(1, len(_pack_ffd_capacity_safe(specs, capacity)))


def _round_up(value: int, multiple: int) -> int:
    if multiple <= 1:
        return max(1, value)
    return max(multiple, ((value + multiple - 1) // multiple) * multiple)


def plan_dp_runtime_balanced_partitions(
    samples: Sequence[SampleCostSpec],
    *,
    dp_size: int,
    token_capacity: int,
    cost_model: MicrobatchRuntimeCostModel,
    bucket: CostBucketKey = CostBucketKey(),
    vpp_group_size: int = 1,
    require_fitted_model: bool = True,
    max_local_search_steps: int = 64,
) -> DPBalancingPlan:
    """Assign samples across DP ranks and pack synchronized microbatches.

    Minimizes predicted makespan ``max_r T_r`` across DP ranks while guaranteeing:
    - Exact sample conservation (every sample assigned to exactly one rank/pack).
    - Token capacity safety (only indivisible singletons may exceed capacity).
    - Identical ``num_microbatches`` across all DP ranks, aligned to ``vpp_group_size``.
    - Automatic fallback to seqlen-based LPT when the runtime model is not ready.
    """
    if dp_size <= 0:
        raise ValueError("dp_size must be positive")
    if token_capacity <= 0:
        raise ValueError("token_capacity must be positive")
    if len(samples) < dp_size:
        raise ValueError(f"number of samples ({len(samples)}) < dp_size ({dp_size})")

    use_runtime = (not require_fitted_model) or cost_model.is_bucket_ready(bucket)
    fallback_reason = None if use_runtime else "bucket_model_not_ready_using_seqlen_fallback"

    if use_runtime:
        item_cost = {s.sample_idx: cost_model.predict_sample_marginal_ms(s, bucket=bucket) for s in samples}
    else:
        item_cost = {s.sample_idx: float(s.seq_len) for s in samples}

    # Phase 1: LPT greedy assignment across DP ranks (ensuring >= 1 sample per rank).
    ordered = sorted(samples, key=lambda s: (item_cost[s.sample_idx], s.seq_len, -s.sample_idx), reverse=True)
    rank_buckets: list[list[SampleCostSpec]] = [[] for _ in range(dp_size)]
    rank_loads: list[float] = [0.0 for _ in range(dp_size)]

    for s in ordered:
        # Prefer empty ranks first so no rank is starved.
        empty_ranks = [r for r in range(dp_size) if not rank_buckets[r]]
        target = (
            empty_ranks[0] if empty_ranks else min(range(dp_size), key=lambda r: (rank_loads[r], len(rank_buckets[r])))
        )
        rank_buckets[target].append(s)
        rank_loads[target] += item_cost[s.sample_idx]

    # Phase 2: 1-opt makespan refinement (move a sample from the slowest rank to
    # the lightest rank if it strictly reduces max_r load without emptying a rank).
    for _ in range(max_local_search_steps):
        slowest = max(range(dp_size), key=lambda r: rank_loads[r])
        lightest = min(range(dp_size), key=lambda r: rank_loads[r])
        if slowest == lightest or len(rank_buckets[slowest]) <= 1:
            break
        current_max = rank_loads[slowest]
        best_move = None
        best_new_max = current_max
        for idx, cand in enumerate(rank_buckets[slowest]):
            c = item_cost[cand.sample_idx]
            new_slow = rank_loads[slowest] - c
            new_light = rank_loads[lightest] + c
            new_pair_max = max(new_slow, new_light)
            if new_pair_max + 1e-9 < best_new_max:
                best_new_max = new_pair_max
                best_move = idx
        if best_move is None:
            break
        moved = rank_buckets[slowest].pop(best_move)
        c = item_cost[moved.sample_idx]
        rank_loads[slowest] -= c
        rank_buckets[lightest].append(moved)
        rank_loads[lightest] += c

    # Phase 2b: Low-row dummy-avoidance repair (mirroring sft_dp_balance.py).
    # If any rank has fewer real samples than the synchronized microbatch count,
    # borrow the lowest-cost sample from a surplus rank so a single long-tail
    # sample does not have to be duplicated as a full-cost dummy microbatch.
    avg_rows = len(samples) // dp_size
    for _ in range(len(samples)):
        required_k = max(_min_required_microbatches(rb, token_capacity) for rb in rank_buckets)
        synced_num_mbs = _round_up(required_k, vpp_group_size)
        target_rows = min(avg_rows, synced_num_mbs)
        underfilled = [r for r in range(dp_size) if len(rank_buckets[r]) < target_rows]
        if not underfilled:
            break
        donors = [r for r in range(dp_size) if len(rank_buckets[r]) > target_rows]
        if not donors:
            break
        dst = underfilled[0]
        src = max(donors, key=lambda r: (len(rank_buckets[r]), rank_loads[r]))
        cand_idx = min(range(len(rank_buckets[src])), key=lambda idx: item_cost[rank_buckets[src][idx].sample_idx])
        moved = rank_buckets[src].pop(cand_idx)
        c = item_cost[moved.sample_idx]
        rank_loads[src] -= c
        rank_buckets[dst].append(moved)
        rank_loads[dst] += c

    # Phase 3: Compute synchronized num_microbatches across all DP ranks (VPP-aligned).
    required_k = max(_min_required_microbatches(rb, token_capacity) for rb in rank_buckets)
    synced_num_mbs = _round_up(required_k, vpp_group_size)

    rank_mbs: list[tuple[tuple[int, ...], ...]] = []
    rank_dummies: list[frozenset[int]] = []
    predicted_rank_ms: list[float] = []
    seen_indices: list[int] = []

    for rb in rank_buckets:
        packs, dummy_offsets = _pack_rank_first_fit_capacity_safe(
            rb,
            token_capacity,
            synced_num_mbs,
            cost_model,
            bucket,
            use_runtime_cost=use_runtime,
        )
        mb_indices = tuple(tuple(s.sample_idx for s in p) for p in packs)
        rank_mbs.append(mb_indices)
        rank_dummies.append(frozenset(dummy_offsets))

        total_ms = sum(cost_model.predict_microbatch_ms(p, bucket=bucket) for p in packs)
        predicted_rank_ms.append(total_ms)
        for offset, p in enumerate(packs):
            if offset not in dummy_offsets:
                seen_indices.extend(s.sample_idx for s in p)

    expected_indices = sorted(s.sample_idx for s in samples)
    if sorted(seen_indices) != expected_indices:
        raise RuntimeError("DP runtime balancing violated exact sample conservation")

    return DPBalancingPlan(
        rank_sample_indices=tuple(tuple(s.sample_idx for s in rb) for rb in rank_buckets),
        rank_microbatches=tuple(rank_mbs),
        rank_dummy_offsets=tuple(rank_dummies),
        num_microbatches=synced_num_mbs,
        predicted_rank_ms=tuple(predicted_rank_ms),
        used_runtime_model=use_runtime,
        fallback_reason=fallback_reason,
    )


def pack_local_runtime_balanced_microbatches(
    samples: Sequence[SampleCostSpec],
    *,
    num_microbatches: int,
    token_capacity: int,
    cost_model: MicrobatchRuntimeCostModel,
    bucket: CostBucketKey = CostBucketKey(),
) -> tuple[list[list[int]], set[int]]:
    """Pack one DP rank's samples into an exact synchronized
    ``num_microbatches``."""
    packs, dummy_offsets = _pack_rank_first_fit_capacity_safe(
        samples, token_capacity, num_microbatches, cost_model, bucket
    )
    return [[s.sample_idx for s in p] for p in packs], dummy_offsets


def pack_padded_runtime_balanced_microbatches(
    samples: Sequence[SampleCostSpec],
    *,
    max_tokens_per_gpu: int,
    cost_model: MicrobatchRuntimeCostModel,
    bucket: CostBucketKey = CostBucketKey(),
) -> list[list[int]]:
    """Pack samples for padded-tensor backends (e.g. ``fsdp_turbo``) under
    ``len(mb) * max(seq_len) <= max_tokens_per_gpu``.

    Groups similar sequence lengths while minimizing marginal predicted
    microbatch runtime (accounting for padding waste and visual patches).
    Single over-budget samples stay in their own 1-sample microbatch.
    """
    if not samples:
        return []
    if max_tokens_per_gpu <= 0:
        raise ValueError(f"max_tokens_per_gpu must be positive, got {max_tokens_per_gpu}")

    ordered = sorted(
        samples,
        key=lambda s: (
            s.seq_len,
            cost_model.predict_sample_marginal_ms(s, bucket=bucket),
            -s.sample_idx,
        ),
        reverse=True,
    )
    bins: list[list[SampleCostSpec]] = []
    bin_max_lens: list[int] = []
    bin_sum_lens: list[int] = []
    bin_costs: list[float] = []

    for spec in ordered:
        best_bin = -1
        best_score: tuple[float, float] | None = None
        for idx, cur_bin in enumerate(bins):
            new_max = max(bin_max_lens[idx], spec.seq_len)
            new_count = len(cur_bin) + 1
            if new_count * new_max > max_tokens_per_gpu:
                continue
            new_sum = bin_sum_lens[idx] + spec.seq_len
            new_pad = new_count * new_max - new_sum
            new_cost = cost_model.predict_microbatch_ms([*cur_bin, spec], bucket=bucket, extra_padding_tokens=new_pad)
            delta_cost = new_cost - bin_costs[idx]
            score = (delta_cost, new_cost)
            if best_score is None or score < best_score:
                best_score = score
                best_bin = idx

        if best_bin >= 0:
            bins[best_bin].append(spec)
            bin_max_lens[best_bin] = max(bin_max_lens[best_bin], spec.seq_len)
            bin_sum_lens[best_bin] += spec.seq_len
            new_pad = len(bins[best_bin]) * bin_max_lens[best_bin] - bin_sum_lens[best_bin]
            bin_costs[best_bin] = cost_model.predict_microbatch_ms(
                bins[best_bin], bucket=bucket, extra_padding_tokens=new_pad
            )
        else:
            bins.append([spec])
            bin_max_lens.append(spec.seq_len)
            bin_sum_lens.append(spec.seq_len)
            bin_costs.append(cost_model.predict_microbatch_ms([spec], bucket=bucket, extra_padding_tokens=0))

    return [[s.sample_idx for s in cur_bin] for cur_bin in bins]


def compute_sample_runtime_weight(
    meta: dict[str, Any] | None,
    *,
    cost_weights: Sequence[float] | None = None,
    default_length: int = 1,
    scale_factor: int = 1000,
) -> int:
    """Compute a positive integer cross-DP balancing weight for one sample.

    Delegates to ``transfer_queue.sampler.runtime_cost.compute_sample_runtime_weight``
    when the upstream TransferQueue support is installed, and otherwise uses
    the identical pure-Python formula so Relax remains compatible with older
    pinned TransferQueue revisions.
    """
    try:
        from transfer_queue.sampler.runtime_cost import (
            compute_sample_runtime_weight as _tq_compute_sample_runtime_weight,
        )
    except ImportError:
        _tq_compute_sample_runtime_weight = None

    if _tq_compute_sample_runtime_weight is not None:
        return _tq_compute_sample_runtime_weight(
            meta,
            cost_weights=cost_weights,
            default_length=default_length,
            scale_factor=scale_factor,
        )

    info = meta if isinstance(meta, dict) else {}
    raw_cost = info.get("runtime_cost")
    if raw_cost is not None:
        cost_val = float(raw_cost)
        if math.isfinite(cost_val) and cost_val > 0.0:
            return max(1, int(round(cost_val * scale_factor)))

    total_len = int(info.get("total_lengths", default_length))
    if cost_weights is None:
        return max(1, total_len)

    weights = tuple(float(w) for w in cost_weights)
    if len(weights) != len(FEATURE_SCALES):
        raise ValueError(f"cost_weights must have length {len(FEATURE_SCALES)}, got {len(weights)}")
    if any(not math.isfinite(w) or w < 0.0 for w in weights):
        raise ValueError("cost_weights entries must be finite and non-negative")

    dense_frac = float(info.get("dense_attn_fraction", 1.0))
    sparse_frac = float(info.get("sparse_attn_fraction", 0.0))
    sparse_budget = int(info.get("sparse_budget", 0) or 0)
    vision_patches = int(info.get("vision_patches", 0) or 0)
    padding_tokens = int(info.get("padding_tokens", 0) or 0)

    raw_features = (
        1.0,
        float(total_len),
        float(total_len * total_len) * max(0.0, dense_frac),
        float(total_len * sparse_budget) * max(0.0, sparse_frac),
        float(vision_patches),
        float(padding_tokens),
    )
    scaled_features = (val / scale for val, scale in zip(raw_features, FEATURE_SCALES, strict=True))
    predicted_ms = math.fsum(f * w for f, w in zip(scaled_features, weights, strict=True))
    if not math.isfinite(predicted_ms) or predicted_ms <= 0.0:
        return max(1, total_len)
    return max(1, int(round(predicted_ms * scale_factor)))


def extract_sample_vision_patches(rollout_data: Any, num_samples: int) -> list[int]:
    """Best-effort per-sample visual patch count extraction via shared grid
    helper (works for both dict and TensorDict payloads across backends)."""
    mm_inputs = rollout_data.get("multimodal_train_inputs", None) if hasattr(rollout_data, "get") else None
    if not isinstance(mm_inputs, Sequence) or len(mm_inputs) != num_samples:
        return [0] * num_samples
    from relax.utils.utils import _extract_image_grids

    counts: list[int] = []
    for entry in mm_inputs:
        if entry is None:
            counts.append(0)
            continue
        grids = _extract_image_grids(entry)
        counts.append(sum(t * h * w for t, h, w in grids))
    return counts


def build_runtime_cost_bucket(
    args: Any,
    *,
    backend: str | None = None,
    tp_size: int | None = None,
    pp_size: int | None = None,
    cp_size: int | None = None,
    ep_size: int | None = None,
    phase: str = "train",
) -> CostBucketKey:
    """Build a consistent :class:`CostBucketKey` across training backends."""
    resolved_backend = str(backend or getattr(args, "train_backend", "megatron") or "megatron")
    return CostBucketKey(
        model_type=str(getattr(args, "hf_checkpoint", "default") or "default"),
        backend=resolved_backend,
        tp_size=int(tp_size if tp_size is not None else (getattr(args, "tensor_model_parallel_size", 1) or 1)),
        pp_size=int(pp_size if pp_size is not None else (getattr(args, "pipeline_model_parallel_size", 1) or 1)),
        cp_size=int(cp_size if cp_size is not None else (getattr(args, "context_parallel_size", 1) or 1)),
        ep_size=int(ep_size if ep_size is not None else (getattr(args, "expert_model_parallel_size", 1) or 1)),
        phase=phase,
    )


def validate_runtime_balancing_args(args: Any) -> None:
    """Validate runtime-aware balancing CLI flags at startup."""
    huber_delta = float(getattr(args, "runtime_balance_huber_delta", 5.0))
    prior_reg = float(getattr(args, "runtime_balance_prior_reg", 0.1))
    min_samples = int(getattr(args, "runtime_balance_min_samples", 16))
    if huber_delta <= 0.0:
        raise ValueError(f"--runtime-balance-huber-delta must be > 0, got {huber_delta}")
    if prior_reg < 0.0:
        raise ValueError(f"--runtime-balance-prior-reg must be >= 0, got {prior_reg}")
    if min_samples < 4:
        raise ValueError(f"--runtime-balance-min-samples must be >= 4, got {min_samples}")
    backend = str(getattr(args, "train_backend", "megatron") or "megatron")
    if backend not in ("megatron", "fsdp_turbo"):
        raise ValueError(
            f"--use-runtime-aware-balancing supports train_backend in ('megatron', 'fsdp_turbo'), got {backend!r}"
        )
    if backend == "megatron" and not getattr(args, "use_dynamic_batch_size", False):
        raise ValueError("--use-runtime-aware-balancing requires --use-dynamic-batch-size on megatron")
    if backend == "fsdp_turbo":
        max_tokens = getattr(args, "max_tokens_per_gpu", None)
        if not getattr(args, "use_dynamic_batch_size", False) and not (max_tokens and int(max_tokens) > 0):
            raise ValueError(
                "--use-runtime-aware-balancing on fsdp_turbo requires --max-tokens-per-gpu or --use-dynamic-batch-size"
            )
