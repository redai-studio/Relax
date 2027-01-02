# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Independent response, surrogate and gradient checks for FIPO."""

from __future__ import annotations

import math
import random
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from relax.algorithms import ALGORITHM_SPECS, get_algorithm
from relax.algorithms.fipo import (
    FIPOConfig,
    compute_discounted_future_kl,
    compute_discounted_future_kl_packed,
    compute_fipo_influence,
    compute_fipo_loss,
    compute_per_token_kl,
)
from relax.algorithms.policy import POLICY_LOSS_FNS, compute_policy_loss_for, policy_loss_fipo
from relax.utils.training import ppo_utils
from relax.utils.training.ppo_utils import compute_approx_kl, compute_policy_loss


METRICS = ("fipo_future_kl_mean", "fipo_influence_weight_mean", "fipo_safety_keep_ratio", "fipo_clipfrac")
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _oracle(values: torch.Tensor, active: torch.Tensor, participants: torch.Tensor, gamma: float) -> torch.Tensor:
    """Evaluate every (t, k) pair directly, tiling output rows to bound CI memory."""
    length = values.size(1)
    if length == 0:
        return values.double()
    terms = values.double().masked_fill(~(active & participants), 0)
    # Each row of the triangular matrix is a shifted copy of [1, gamma, ...].
    # Unfold creates a view in reverse row order without allocating L² doubles.
    powers = gamma ** torch.arange(length, dtype=torch.float64)
    matrix = torch.cat((powers.new_zeros(length - 1), powers)).unfold(0, length, 1)
    result = torch.cat([terms @ rows.T for rows in matrix.split(128)], dim=1)
    return result.flip(1).masked_fill(~active, 0)


@pytest.mark.parametrize(
    ("length", "chunk", "gamma"),
    [(1, 1, 0.0), (17, 1, 0.83), (13, 3, 1.0), (33, 7, 0.0), (63, 64, 0.91), (4096, 128, None), (8192, 512, 0.998)],
)
def test_fipo_scan_matches_direct_matrix(length: int, chunk: int, gamma: float | None) -> None:
    rng = torch.Generator().manual_seed(312)
    values = torch.randn(2, length, generator=rng, dtype=torch.float64)
    active = torch.rand(2, length, generator=rng) > 0.25
    participants = torch.rand(2, length, generator=rng) > 0.15
    expected = _oracle(values, active, participants, 0.5 ** (1 / 32) if gamma is None else gamma)
    actual = compute_discounted_future_kl(values, active, participants, gamma=gamma, chunk_size=chunk)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("shape", [(0, 4), (3, 0)])
def test_fipo_empty_scan_preserves_shape(shape: tuple[int, int]) -> None:
    result = compute_discounted_future_kl(torch.empty(shape, dtype=torch.float16))
    assert result.shape == shape and result.dtype == torch.float32


@pytest.mark.parametrize("decay", [1e-6, 5e-324])
def test_fipo_underflow_preserves_diagonal(decay: float) -> None:
    values = torch.tensor([[0.2, -3.0, 5.0]])
    assert torch.equal(compute_discounted_future_kl(values, decay_rate=decay), values)


@pytest.mark.parametrize("dtype", DTYPES)
def test_fipo_scan_subnormal_and_underflow_powers(dtype: torch.dtype) -> None:
    # An impulse exposes each power, including carries between blocks.
    impulse = torch.tensor([[0, 0, 0, 1]], dtype=dtype)
    for decay in (0.007, 0.006):
        result = compute_discounted_future_kl(impulse, decay_rate=decay, chunk_size=2)
        expected = result.new_tensor([[0.5 ** (d / decay) for d in (3, 2, 1, 0)]])
        assert result[0, -1] == 1 and result.isfinite().all()
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=0)


def test_fipo_fp32_long_context_half_life() -> None:
    impulse = torch.zeros(1, 8192)
    impulse[0, -1] = 1
    actual = compute_discounted_future_kl(impulse, decay_rate=1024)
    expected = 0.5 ** (torch.arange(8191, -1, -1, dtype=torch.float64) / 1024)
    # Rounding gamma to float32 before raising it to each distance accumulates drift.
    torch.testing.assert_close(actual[0].double(), expected, rtol=0, atol=1e-6)


def test_fipo_packed_boundaries_and_gaps() -> None:
    rows = [torch.tensor([1.0, 9.0, 7.0, 8.0]), torch.empty(0), torch.tensor([-3.0]), torch.tensor([3.0, 1.0])]
    masks = [torch.ones_like(row, dtype=torch.bool) for row in rows]
    masks[0][1] = False
    participants = [torch.ones_like(mask) for mask in masks]
    participants[0][2] = False
    actual = compute_discounted_future_kl_packed(rows, masks, participants, gamma=0.5, chunk_size=3)
    for row, mask, keep, output in zip(rows, masks, participants, actual, strict=True):
        expected = _oracle(row[None], mask[None], keep[None], 0.5)[0]
        torch.testing.assert_close(output.double(), expected)
    assert actual[0][0] == 2  # 1 + 8 / 2**3 even across the two distinct gaps.
    rows[-1] += 100
    changed = compute_discounted_future_kl_packed(rows, masks, participants, gamma=0.5, chunk_size=3)
    assert all(torch.equal(a, b) for a, b in zip(actual[:-1], changed[:-1], strict=True))


@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_fipo_log_ratio_direction(mode: str) -> None:
    old = torch.tensor([-4.0, -2.0, -3.0])
    new = torch.tensor([-3.0, -4.0, -3.0])
    expected = {
        "k1": [1.0, -2.0, 0.0],
        "k2": [0.5, 2.0, 0.0],
        "k3": [1 / math.e, math.exp(2) - 3, 0.0],
    }
    actual = compute_per_token_kl(old - new, mode)
    torch.testing.assert_close(actual, torch.tensor(expected[mode]))
    torch.testing.assert_close(actual, compute_approx_kl(new, old, mode))
    torch.testing.assert_close(compute_per_token_kl(torch.tensor([99.0, -99.0])), torch.tensor([-20.0, 20.0]))


def _loss(
    kl: torch.Tensor,
    advantages: torch.Tensor,
    masks: list[torch.Tensor],
    config: FIPOConfig,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    return compute_fipo_loss(
        ppo_kl=kl, advantages=advantages, eps_clip=0.2, eps_clip_high=0.3, config=config, loss_masks=masks
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fipo_zero_alpha_recovers_ppo_exactly(dtype: torch.dtype) -> None:
    rng = torch.Generator().manual_seed(501)
    kl = torch.randn(25, dtype=dtype, generator=rng, requires_grad=True)
    adv = torch.randn(25, dtype=dtype, generator=rng)
    expected, clip = compute_policy_loss(kl, adv, 0.2, 0.3)
    actual, frac, _ = _loss(kl, adv, [torch.ones(12), torch.ones(13)], FIPOConfig(alpha=0, dual_clip=None))
    assert torch.equal(actual, expected) and torch.equal(frac, clip)
    assert torch.equal(torch.autograd.grad(actual.sum(), kl)[0], torch.autograd.grad(expected.sum(), kl)[0])


@pytest.mark.parametrize("lengths", [[], [0], [0, 0], [3, 2]])
def test_fipo_no_active_tokens_keep_gradient_path(lengths: list[int]) -> None:
    kl = torch.full((sum(lengths),), float("nan"), requires_grad=True)
    loss, frac, metrics = _loss(kl, kl.detach(), [torch.zeros(n) for n in lengths], FIPOConfig())
    loss.sum().backward()
    assert torch.equal(kl.grad, torch.zeros_like(kl))
    assert torch.equal(loss, torch.zeros_like(kl)) and not frac.any()
    assert tuple(metrics) == METRICS
    for value in metrics.values():
        torch.testing.assert_close(value, torch.zeros_like(kl))


def test_fipo_loss_empty_response_between_active_rows() -> None:
    kl = torch.tensor([0.0, 0.0, -0.1, 0.0, 0.0], requires_grad=True)
    masks = [torch.ones(2), torch.empty(0), torch.ones(3)]
    loss, frac, _ = _loss(kl, torch.ones_like(kl), masks, FIPOConfig(gamma=1))
    torch.testing.assert_close(loss, torch.tensor([-1.0, -1.0, -math.exp(0.2), -1.0, -1.0]))
    torch.testing.assert_close(torch.autograd.grad(loss.sum(), kl)[0], -loss.detach())
    assert torch.equal(frac, torch.zeros_like(kl))


@pytest.mark.parametrize("dtype", DTYPES)
def test_fipo_zero_weight_and_zero_advantage_at_extreme_ratios(dtype: torch.dtype) -> None:
    kl = torch.tensor([-10000.0, -10000.0], dtype=dtype, requires_grad=True)
    adv = kl.new_tensor([-2, 0])
    mask = torch.ones_like(kl)
    config = FIPOConfig(clip_low=0, clip_high=0, safety_threshold=None, dual_clip=None)
    weight, metrics = compute_fipo_influence(kl[None], adv[None], mask[None], config)
    assert torch.equal(weight, torch.zeros_like(weight))
    assert metrics["fipo_safety_keep_ratio"].all()
    guarded, metrics = compute_fipo_influence(kl[None], adv[None], mask[None], replace(config, safety_threshold=2))
    torch.testing.assert_close(guarded, kl.new_tensor([[1, 0]]))
    torch.testing.assert_close(metrics["fipo_safety_keep_ratio"], torch.tensor([[0.0, 1.0]]))
    for settings in (config, FIPOConfig(alpha=0, dual_clip=None)):
        loss, frac, _ = _loss(kl, adv, [mask], settings)
        grad = torch.autograd.grad(loss.sum(), kl)[0]
        assert loss.isfinite().all() and grad.isfinite().all() and not frac.any()
        assert loss[1] == grad[1] == 0
        if settings is config:
            assert loss[0] == grad[0] == 0


def test_fipo_masked_nonfinite_inputs_cannot_poison_gradients() -> None:
    kl = torch.tensor([0.0, float("nan"), -float("inf"), -0.1], requires_grad=True)
    adv = torch.tensor([1.0, float("inf"), float("nan"), -1.0])
    loss, frac, metrics = _loss(kl, adv, [torch.tensor([1, 0, 0, 1])], FIPOConfig(gamma=0.5))
    loss.sum().backward()
    torch.testing.assert_close(loss, torch.tensor([-math.exp(0.0125), 0, 0, math.exp(0.2)]))
    torch.testing.assert_close(kl.grad, -loss.detach())
    assert not frac.any() and all(v.isfinite().all() for v in metrics.values())
    assert all(torch.equal(v[1:3], torch.zeros(2)) for v in metrics.values())


def test_fipo_default_safety_clamps_unclipped_exponential() -> None:
    kl = torch.full((3,), -math.log(2.5))
    weights, metrics = compute_fipo_influence(
        kl, -torch.ones(3), torch.ones(3), FIPOConfig(), future_kl=torch.tensor([-0.15, -1.0, 2.0])
    )
    torch.testing.assert_close(weights, torch.tensor([math.exp(-0.15), 0.8, 1.0]))
    assert 0.8 < weights[0] < 1.0
    torch.testing.assert_close(metrics["fipo_influence_weight_mean"], weights)
    torch.testing.assert_close(metrics["fipo_safety_keep_ratio"], torch.zeros(3))
    torch.testing.assert_close(metrics["fipo_clipfrac"], torch.ones(3))


def test_fipo_negative_advantage_safety_and_range_clipping() -> None:
    ratios = torch.tensor([[2.5, 2.5, 2.0, 2.5, 0.4]])
    adv = torch.tensor([[1, -1, -1, -1, -1]])
    config = FIPOConfig(clip_low=0.3)
    weights, metrics = compute_fipo_influence(
        -ratios.log(), adv, torch.ones_like(adv), config, future_kl=torch.tensor([[2.0, 2.0, 2.0, -1.0, -2.0]])
    )
    torch.testing.assert_close(weights, torch.tensor([[1.2, 1.0, 1.2, 0.8, 0.3]]))
    torch.testing.assert_close(metrics["fipo_safety_keep_ratio"], torch.tensor([[1.0, 0, 1, 0, 1]]))
    torch.testing.assert_close(metrics["fipo_clipfrac"], torch.tensor([[1.0, 1, 1, 0, 1]]))


def test_fipo_dual_clip_exclusion_preserves_distance_and_objective() -> None:
    kl = -torch.tensor([1.0, 4.0, 2.0], dtype=torch.float64).log()
    adv = torch.tensor([1.0, -1.0, 1.0], dtype=kl.dtype)
    mask = torch.ones_like(kl)
    config = FIPOConfig(gamma=0.5, clip_high=None)
    loss, frac, _ = _loss(kl, adv, [mask], config)
    torch.testing.assert_close(loss, kl.new_tensor([-(2**0.25), 3.0, -2.6]))
    assert torch.equal(frac, torch.tensor([0.0, 0.0, 1.0]))
    included, _, _ = _loss(kl, adv, [mask], replace(config, dual_clip_participation_mask=False))
    torch.testing.assert_close(included, kl.new_tensor([-2 * 2**0.25, 3.0, -2.6]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_fipo_extreme_ratios_and_unbounded_weights_are_finite(dtype: torch.dtype) -> None:
    kl = torch.tensor([-10000.0, -20.0, 10000.0, 0.0, -10000.0], dtype=dtype, requires_grad=True)
    adv = kl.new_tensor([1, -2, 1, 1, -2])
    mask = torch.ones_like(kl)
    config = FIPOConfig(max_future_kl=100, clip_low=None, clip_high=None, kl_mode="k3", gamma=1)
    weights, _ = compute_fipo_influence(kl[None], adv[None], mask[None], config)
    assert weights.dtype == dtype and not weights.requires_grad
    expected = min(math.exp(100), math.sqrt(torch.finfo(dtype).max))
    assert weights[0, 0].double() == pytest.approx(expected, rel=torch.finfo(dtype).eps * 16)
    for settings in (config, replace(config, dual_clip=None, safety_threshold=None)):
        loss, frac, metrics = _loss(kl, adv, [mask], settings)
        gradient = torch.autograd.grad(loss.sum(), kl)[0]
        for result in (weights, loss, frac, gradient, *metrics.values()):
            assert result.isfinite().all()


def test_fipo_stop_gradient_matches_analytic_and_fixed_suffix_gradcheck(monkeypatch: pytest.MonkeyPatch) -> None:
    kl = torch.tensor([-0.03, 0.06, -0.08], dtype=torch.float64, requires_grad=True)
    adv = kl.new_tensor([1.0, -0.5, 1.2], requires_grad=True)
    config = FIPOConfig(gamma=0.5, clip_low=None, clip_high=None)
    masks = [torch.ones_like(kl)]
    loss, _, _ = _loss(kl, adv, masks, config)
    loss.sum().backward()
    # Unclipped, nonconstant weights. d(-A * w * exp(-KL))/dKL = A * w * exp(-KL).
    expected_weight = kl.new_tensor([0.02, -0.02, 0.08]).exp()
    torch.testing.assert_close(kl.grad, adv.detach() * expected_weight * (-kl.detach()).exp())
    assert adv.grad is None

    # Numerical perturbations must hold the stop-gradient input fixed.
    gathered = [kl.detach().clone()]

    def objective(local: torch.Tensor) -> torch.Tensor:
        return compute_fipo_loss(
            ppo_kl=local,
            advantages=adv,
            eps_clip=0.2,
            eps_clip_high=0.3,
            config=config,
            loss_masks=masks,
            full_ppo_kl=gathered,
            full_loss_masks=masks,
            slice_to_local=list,
        )[0]

    # gradcheck invokes autograd.grad(..., retain_graph=True), which AOTAutograd
    # donated buffers reject on compiled compute_policy_loss. Verify eager parity
    # with the compiled forward/backward above, then run finite-difference gradcheck.
    if hasattr(torch.compiler, "set_stance"):
        eager_ctx = torch.compiler.set_stance("force_eager")
    else:
        monkeypatch.setattr(
            ppo_utils,
            "compute_policy_loss",
            getattr(ppo_utils.compute_policy_loss, "_torchdynamo_orig_callable", ppo_utils.compute_policy_loss),
        )
        eager_ctx = None

    def run_eager_checks() -> None:
        eager_loss = objective(kl)
        torch.testing.assert_close(eager_loss, loss)
        torch.testing.assert_close(torch.autograd.grad(eager_loss.sum(), kl)[0], kl.grad)
        assert torch.autograd.gradcheck(objective, (kl,))

    if eager_ctx is not None:
        with eager_ctx:
            run_eager_checks()
    else:
        run_eager_checks()


def test_fipo_seeded_ragged_influence_under_autocast() -> None:
    rng = random.Random(741)
    gen = torch.Generator().manual_seed(725)
    for dtype in DTYPES:
        for mode in ("k1", "k2", "k3"):
            lengths = [rng.randint(1, 35) for _ in range(4)]
            gamma = rng.random()
            config = FIPOConfig(
                gamma=gamma,
                kl_mode=mode,
                alpha=rng.uniform(0.02, 0.1),
                chunk_size=rng.choice([1, 3, 7, 64]),
                clip_low=0.85,
                clip_high=1.35,
                safety_threshold=1.6,
            )
            kl = torch.randn(4, max(lengths), generator=gen).to(dtype).requires_grad_()
            adv = torch.randn(kl.shape, generator=gen).to(dtype)
            active = (torch.rand(kl.shape, generator=gen) > 0.3) & (
                torch.arange(kl.size(1)) < torch.tensor(lengths)[:, None]
            )
            signed = -kl.detach().double()
            ratios = signed.exp()
            terms = {"k1": signed, "k2": signed**2 / 2, "k3": ratios.reciprocal() + signed - 1}[mode]
            future = _oracle(terms, active, ratios <= 3, gamma)
            raw = (config.alpha * future).exp()
            high_negative = (adv < 0) & (ratios > 1.6)
            expected = torch.where(high_negative, raw.clamp(0.8, 1.0), raw.clamp(0.85, 1.35))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                weights, metrics = compute_fipo_influence(kl, adv, active, config)
                rows = [row[:n] for row, n in zip(terms.to(dtype), lengths, strict=True)]
                masks = [row[:n] for row, n in zip(active, lengths, strict=True)]
                keep = [row[:n] <= 3 for row, n in zip(ratios, lengths, strict=True)]
                packed = compute_discounted_future_kl_packed(
                    rows, masks, keep, gamma=gamma, chunk_size=config.chunk_size
                )
            torch.testing.assert_close(weights, expected.to(dtype))
            assert all(v.isfinite().all() for v in metrics.values())
            for result, row, mask, participates in zip(packed, rows, masks, keep, strict=True):
                reference = _oracle(row[None], mask[None], participates[None], gamma)[0]
                torch.testing.assert_close(result, reference.to(result.dtype), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("decay_rate", 0),
        ("decay_rate", False),
        ("decay_rate", "32"),
        ("gamma", -0.1),
        ("gamma", 1.01),
        ("alpha", -1),
        ("alpha", math.nan),
        ("kl_mode", "k4"),
        ("kl_mode", []),
        ("clip_low", -1),
        ("clip_high", -1),
        ("clip_low", 1.21),
        ("clip_high", math.inf),
        ("safety_threshold", 0),
        ("safety_min_weight", -0.1),
        ("safety_min_weight", 1.01),
        ("dual_clip", 1),
        ("dual_clip_participation_mask", 1),
        ("max_future_kl", 0),
        ("chunk_size", 0),
        ("chunk_size", True),
        ("chunk_size", 1.5),
    ],
)
def test_fipo_rejects_invalid_overrides(field: str, bad: object) -> None:
    with pytest.raises(ValueError, match=field):
        FIPOConfig.from_args(SimpleNamespace(**{f"fipo_{field}": bad}))


def test_fipo_config_defaults_and_explicit_overrides() -> None:
    config = FIPOConfig.from_args(SimpleNamespace(fipo_clip_high=None, fipo_decay_rate=2.0))
    assert config.clip_high is None and config.effective_gamma == pytest.approx(math.sqrt(0.5))
    assert replace(config, gamma=0).effective_gamma == 0
    with pytest.raises(FrozenInstanceError):
        config.alpha = 0


def test_fipo_declaration_resolves_without_training_imports() -> None:
    code = """
import sys
for name in ("torch", "ray", "megatron", "transfer_queue", "tensordict"):
    sys.modules[name] = None
from relax.algorithms import get_algorithm
from relax.algorithms.fipo import FIPOConfig
assert FIPOConfig().kl_mode == "k1"
spec = get_algorithm("fipo")
assert spec.requires_complete_reward_groups and not spec.needs_critic
assert spec.needs_full_log_probs and spec.supports_context_parallel
assert (spec.reward_normalizer, spec.advantage_fn, spec.policy_loss_fn) == ("group_mean_std", "grpo_broadcast", "fipo")
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[3], check=True, timeout=30)


@pytest.mark.parametrize(
    ("names", "error"), [(("",), "empty"), (("x", "x"), "duplicate"), (("m2po_eps_low",), "overlap")]
)
def test_fipo_rejects_invalid_token_metric_names(names: tuple[str, ...], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        replace(get_algorithm("m2po"), policy_token_metric_names=names)


def test_policy_dispatch_normalizes_scalar_then_token_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = replace(get_algorithm("grpo"), policy_scalar_metric_names=("scale",), policy_token_metric_names=("score",))
    monkeypatch.setitem(ALGORITHM_SPECS, spec.name, spec)
    x = torch.tensor([0.25, -0.5], dtype=torch.float64, requires_grad=True)
    monkeypatch.setitem(POLICY_LOSS_FNS, spec.policy_loss_fn, lambda *args, **kwargs: (x, x, 2, x))
    _, _, metrics = compute_policy_loss_for(
        SimpleNamespace(advantage_estimator=spec.name), log_probs=x, ppo_kl=x, advantages=x
    )
    torch.testing.assert_close(metrics["scale"], torch.tensor(2.0))
    torch.testing.assert_close(metrics["score"], torch.tensor([0.25, -0.5]))
    assert not metrics["score"].requires_grad


@pytest.mark.parametrize("value", [1.0, torch.ones(1, 2), torch.ones(2, dtype=torch.complex64)])
def test_fipo_dispatch_rejects_invalid_token_metrics(monkeypatch: pytest.MonkeyPatch, value: object) -> None:
    x = torch.ones(2)
    monkeypatch.setitem(POLICY_LOSS_FNS, "fipo", lambda *args, **kwargs: (x, x, value, x, x, x))
    with pytest.raises(ValueError, match="fipo_future_kl_mean"):
        compute_policy_loss_for(
            SimpleNamespace(advantage_estimator="fipo"),
            log_probs=x,
            ppo_kl=x,
            advantages=x,
            fipo_context={"loss_masks": [x]},
        )


def test_fipo_dispatch_context_and_token_contract() -> None:
    args = SimpleNamespace(advantage_estimator="fipo", eps_clip=0.2, eps_clip_high=None, fipo_gamma=0.0)
    log_probs = torch.tensor([math.log(1.5), 0.0], dtype=torch.float64, requires_grad=True)
    inputs = {"log_probs": log_probs, "ppo_kl": -log_probs, "advantages": torch.ones_like(log_probs)}
    with pytest.raises(ValueError, match="fipo_context"):
        compute_policy_loss_for(args, **inputs)
    context = {"loss_masks": [torch.ones(2)]}
    loss, frac, metrics = compute_policy_loss_for(args, **inputs, fipo_context=context)
    direct = policy_loss_fipo(args, **inputs, fipo_context=context)
    assert tuple(metrics) == METRICS
    for actual, expected in zip(direct, (loss, frac, *metrics.values()), strict=True):
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(loss, log_probs.new_tensor([-1.44, -1.0]))
    assert torch.equal(frac, torch.tensor([1.0, 0.0]))
    for value in metrics.values():
        assert value.shape == log_probs.shape and value.dtype == torch.float32
        assert value.device == log_probs.device and not value.requires_grad
    expected = torch.tensor([[math.log(1.5), 0], [1.2, 1], [1, 1], [1, 0]])
    torch.testing.assert_close(torch.stack(list(metrics.values())), expected)


def test_fipo_rejects_ambiguous_or_inconsistent_boundaries() -> None:
    x = torch.ones(3)
    config = FIPOConfig()
    with pytest.raises(ValueError, match="boundaries"):
        compute_fipo_influence(x, x, x, config)
    with pytest.raises(ValueError, match="2D"):
        compute_discounted_future_kl(x)
    with pytest.raises(ValueError, match="lengths"):
        compute_discounted_future_kl_packed([x[:2], x[2:]], [x[:1], x[1:]])
    kwargs = dict(ppo_kl=x, advantages=x, config=config, loss_masks=[x], eps_clip=0.2, eps_clip_high=0.2)
    with pytest.raises(ValueError, match="full_loss_masks"):
        compute_fipo_loss(**kwargs, full_ppo_kl=[x])
    with pytest.raises(ValueError, match="slice_to_local"):
        compute_fipo_loss(**kwargs, full_ppo_kl=[x], full_loss_masks=[x])
    with pytest.raises(ValueError, match="sliced"):
        compute_fipo_loss(**kwargs, full_ppo_kl=[x], full_loss_masks=[x], slice_to_local=lambda rows: [rows[0][:1]])
