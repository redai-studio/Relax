# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Megatron FIPO reductions and simulated context-parallel response layouts."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from relax.algorithms.policy import compute_policy_loss_for
from relax.backends.megatron import cp_utils
from tests.cpu.backends.megatron.test_m2po_policy_loss_dispatch import loss_module


if TYPE_CHECKING:
    from typing import Any


def _args(per_token: bool, layout: str = "thd") -> SimpleNamespace:
    return SimpleNamespace(
        loss_type="policy_loss",
        task_type="causal_lm",
        advantage_estimator="fipo",
        calculate_per_token_loss=per_token,
        qkv_format=layout,
        recompute_loss_function=False,
        allgather_cp=False,
        rollout_temperature=1.0,
        log_probs_chunk_size=-1,
        global_batch_size=2,
        true_on_policy_mode=False,
        use_rollout_logprobs=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_tis=False,
        custom_pg_loss_reducer_function_path=None,
        entropy_coef=0.0,
        use_kl_loss=False,
        opd_token_selection="student_sampled",
        opd_loss_coef=0.0,
        eps_clip=0.2,
        eps_clip_high=None,
        fipo_gamma=0.5,
        fipo_chunk_size=3,
        mtp_only_training=False,
    )


def _setup_rank(monkeypatch: pytest.MonkeyPatch, size: int, rank: int, dynamic: bool = False) -> None:
    # A dynamic subgroup must override the larger static group's size, rank and handle.
    mpu = SimpleNamespace(
        get_context_parallel_world_size=lambda: 2 * size if dynamic else size,
        get_context_parallel_rank=lambda: rank + size if dynamic else rank,
        get_context_parallel_group=lambda: "static",
        get_tensor_model_parallel_group=lambda: None,
        get_dynamic_data_context_parallel_groups=lambda group_size: ("dynamic", group_size),
        get_data_parallel_world_size=lambda **kwargs: 1,
    )
    monkeypatch.setattr(loss_module, "mpu", mpu)
    monkeypatch.setattr(cp_utils, "mpu", mpu)


def _forward(monkeypatch: pytest.MonkeyPatch, rows: list[torch.Tensor]) -> None:
    monkeypatch.setattr(
        loss_module,
        "get_log_probs_and_entropy",
        lambda *args, **kwargs: (None, {"log_probs": rows, "entropy": [torch.zeros_like(row) for row in rows]}),
    )


def _batch(old: list[torch.Tensor], advantages: list[torch.Tensor], masks: list[torch.Tensor]) -> dict[str, Any]:
    lengths = [mask.numel() for mask in masks]
    totals = [n + 2 for n in lengths]
    return {
        "advantages": advantages,
        "log_probs": old,
        "response_lengths": lengths,
        "total_lengths": totals,
        "unconcat_tokens": [torch.arange(n) for n in totals],
        "loss_masks": masks,
    }


def test_fipo_offline_scoring_accepts_unregistered_estimator(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_rank(monkeypatch, 1, 0)
    args = _args(True)
    args.advantage_estimator = "offline"
    _, scores = loss_module.get_log_probs_and_entropy(
        torch.zeros(1, 3, 4), args=args, unconcat_tokens=[torch.arange(3)], total_lengths=[3], response_lengths=[1]
    )
    torch.testing.assert_close(scores["log_probs"][0], torch.tensor([-math.log(4)]))


def test_fipo_true_on_policy_preserves_score_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_rank(monkeypatch, 1, 0)
    args = _args(True)
    args.true_on_policy_mode = True
    batch = _batch([], [torch.tensor([2.0, -1.0])], [torch.ones(2)])
    del batch["log_probs"]
    logits = torch.zeros(1, 4, 4, requires_grad=True)
    loss, metrics = loss_module.policy_loss_function(args, batch, logits, torch.sum)
    assert loss == -1 and metrics["ppo_kl"] == metrics["fipo_future_kl_mean"] == 0
    assert metrics["fipo_influence_weight_mean"] == 2 and metrics["pg_clipfrac"] == 0
    # At a uniform policy the gradient is A * (1/V - one_hot(target)).
    expected = torch.zeros_like(logits)
    expected[0, 1] = torch.tensor([0.5, 0.5, -1.5, 0.5])
    expected[0, 2] = torch.tensor([-0.25, -0.25, -0.25, 0.75])
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], expected)


def _uniform_policy_batch(
    monkeypatch: pytest.MonkeyPatch, ratios: list[float], cp_size: int, rank: int
) -> tuple[dict[str, Any], torch.Tensor]:
    """Score uniform logits, supplying only the other CP rank's log probabilities."""
    _setup_rank(monkeypatch, cp_size, rank)
    length = len(ratios)
    current = torch.full((length,), -math.log(8))
    old = current - torch.tensor(ratios).log()
    width = length + 2
    if cp_size == 2:
        # With two prompt tokens, rank 0 owns no predictors for length 1
        # and only the first predictor for length 3.
        split = {1: 0, 3: 1}[length]
        local = slice(0, split) if rank == 0 else slice(split, length)
        remote = iter((current, old))

        def all_reduce(part: torch.Tensor, *, group: object) -> torch.Tensor:
            assert group == "static"
            other = next(remote).clone()
            other[local] = 0
            return part + other

        monkeypatch.setattr(cp_utils, "dist", SimpleNamespace(nn=SimpleNamespace(all_reduce=all_reduce)))
        old = old[local]
        width = 2 * math.ceil(width / 4)
    batch = _batch([old], [-torch.ones_like(old)], [torch.ones(length)])
    return batch, torch.zeros(1, width, 8, requires_grad=True)


@pytest.mark.parametrize("per_token", [False, True])
def test_fipo_empty_microbatch_keeps_backward(monkeypatch: pytest.MonkeyPatch, per_token: bool) -> None:
    args = _args(per_token)
    args.use_kl_loss = args.use_opsm = args.get_mismatch_metrics = True
    args.kl_loss_type = "k3"
    args.use_unbiased_kl = True
    args.kl_loss_coef = 0.1
    args.opsm_delta = 0.2
    args.custom_tis_function_path = None
    batch, logits = _uniform_policy_batch(monkeypatch, [1.0], 1, 0)
    batch.update(ref_log_probs=batch["log_probs"], rollout_log_probs=batch["log_probs"])
    _, _, reference = loss_module.loss_function(args, batch, num_microbatches=1, logits=logits)
    assert {"kl_loss", "opsm_clipfrac", "mismatch_kl", "fipo_clipfrac"} <= set(reference["keys"])

    for ratios, size in [([], 1), ([1.0, 1.0], 1), ([1.0], 2)]:
        batch, logits = _uniform_policy_batch(monkeypatch, ratios, size, 0)
        if size == 1:
            batch["loss_masks"][0].zero_()
        batch.update(ref_log_probs=batch["log_probs"], rollout_log_probs=batch["log_probs"])
        loss, count, log = loss_module.loss_function(args, batch, num_microbatches=1, logits=logits)
        assert loss == log["num_tokens"] == 0 and count == (0 if per_token else 1)
        assert log["keys"] == reference["keys"]
        normalized = loss_module.normalize_reduced_loss_metrics(log["keys"], log["values"].tolist())
        assert normalized == dict.fromkeys(reference["keys"], 0.0)
        assert torch.equal(torch.autograd.grad(loss, logits)[0], torch.zeros_like(logits))


def test_fipo_cp_opsm_shares_gather_and_ignores_masked_outlier(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_rank(monkeypatch, 2, 0)
    args = _args(True)
    args.use_opsm = True
    args.opsm_delta = 0.2
    args.fipo_clip_low = None
    # Rank 0 owns the first and last response tokens. Its local KL alone is zero.
    local = torch.full((2,), -3.0, requires_grad=True)
    _forward(monkeypatch, [local])
    batch = _batch([local.detach()], [torch.tensor([1.0, -1.0])], [torch.tensor([1, 1, 0, 1, 1, 1])])
    remote = iter(([-2.8, math.nan, -4, -4], [-3, -3, -3, -3]))

    def all_reduce(part: torch.Tensor, *, group: object) -> torch.Tensor:
        assert group == "static" and not part.requires_grad
        return part + part.new_tensor([0, *next(remote), 0])

    monkeypatch.setattr(cp_utils, "dist", SimpleNamespace(nn=SimpleNamespace(all_reduce=all_reduce)))
    loss, metrics = loss_module.policy_loss_function(args, batch, torch.zeros(1, 1, 1), torch.sum)
    assert next(remote, None) is None
    # Full mean KL = 1.8/5 rejects the negative advantage. The first token sees
    # 0.2/2 - 1/8 - 1/16, including the discount step for the masked token.
    expected = -math.exp(-0.0875)
    assert loss.detach() == pytest.approx(expected)
    assert metrics["opsm_clipfrac"] == pytest.approx(1 / 5)
    torch.testing.assert_close(torch.autograd.grad(loss, local)[0], torch.tensor([expected, 0]))


def test_fipo_masked_placeholders_do_not_poison_kl_or_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_rank(monkeypatch, 1, 0)
    args = _args(True)
    args.use_kl_loss = args.use_unbiased_kl = args.use_tis = True
    args.kl_loss_type = "k3"
    args.kl_loss_coef = 0.1
    args.custom_tis_function_path = None
    row = torch.tensor([-3.0, math.nan], requires_grad=True)
    _forward(monkeypatch, [row])
    batch = _batch([row.detach()], [torch.ones(2)], [torch.tensor([1, 0])])
    batch.update(ref_log_probs=[row.detach()], rollout_log_probs=[torch.tensor([-3.0, -math.inf])])
    loss, metrics = loss_module.policy_loss_function(args, batch, torch.zeros(1, 1, 1), torch.sum)
    assert loss == -1 and metrics["kl_loss"] == metrics["train_rollout_logprob_abs_diff"] == 0
    assert all(value.isfinite() for value in metrics.values())
    torch.testing.assert_close(torch.autograd.grad(loss, row)[0], torch.tensor([-1.0, 0.0]))


@pytest.mark.parametrize("per_token", [False, True])
def test_fipo_megatron_reductions_and_metric_denominators(monkeypatch: pytest.MonkeyPatch, per_token: bool) -> None:
    _setup_rank(monkeypatch, 1, 0)
    args = _args(per_token)
    masks = [torch.ones(2), torch.tensor([1, 0, 1, 1])]
    old = [torch.full_like(mask, -3.0, dtype=torch.float64) for mask in masks]
    batch = _batch(old, [torch.ones(2), -torch.ones(4)], masks)
    rows = [old[0] + old[0].new_tensor([1, 1.69]).log(), old[1] + old[1].new_tensor([0.5, math.nan, 2.5, 1]).log()]
    _forward(monkeypatch, rows)
    reducer = cp_utils.get_sum_of_sample_mean(batch["total_lengths"], batch["response_lengths"], masks, per_token)
    logits = torch.zeros(1, 1, 1)
    raw, metrics = loss_module.policy_loss_function(args, batch, logits, reducer)
    loss, normalizer, logging = loss_module.loss_function(args, batch, num_microbatches=1, logits=logits)
    logged = dict(zip(logging["keys"], logging["values"][1:], strict=True))

    # The first response's weights both clip to 1.2. The second one's low
    # ratio clips to 0.8 in PPO and its high negative-advantage weight resets to 1.
    first, second = (1, 1) if per_token else (2, 3)
    expected = -(1.2 + 1.44) / first + (0.8 + 2.5 + 1) / second
    assert raw == pytest.approx(expected)
    assert loss == pytest.approx(expected if per_token else expected / 2)
    assert normalizer == (5 if per_token else 1)
    assert logging["values"][0] == (5 if per_token else 0)
    for source in (metrics, logged):
        assert source["pg_loss"] == pytest.approx(expected)
        assert source["pg_clipfrac"] == pytest.approx(1 / first + 1 / second)
        assert source["ppo_kl"] == pytest.approx(-math.log(1.69) / first - math.log(1.25) / second)
    expected_metrics = {
        "fipo_future_kl_mean": 1.5 * math.log(1.69) / first + (math.log(0.5) + 1.25 * math.log(2.5)) / second,
        "fipo_influence_weight_mean": 2.4 / first + 3 / second,
        "fipo_safety_keep_ratio": 2 / first + 2 / second,
        "fipo_clipfrac": 2 / first + 2 / second,
    }
    for name, value in expected_metrics.items():
        assert metrics[name] == pytest.approx(value)
        assert logged[name] == pytest.approx(value)


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize(("dp_size", "cp_size"), [(1, 1), (1, 2), (2, 2)])
def test_fipo_step_metrics_across_microbatches_and_ranks(
    monkeypatch: pytest.MonkeyPatch, per_token: bool, dp_size: int, cp_size: int
) -> None:
    args = _args(per_token)
    responses = [[1.1], [1.0, 2.5, 1.0]]
    logs = []
    for dp_rank in range(dp_size):
        microbatches = responses[dp_rank::dp_size]
        for rank in range(cp_size):
            for ratios in microbatches:
                batch, logits = _uniform_policy_batch(monkeypatch, ratios, cp_size, rank)
                _, _, log = loss_module.loss_function(args, batch, num_microbatches=len(microbatches), logits=logits)
                if cp_size == 2 and rank == 0 and len(ratios) == 1:
                    assert log["num_tokens"] == 0 and not log["values"].any()
                logs.append(log)

    keys = logs[0]["keys"]
    assert all(log["keys"] == keys for log in logs)
    values = torch.stack([log["values"] for log in logs]).sum(dim=0).tolist()
    assert values[0] == (4 if per_token else 0)
    if not per_token:
        values[0] = args.global_batch_size
    metrics = loss_module.normalize_reduced_loss_metrics(keys, values)
    # The longer response has future KL [log(2.5)/2, log(2.5), 0].
    # Both positive entries exceed the range, but only the second triggers safety.
    short, long = (1 / 4, 1 / 4) if per_token else (1 / 2, 1 / 6)
    assert metrics["fipo_future_kl_mean"] == pytest.approx(short * math.log(1.1) + long * 1.5 * math.log(2.5))
    assert metrics["fipo_influence_weight_mean"] == pytest.approx(short * 1.1 + long * 3.2)
    assert metrics["fipo_safety_keep_ratio"] == pytest.approx(short + long * 2)
    assert metrics["fipo_clipfrac"] == pytest.approx(long * 2)
    assert 0.8 < metrics["fipo_influence_weight_mean"] < 1.2
    assert 0 < metrics["fipo_safety_keep_ratio"] < 1 and 0 < metrics["fipo_clipfrac"] < 1


def test_fipo_megatron_packed_responses_do_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_rank(monkeypatch, 1, 0)
    masks = [torch.ones(3), torch.ones(2)]
    batch = _batch([torch.full_like(mask, -3.0) for mask in masks], masks, masks)
    args = _args(True)
    args.fipo_clip_high = None
    args.fipo_gamma = 1.0

    def first_gradient(delta: float) -> torch.Tensor:
        first = torch.full((3,), -2.98, requires_grad=True)
        _forward(monkeypatch, [first, torch.full((2,), -3.0 + delta)])
        loss, _ = loss_module.policy_loss_function(args, batch, torch.zeros(1, 1, 1), torch.sum)
        return torch.autograd.grad(loss, first)[0]

    baseline = first_gradient(0.0)
    torch.testing.assert_close(baseline, -torch.tensor([0.08, 0.06, 0.04]).exp())
    assert torch.equal(baseline, first_gradient(0.7))


@pytest.mark.parametrize(
    ("size", "layout", "dynamic"),
    [
        (2, "thd", False),
        (4, "thd", False),
        (2, "bshd", False),
        (4, "bshd", False),
        (2, "thd", True),
        (2, "bshd", True),
    ],
)
def test_fipo_cp_loss_and_gradient_invariance(
    monkeypatch: pytest.MonkeyPatch, size: int, layout: str, dynamic: bool
) -> None:
    """Run real gathering, slicing and reduction, replacing only collective transport."""
    args = _args(True, layout)
    args.fipo_gamma = 0.91
    args.fipo_clip_low = None
    args.fipo_clip_high = None
    rng = torch.Generator().manual_seed(42)
    masks = [(torch.rand(n, generator=rng) > 0.15).float() for n in (21, 9)]
    old = [torch.full(mask.shape, -5.0, dtype=torch.float64) for mask in masks]
    new = [row + torch.randn(row.shape, generator=rng, dtype=row.dtype) * 0.25 for row in old]
    adv = [torch.randn(row.shape, generator=rng, dtype=row.dtype) for row in old]
    batch = _batch(old, adv, masks)
    if layout == "bshd":
        batch["max_seq_lens"] = [32, 32]
    elif not dynamic:
        batch["padded_total_lengths"] = [32, 16]
    logits = torch.zeros(1, 1, 1)
    tokens: list[torch.Tensor] = []

    def observe(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        output = compute_policy_loss_for(*args, **kwargs)
        tokens[:] = [v.detach() for v in output[:2]]
        return output

    monkeypatch.setattr(loss_module, "compute_policy_loss_for", observe)
    _setup_rank(monkeypatch, 1, 0)
    full = torch.cat(new).requires_grad_()
    _forward(monkeypatch, list(full.split(batch["response_lengths"])))
    reference, count, _ = loss_module.loss_function(args, batch, num_microbatches=1, logits=logits)
    gradient = torch.autograd.grad(reference, full)[0]
    losses, fractions = tokens
    reduced = torch.zeros_like(reference)
    total_count = torch.zeros_like(count)
    ownership = torch.zeros_like(full)
    for rank in range(size):
        _setup_rank(monkeypatch, size, rank, dynamic)
        if dynamic:
            batch.update(dynamic_cp_size=size, dynamic_cp_rank=rank)
        positions = [
            cp_utils.slice_log_prob_with_cp(
                torch.arange(n),
                n + 2,
                n,
                layout,
                max_token_len=32 if layout == "bshd" else None,
                padded_total_length=batch.get("padded_total_lengths", [None, None])[i],
                dynamic_cp_size=size,
                dynamic_cp_rank=rank,
            )
            for i, n in enumerate(batch["response_lengths"])
        ]
        index = torch.cat([positions[0], positions[1] + len(old[0])])
        ownership[index] += 1
        local = full.detach()[index].requires_grad_()
        _forward(monkeypatch, list(local.split([len(p) for p in positions])))
        batch["log_probs"] = [row[p] for row, p in zip(old, positions, strict=True)]
        batch["advantages"] = [row[p] for row, p in zip(adv, positions, strict=True)]
        sources = iter(zip(new + old, positions * 2, strict=True))

        def all_reduce(part: torch.Tensor, *, group: object) -> torch.Tensor:
            assert group == (("dynamic", size) if dynamic else "static")
            assert not torch.is_grad_enabled() and not part.requires_grad
            row, pos = next(sources)
            remote = row.clone()
            remote[pos] = 0
            assert torch.equal(part, row - remote)
            return part + remote

        monkeypatch.setattr(cp_utils, "dist", SimpleNamespace(nn=SimpleNamespace(all_reduce=all_reduce)))
        result, local_count, _ = loss_module.loss_function(args, batch, num_microbatches=1, logits=logits)
        assert next(sources, None) is None
        torch.testing.assert_close(tokens[0], losses[index], rtol=1e-14, atol=1e-14)
        assert torch.equal(tokens[1], fractions[index])
        torch.testing.assert_close(torch.autograd.grad(result, local)[0], gradient[index], rtol=1e-14, atol=1e-14)
        reduced += result.detach()
        total_count += local_count
    assert torch.all(ownership == 1) and total_count == count
    torch.testing.assert_close(reduced, reference, rtol=1e-14, atol=1e-14)


def test_fipo_megatron_rejects_missing_gather_and_local_mask_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_rank(monkeypatch, 2, 0)
    args = _args(True)
    row = torch.ones(3)
    batch = _batch([row], [row], [row[:2]])
    with pytest.raises(ValueError, match="full_log_probs"):
        loss_module._build_fipo_context(args, batch, row, None, None)
    _setup_rank(monkeypatch, 1, 0)
    _forward(monkeypatch, [row])
    with pytest.raises(ValueError, match="loss_masks"):
        loss_module.policy_loss_function(args, batch, torch.zeros(1, 1, 1), torch.sum)
