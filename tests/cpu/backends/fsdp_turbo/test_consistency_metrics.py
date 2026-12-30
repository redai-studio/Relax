# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Step-log naming: the p99 key is a max over per-microbatch p99s."""

import json
import math

import pytest
import torch

from relax.backends.fsdp_turbo import model_utils
from relax.backends.fsdp_turbo.model_utils import (
    _consistency_micro_metrics,
    _empty_consistency_metrics,
    finalize_consistency_metrics,
)


def _micro_metrics() -> dict[str, float]:
    train = [torch.tensor([0.0, 1.0])]
    rollout = [torch.tensor([0.0, 0.0])]
    masks = [torch.tensor([1.0, 1.0])]
    return _consistency_micro_metrics(train, rollout, masks, microbatch=[0], rollout_id=None)


def test_p99_key_names_the_max_over_microbatches() -> None:
    metrics = _micro_metrics()

    assert "train_rollout_prob_max_microbatch_abs_p99" in metrics
    assert "train_rollout_logprob_max_microbatch_abs_p99" in metrics
    assert "train_rollout_prob_abs_p99" not in metrics
    assert "train_rollout_logprob_abs_p99" not in metrics


def test_micro_metrics_keys_match_the_empty_rank_key_set() -> None:
    # Every data-group rank must contribute the same keys to the step all-reduce.
    assert set(_micro_metrics()) == set(_empty_consistency_metrics())


def test_finalize_unsuffixed_diff_weights_buckets_by_token_count() -> None:
    # Positions 0, 1, 2 land in buckets "0" (1 token) and "1_3" (2 tokens): the
    # unsuffixed diff is the token-count-weighted mean, not a mean of the two
    # bucket means (which would give 0.75 instead of 1.0 for the logprob side).
    train = [torch.tensor([0.0, 0.0, 3.0])]
    rollout = [torch.tensor([0.0, 0.0, 0.0])]
    metrics = _consistency_micro_metrics(
        train, rollout, [torch.tensor([1.0, 1.0, 1.0])], microbatch=[0], rollout_id=None
    )

    finalize_consistency_metrics(metrics)

    assert metrics["train_rollout_logprob_abs_diff"] == pytest.approx(1.0)  # (0 + 0 + 3) / 3
    assert metrics["train_rollout_prob_abs_diff"] == pytest.approx((math.e**3 - 1) / 3)
    assert metrics["train_rollout_logprob_abs_diff_0"] == pytest.approx(0.0)
    assert metrics["train_rollout_logprob_abs_diff_1_3"] == pytest.approx(1.5)


def test_finalize_unsuffixed_diff_survives_single_bucket_tokens() -> None:
    # One-token responses: every supervised token sits at position 0, so only
    # bucket "0" is populated and the unsuffixed diff must equal it.
    train = [torch.tensor([5.0]), torch.tensor([2.0])]
    rollout = [torch.tensor([4.0]), torch.tensor([2.0])]
    masks = [torch.tensor([1.0]), torch.tensor([1.0])]
    metrics = _consistency_micro_metrics(train, rollout, masks, microbatch=[0, 1], rollout_id=None)

    finalize_consistency_metrics(metrics)

    assert metrics["train_rollout_logprob_abs_diff"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert metrics["train_rollout_logprob_abs_diff_0"] == pytest.approx(0.5)
    assert "train_rollout_logprob_abs_diff_1_3" not in metrics


def test_finalize_emits_no_diff_without_supervised_tokens() -> None:
    metrics = _empty_consistency_metrics()

    finalize_consistency_metrics(metrics)

    assert "train_rollout_logprob_abs_diff" not in metrics
    assert "train_rollout_logprob_abs_diff_0" not in metrics


def _shared_shifts(logprobs: torch.Tensor) -> dict[str, float]:
    probs = logprobs.exp()
    return {
        "logprob_x": float(logprobs.double().mean()),
        "logprob_y": float(logprobs.double().mean()),
        "prob_x": float(probs.double().mean()),
        "prob_y": float(probs.double().mean()),
    }


@pytest.mark.parametrize("shared", [False, True])
def test_low_variance_identical_logprobs_have_pearson_one(shared: bool) -> None:
    logprobs = torch.tensor([-1.0, -1.0001])
    metrics = _consistency_micro_metrics(
        [logprobs],
        [logprobs.clone()],
        [torch.tensor([1.0, 1.0])],
        microbatch=[0],
        rollout_id=None,
        shifts=_shared_shifts(logprobs) if shared else None,
    )

    finalize_consistency_metrics(metrics)

    assert metrics["train_rollout_logprob_pearson"] == pytest.approx(1.0)
    assert metrics["train_rollout_prob_pearson"] == pytest.approx(1.0)


def test_consistency_metrics_weight_each_valid_response_token_equally() -> None:
    # The first position occurs twice and later positions once. A mean of
    # position-bucket means would give 1.5 instead of the token mean of 1.
    metrics = _consistency_micro_metrics(
        [torch.tensor([0.0, -3.0, -100.0]), torch.tensor([-1.0])],
        [torch.tensor([0.0, 0.0, -1.0]), torch.tensor([-1.0])],
        [torch.tensor([1.0, 1.0, 0.0]), torch.tensor([1.0])],
        microbatch=[0, 1],
        rollout_id=None,
    )
    finalize_consistency_metrics(metrics)
    assert metrics["train_rollout_logprob_abs_diff"] == pytest.approx(1.0)
    assert metrics["train_rollout_prob_abs_diff"] == pytest.approx((1 - math.exp(-3)) / 3)


class _CaptureLogger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str, *args) -> None:
        self.messages.append(message % args if args else message)


def test_microbatch_diagnostic_pearson_recenters_locally(monkeypatch) -> None:
    logprobs = torch.tensor([-1.0, -1.0001])
    # The shared step-level center comes from another rank far from this
    # microbatch; the diagnostic log must still report the local correlation.
    shared_lp = float(torch.cat([logprobs, torch.tensor([-8.0, -8.0001])]).double().mean())
    shared_prob = float(torch.cat([logprobs, torch.tensor([-8.0, -8.0001])]).exp().double().mean())
    shifts = {
        "logprob_x": shared_lp,
        "logprob_y": shared_lp,
        "prob_x": shared_prob,
        "prob_y": shared_prob,
    }
    # Capture the sink directly: configuring Relax logging from a cold start
    # replaces root handlers, which would detach pytest's caplog handler.
    sink = _CaptureLogger()
    monkeypatch.setattr(model_utils, "logger", sink)

    _consistency_micro_metrics(
        [logprobs],
        [logprobs.clone()],
        [torch.tensor([1.0, 1.0])],
        microbatch=[0],
        rollout_id=0,
        shifts=shifts,
    )

    summary = json.loads(sink.messages[-1].split("consistency ", 1)[1])
    assert summary["logprob_pearson"] == pytest.approx(1.0)
    assert summary["prob_pearson"] == pytest.approx(1.0)


def test_finalize_unsuffixed_diff_keeps_prob_and_logprob_families_independent() -> None:
    # One family can lag the other across the data-group all-reduce (e.g. a
    # logprob sum dropped while its count survived): each family's overall
    # ratio must use its own count, so the present family survives and the
    # missing one must not emit a zero-valued overall key (which a shared
    # total_count always wrote).
    metrics = {
        "train_rollout_prob_count": 4.0,
        "train_rollout_bucket_count_0": 4.0,
        "train_rollout_prob_abs_sum_0": 0.8,
    }

    finalize_consistency_metrics(metrics)

    assert metrics["train_rollout_prob_abs_diff_0"] == pytest.approx(0.2)
    assert metrics["train_rollout_prob_abs_diff"] == pytest.approx(0.2)
    assert "train_rollout_logprob_abs_diff_0" not in metrics
    assert "train_rollout_logprob_abs_diff" not in metrics
