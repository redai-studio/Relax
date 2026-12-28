# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Acceptance reporting must not reduce or rescale current MCore losses
twice."""

from types import SimpleNamespace

import pytest
import torch

from relax.models.common import chunked_mtp_loss
from tests.cpu.backends.megatron._mtp_train import run_mtp_train


@pytest.mark.parametrize("total,expected", [(8.0, 0.75), (0.0, None)])
@pytest.mark.parametrize("legacy_raw_ce", [False, True])
def test_current_tracker_is_reduced_once_and_loss_keeps_microbatch_average(
    monkeypatch, total, expected, legacy_raw_ce
):
    calls = []

    class Helper:
        tracker = {
            "correct_values": torch.tensor([total * 0.75]),
            "total_values": torch.tensor([total]),
        }

        @staticmethod
        def reduce_loss_in_tracker():
            calls.append("loss")
            Helper.tracker["values"] = torch.tensor([1.6])

        @staticmethod
        def reduce_metrics_in_tracker():
            calls.append("acceptance")

        @staticmethod
        def clean_loss_in_tracker():
            calls.append("clean")
            for value in Helper.tracker.values():
                value.zero_()

    if legacy_raw_ce:
        Helper.tracker["relax_mtp_microbatch_raw_ce"] = torch.tensor([3.0])

    def reduce_legacy(value, group, op):
        assert group == "dp" and op == torch.distributed.ReduceOp.AVG
        assert value.tolist() == [3.0]
        calls.append("legacy_reduce")

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_legacy)
    # The external step has already accumulated two microbatches in the tracker.
    (metrics,) = run_mtp_train(monkeypatch, lambda *args: ({}, 0.0), [iter(())], [2], Helper, per_token=True)
    assert calls == (["legacy_reduce"] if legacy_raw_ce else []) + ["loss", "acceptance", "clean"]
    assert metrics["train/mtp_objective"] == pytest.approx(0.8)
    assert metrics["train/mtp_loss"] == pytest.approx(1.5 if legacy_raw_ce else 0.8)
    if expected is None:
        assert "train/mtp_acceptance" not in metrics
    else:
        assert metrics["train/mtp_acceptance"] == pytest.approx(expected)
    assert "relax_mtp_microbatch_raw_ce" not in Helper.tracker


def test_acceptance_is_reduced_without_a_loss_reducer(monkeypatch):
    calls = []
    helper = SimpleNamespace(
        tracker={
            "loss_values": torch.tensor([1.6]),
            "correct_values": torch.tensor([6.0]),
            "total_values": torch.tensor([8.0]),
        },
        reduce_metrics_in_tracker=lambda: calls.append("acceptance"),
        clean_loss_in_tracker=lambda: calls.append("clean"),
    )

    (metrics,) = run_mtp_train(monkeypatch, lambda *args: ({}, 0.0), [iter(())], [2], helper, per_token=True)

    assert calls == ["acceptance", "clean"]
    assert metrics["train/mtp_acceptance"] == pytest.approx(0.75)
    assert metrics["train/mtp_objective"] == pytest.approx(0.8)
    assert metrics["train/mtp_loss"] == pytest.approx(0.8)


@pytest.fixture
def mtp_tracker(monkeypatch):
    objective_calls = []
    helper = SimpleNamespace(
        tracker={}, save_loss_to_tracker=lambda *args, **kwargs: objective_calls.append((args, kwargs))
    )
    monkeypatch.setattr(chunked_mtp_loss, "MTPLossLoggingHelper", helper)
    monkeypatch.setattr(chunked_mtp_loss, "_MTP_TRACKER_PARAMETERS", {"num_tokens"})
    monkeypatch.setattr(chunked_mtp_loss.parallel_state, "get_data_parallel_group", lambda **kwargs: "dp")
    monkeypatch.setattr(chunked_mtp_loss.parallel_state, "get_context_parallel_world_size", lambda: 1)
    return chunked_mtp_loss._save_mtp_loss_to_tracker, helper.tracker, objective_calls


def test_qwen38_tracker_preserves_legacy_microbatch_mean_without_rescaling_objective(mtp_tracker):
    save, tracker, objective_calls = mtp_tracker
    config = SimpleNamespace(
        mhc_variant="gated_residual", mtp_num_layers=1, mtp_loss_scaling_factor=0.1, calculate_per_token_loss=True
    )
    save(torch.tensor([1.0, 3.0]), torch.tensor(2), 0, config)
    save(torch.ones(6), torch.tensor(6), 0, config)
    # Baseline reporting: (2 + 1) / 2 = 1.5, not token-weighted CE 10 / 8 = 1.25.
    assert tracker["relax_mtp_microbatch_raw_ce"].item() / 2 == pytest.approx(1.5)
    # The runtime's scaled objective tracker remains unchanged.
    assert objective_calls[0][0][0].item() == pytest.approx(0.4)
    assert objective_calls[1][0][0].item() == pytest.approx(0.6)


def test_qwen38_tracker_uses_zero_based_depths(mtp_tracker):
    save, tracker, objective_calls = mtp_tracker
    config = SimpleNamespace(
        mhc_variant="gated_residual", mtp_num_layers=2, mtp_loss_scaling_factor=0.1, calculate_per_token_loss=True
    )
    save(torch.tensor([1.0]), torch.tensor(1), 0, config)
    save(torch.tensor([2.0, 4.0]), torch.tensor(2), 1, config)

    assert tracker["_relax_mtp_loss_sum"].tolist() == [1.0, 6.0]
    assert tracker["_relax_mtp_token_count"].tolist() == [1.0, 2.0]
    assert tracker["relax_mtp_microbatch_raw_ce"].tolist() == [1.0, 3.0]
    assert [args[2] for args, _ in objective_calls] == [0, 1]
    for invalid_depth in (-1, 2):
        with pytest.raises(ValueError, match="MTP layer index"):
            save(torch.ones(1), torch.tensor(1), invalid_depth, config)
