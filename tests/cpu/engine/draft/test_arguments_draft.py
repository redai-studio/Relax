# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse

import pytest

from relax.engine.draft.arguments import add_draft_training_arguments, normalize_draft_training_args


def _parse(argv):
    parser = argparse.ArgumentParser()
    add_draft_training_arguments(parser)
    return parser.parse_args(argv)


def test_draft_arguments_default_to_disabled():
    args = _parse([])
    normalize_draft_training_args(args)
    assert args.draft_algorithm == "none"
    assert args.eagle3_feature_source == "tq"


def test_draft_arguments_reject_stray_draft_options_without_algorithm():
    args = _parse(["--eagle3-ttt-length", "2"])
    with pytest.raises(ValueError, match="require --draft-algorithm eagle3"):
        normalize_draft_training_args(args)


def test_draft_arguments_accept_debug_eagle3_configuration():
    args = _parse(
        [
            "--draft-algorithm",
            "eagle3",
            "--draft-target-checkpoint",
            "/tmp/target",
            "--eagle3-feature-source",
            "debug",
            "--eagle3-debug-feature-dir",
            "/tmp/features",
            "--eagle3-ttt-length",
            "2",
            "--eagle3-ploss-weights",
            "1.0",
            "0.5",
            "--eagle3-aux-layer-ids",
            "1",
            "3",
            "--eagle3-target-cache",
            "lazy",
        ]
    )
    normalized = normalize_draft_training_args(args)
    assert normalized.eagle3_ploss_weights == (1.0, 0.5)
    assert normalized.eagle3_aux_layer_ids == (1, 3)
    assert normalized.eagle3_target_cache == "lazy"


def test_draft_arguments_fail_closed_for_unimplemented_and_invalid_combinations():
    base = [
        "--draft-algorithm",
        "eagle3",
        "--draft-target-checkpoint",
        "/tmp/target",
    ]
    with pytest.raises(NotImplementedError, match="Online TransferQueue feature source"):
        normalize_draft_training_args(_parse(base))
    with pytest.raises(ValueError, match="requires --eagle3-debug-feature-dir"):
        normalize_draft_training_args(_parse(base + ["--eagle3-feature-source", "debug"]))
    with pytest.raises(ValueError, match="must have 2 values"):
        normalize_draft_training_args(
            _parse(
                base
                + [
                    "--eagle3-feature-source",
                    "debug",
                    "--eagle3-debug-feature-dir",
                    "/tmp/features",
                    "--eagle3-ttt-length",
                    "2",
                ]
            )
        )
    with pytest.raises(ValueError, match="--eagle3-lk-eta"):
        normalize_draft_training_args(
            _parse(
                base
                + [
                    "--eagle3-feature-source",
                    "debug",
                    "--eagle3-debug-feature-dir",
                    "/tmp/features",
                    "--eagle3-lk-eta",
                    "0",
                ]
            )
        )
    with pytest.raises(ValueError, match="must be unique"):
        normalize_draft_training_args(
            _parse(
                base
                + [
                    "--eagle3-feature-source",
                    "debug",
                    "--eagle3-debug-feature-dir",
                    "/tmp/features",
                    "--eagle3-aux-layer-ids",
                    "1",
                    "1",
                ]
            )
        )
    conflicting = _parse(
        base
        + [
            "--eagle3-feature-source",
            "debug",
            "--eagle3-debug-feature-dir",
            "/tmp/features",
        ]
    )
    conflicting.mtp_only_training = True
    with pytest.raises(ValueError, match="mtp-only-training"):
        normalize_draft_training_args(conflicting)


@pytest.mark.parametrize("loss_type", ["forward_kl", "lk_alpha", "lk_lambda"])
def test_draft_arguments_accept_supported_loss_types(loss_type):
    args = _parse(
        [
            "--draft-algorithm",
            "eagle3",
            "--draft-target-checkpoint",
            "/tmp/target",
            "--eagle3-feature-source",
            "debug",
            "--eagle3-debug-feature-dir",
            "/tmp/features",
            "--eagle3-loss-type",
            loss_type,
            "--eagle3-lk-eta",
            "2.5",
        ]
    )
    normalized = normalize_draft_training_args(args)
    assert normalized.eagle3_loss_type == loss_type
    assert normalized.eagle3_lk_eta == 2.5


def test_draft_arguments_accept_freeze_lm_head_only_with_eagle3():
    stray = _parse(["--draft-freeze-lm-head"])
    with pytest.raises(ValueError, match="require --draft-algorithm eagle3"):
        normalize_draft_training_args(stray)
    args = _parse(
        [
            "--draft-algorithm",
            "eagle3",
            "--draft-target-checkpoint",
            "/tmp/target",
            "--eagle3-feature-source",
            "debug",
            "--eagle3-debug-feature-dir",
            "/tmp/features",
            "--draft-freeze-lm-head",
        ]
    )
    normalized = normalize_draft_training_args(args)
    assert normalized.draft_freeze_lm_head is True
