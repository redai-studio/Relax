# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import argparse
from types import SimpleNamespace

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args
from tests.cpu.utils.test_arguments_opd_teacher_colocate import (
    arguments_module as _arguments_module_fixture,
)


arguments_module = _arguments_module_fixture


def _draft_validate_args(**overrides):
    args = _opd_args()
    values = {
        "draft_algorithm": "none",
        "draft_train_backend": "local",
        "draft_target_checkpoint": None,
        "eagle3_feature_source": "tq",
        "eagle3_debug_feature_dir": None,
        "eagle3_stream_partition": "eagle3_features",
        "eagle3_prefetch_depth": 1,
        "eagle3_buffer_samples": None,
        "eagle3_materialize_debug": 0,
        "eagle3_aux_layer_ids": None,
        "eagle3_ttt_length": 3,
        "eagle3_ploss_weights": (1.0, 0.8, 0.64),
        "eagle3_loss_type": "forward_kl",
        "eagle3_target_cache": "logits",
        "draft_vocab_size": None,
    }
    values.update(overrides)
    for key, value in values.items():
        setattr(args, key, value)
    return args


def test_draft_arguments_registered_on_rl_parser(arguments_module):
    parser = argparse.ArgumentParser()
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **_kwargs: parser)
    arguments_module.get_slime_extra_args_provider()(parser)
    args = parser.parse_args([])
    assert args.draft_algorithm == "none"
    assert args.draft_train_backend == "local"
    assert args.eagle3_feature_source == "tq"
    assert args.eagle3_ttt_length == 3
    assert tuple(args.eagle3_ploss_weights) == (1.0, 0.8, 0.64)


def test_relax_validate_args_rejects_draft_mode_in_rl_entrypoint(arguments_module):
    args = _draft_validate_args(
        draft_algorithm="eagle3",
        draft_target_checkpoint="/tmp/target",
        eagle3_feature_source="debug",
        eagle3_debug_feature_dir="/tmp/features",
    )
    with pytest.raises(ValueError, match="relax/entrypoints/train_draft.py"):
        arguments_module.relax_validate_args(args)


def test_relax_validate_args_rejects_stray_draft_options(arguments_module):
    args = _draft_validate_args(eagle3_ttt_length=2)
    with pytest.raises(ValueError, match="require --draft-algorithm eagle3"):
        arguments_module.relax_validate_args(args)
