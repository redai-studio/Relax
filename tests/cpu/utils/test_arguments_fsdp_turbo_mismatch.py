# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Turbo GRPO may enable mismatch metrics without a custom TIS callback."""

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture
from tests.cpu.utils.test_arguments_rloo import _rloo_args


arguments_module = _arguments_module_fixture


def _turbo_grpo_args(**overrides):
    values = {
        "advantage_estimator": "grpo",
        "train_backend": "fsdp_turbo",
        "get_mismatch_metrics": True,
        "custom_tis_function_path": None,
        "use_opd": False,
        "opd_kl_coef": 0.0,
        "opd_loss_coef": 0.0,
    }
    values.update(overrides)
    return _rloo_args(**values)


def test_fsdp_turbo_grpo_allows_mismatch_metrics_without_custom_tis(arguments_module):
    args = _turbo_grpo_args()

    arguments_module.relax_validate_args(args)

    assert args.get_mismatch_metrics is True


def test_megatron_grpo_still_requires_custom_tis_for_mismatch_metrics(arguments_module):
    args = _turbo_grpo_args(train_backend="megatron")

    with pytest.raises(AssertionError, match="custom_tis_function_path must be set"):
        arguments_module.relax_validate_args(args)
