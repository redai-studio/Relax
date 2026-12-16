# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""GRPO may enable mismatch metrics without a custom TIS callback."""

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture
from tests.cpu.utils.test_arguments_rloo import _rloo_args


arguments_module = _arguments_module_fixture


@pytest.mark.parametrize("backend", ["fsdp_turbo", "megatron"])
def test_grpo_allows_mismatch_metrics_without_custom_tis(arguments_module, backend):
    args = _rloo_args(
        advantage_estimator="grpo",
        train_backend=backend,
        get_mismatch_metrics=True,
        custom_tis_function_path=None,
        use_opd=False,
        opd_kl_coef=0.0,
        opd_loss_coef=0.0,
    )

    arguments_module.relax_validate_args(args)

    assert args.get_mismatch_metrics is True
    assert not args.use_tis
