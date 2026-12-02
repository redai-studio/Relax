# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""The staged schedule is opt-in with either standalone or MCore parsing."""

import argparse
from types import SimpleNamespace

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


@pytest.mark.parametrize("registered_by_megatron", [False, True])
def test_staged_shared_overlap_requires_explicit_opt_in(arguments_module, registered_by_megatron):
    parser = argparse.ArgumentParser()
    if registered_by_megatron:
        parser.add_argument("--moe-shared-expert-staged-overlap", action="store_true", default=True)
    arguments_module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    arguments_module.get_slime_extra_args_provider()(parser)

    assert parser.parse_args([]).moe_shared_expert_staged_overlap is False
    assert parser.parse_args(["--moe-shared-expert-staged-overlap"]).moe_shared_expert_staged_overlap is True
