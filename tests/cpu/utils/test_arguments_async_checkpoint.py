# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from argparse import Namespace

import pytest

from relax.backends.megatron import async_checkpoint as checkpoint
from tests.cpu.utils.test_arguments_opd_teacher_colocate import (
    _opd_args,
)
from tests.cpu.utils.test_arguments_opd_teacher_colocate import (
    arguments_module as _arguments_module_fixture,
)


arguments_module = _arguments_module_fixture


def _args():
    args = _opd_args()
    args.custom_megatron_init_path = "relax.backends.megatron.async_checkpoint.install"
    args.ckpt_format = "torch_dist"
    args.async_save = True
    args.use_persistent_ckpt_worker = True
    args.async_strategy = "nvrx"
    args.async_ckpt_use_cpu_shm = False
    args.dist_ckpt_workers = 1
    args.enable_msc = False
    return args


@pytest.mark.parametrize(
    ("name", "value", "option"),
    [
        ("async_ckpt_use_cpu_shm", True, "--async-ckpt-use-cpu-shm"),
        ("dist_ckpt_workers", 2, "--dist-ckpt-workers"),
        ("enable_msc", True, "--enable-msc"),
    ],
)
def test_arguments_async_checkpoint_rejects_writer_conflicts_before_launch(arguments_module, name, value, option):
    args = _args()
    setattr(args, name, value)
    with pytest.raises(ValueError, match=option):
        arguments_module.relax_validate_args(args)


def test_arguments_async_checkpoint_checks_yaml_overrides(arguments_module, tmp_path):
    args = _args()
    config = tmp_path / "config.yaml"
    config.write_text("enable_msc: true\n")
    args.custom_config_path = str(config)
    with pytest.raises(ValueError, match="--enable-msc"):
        arguments_module.relax_validate_args(args)


def test_arguments_async_checkpoint_preserves_native_writer_options(arguments_module):
    args = _args()
    args.custom_megatron_init_path = None
    args.async_ckpt_use_cpu_shm = True
    args.dist_ckpt_workers = 2
    args.enable_msc = True
    arguments_module.relax_validate_args(args)


def test_arguments_async_checkpoint_allows_foreground_snapshot_fallback(arguments_module):
    args = _args()
    args.offload_train = True
    args.optimizer_cpu_offload = True
    args.custom_megatron_before_train_step_hook_path = "custom.before_step"
    args.reset_optimizer_states = True
    arguments_module.relax_validate_args(args)


def test_arguments_async_checkpoint_skips_rollout_only_debugging(arguments_module):
    args = _args()
    args.debug_rollout_only = True
    args.async_save = False
    args.enable_msc = True
    arguments_module.relax_validate_args(args)


def test_async_checkpoint_install_validates_wrapped_hooks_before_cuda():
    args = _args()
    args.custom_megatron_init_path = "custom.install"
    args.dist_ckpt_workers = 2
    with pytest.raises(ValueError, match="--dist-ckpt-workers"):
        checkpoint.install(args)

    # Reference-only actors must not install or validate a save writer.
    checkpoint.install(Namespace(only_load_weight=True))
