# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""FIPO configuration through the production CLI and late YAML merge."""

from __future__ import annotations

import argparse
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from relax.algorithms.fipo import FIPOConfig
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


arguments_module = _arguments_module_fixture


def _parse(module: ModuleType, *flags: str) -> argparse.Namespace:
    module.RouterArgs = SimpleNamespace(add_cli_args=lambda parser, **kwargs: parser)
    parser = argparse.ArgumentParser()
    module.get_slime_extra_args_provider()(parser)
    return parser.parse_args(["--advantage-estimator", "fipo", "--n-samples-per-prompt", "4", *flags])


def test_fipo_cli_overrides_and_explicit_none(arguments_module: ModuleType) -> None:
    args = _parse(
        arguments_module,
        "--fipo-decay-rate",
        "9",
        "--fipo-gamma",
        "0.75",
        "--fipo-alpha",
        "0.2",
        "--fipo-kl-mode",
        "k3",
        "--fipo-clip-low",
        "0.4",
        "--fipo-clip-high",
        "1.7",
        "--fipo-safety-threshold",
        "2.5",
        "--fipo-safety-min-weight",
        "0.7",
        "--fipo-dual-clip",
        "4",
        "--disable-fipo-dual-clip-participation-mask",
        "--fipo-max-future-kl",
        "10",
        "--fipo-chunk-size",
        "17",
    )
    arguments_module.validate_algorithm_args(args)
    assert FIPOConfig.from_args(args) == FIPOConfig(
        decay_rate=9,
        gamma=0.75,
        alpha=0.2,
        kl_mode="k3",
        clip_low=0.4,
        clip_high=1.7,
        safety_threshold=2.5,
        safety_min_weight=0.7,
        dual_clip=4,
        dual_clip_participation_mask=False,
        max_future_kl=10,
        chunk_size=17,
    )
    disabled = _parse(
        arguments_module,
        "--fipo-gamma",
        "NONE",
        "--fipo-clip-low",
        "None",
        "--fipo-clip-high",
        "none",
        "--fipo-safety-threshold",
        "none",
        "--fipo-dual-clip",
        "none",
    )
    arguments_module.validate_algorithm_args(disabled)
    assert FIPOConfig.from_args(disabled) == FIPOConfig(
        gamma=None, clip_low=None, clip_high=None, safety_threshold=None, dual_clip=None
    )


@pytest.mark.parametrize(("size", "dynamic"), [(1, False), (2, False), (4, True)])
def test_fipo_startup_accepts_context_parallelism(arguments_module: ModuleType, size: int, dynamic: bool) -> None:
    args = _parse(arguments_module)
    args.context_parallel_size = size
    args.dynamic_context_parallel = dynamic
    arguments_module.validate_algorithm_args(args)
    assert args.use_critic is False
    assert FIPOConfig.from_args(args) == FIPOConfig()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gamma", 1.1),
        ("decay_rate", 0),
        ("alpha", -1),
        ("safety_threshold", math.inf),
        ("clip_low", 1.3),
        ("clip_high", math.nan),
        ("dual_clip", 1.0),
        ("chunk_size", 0),
        ("dual_clip_participation_mask", 0),
        ("max_future_kl", True),
        ("safety_min_weight", -0.1),
    ],
)
def test_fipo_startup_rejects_invalid_config(arguments_module: ModuleType, field: str, value: object) -> None:
    args = _parse(arguments_module)
    setattr(args, f"fipo_{field}", value)
    with pytest.raises(ValueError, match=field):
        arguments_module.validate_algorithm_args(args)
    args.advantage_estimator = "grpo"
    arguments_module.validate_algorithm_args(args)


@pytest.mark.parametrize(
    ("yaml", "field"),
    [
        ("fipo_clip_low: 1.2\nfipo_clip_high: 1.1\n", "clip_low"),
        ("fipo_gamma: false\n", "gamma"),
        ("fipo_alpha: .nan\n", "alpha"),
        ("fipo_kl_mode: k4\n", "kl_mode"),
    ],
)
def test_fipo_yaml_revalidates_after_cli(arguments_module: ModuleType, tmp_path: Path, yaml: str, field: str) -> None:
    config = tmp_path / "override.yaml"
    config.write_text(yaml, encoding="utf-8")
    args = _parse(arguments_module, "--custom-config-path", str(config))
    arguments_module.validate_algorithm_args(args)
    with pytest.raises(ValueError, match=field):
        arguments_module.apply_custom_config_overrides(args)
