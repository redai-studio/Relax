# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DFlash config factory for the existing Relax offline draft role."""

import argparse
from collections.abc import Sequence
from typing import Any

from relax.backends.specforge.build_offline_config import add_dspark_arguments, build_dspark_config_from_args


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    return add_dspark_arguments(parser, algorithm="dflash")


def build_config(
    argv: Sequence[str] | argparse.Namespace | None = None, *, role_args: argparse.Namespace | None = None
) -> dict[str, Any]:
    if not isinstance(argv, argparse.Namespace):
        parser = add_dspark_arguments(
            argparse.ArgumentParser(description=__doc__, allow_abbrev=False),
            ray_managed=role_args is not None,
            algorithm="dflash",
        )
        argv = parser.parse_args(argv)
    return build_dspark_config_from_args(argv, role_args=role_args, algorithm="dflash")
