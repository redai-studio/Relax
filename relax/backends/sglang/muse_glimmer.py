# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang launch settings for Muse-Glimmer external model package isolation."""

import argparse
from collections.abc import MutableMapping


POLICY_ENV_VARS: tuple[str, ...] = ()
MODEL_CONFIG_FIELDS = ()
_EXTERNAL_MODEL_PACKAGE = "relax.models.muse_glimmer.sglang"


def clear_policy_settings(
    args: argparse.Namespace, env: MutableMapping[str, str], *, keep_model_package: bool
) -> None:
    """Drop Muse-Glimmer external package settings inherited by an auxiliary engine."""
    if keep_model_package:
        return
    if getattr(args, "sglang_external_model_package", None) == _EXTERNAL_MODEL_PACKAGE:
        args.sglang_external_model_package = None
    if env.get("SGLANG_EXTERNAL_MODEL_PACKAGE") == _EXTERNAL_MODEL_PACKAGE:
        del env["SGLANG_EXTERNAL_MODEL_PACKAGE"]
    if env.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE") == _EXTERNAL_MODEL_PACKAGE:
        del env["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"]
        env.pop("SGLANG_EXTERNAL_MM_MODEL_ARCH", None)
