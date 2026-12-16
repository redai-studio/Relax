# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang launch settings for GLM-5.3-Flash policy engines."""

import argparse
import os
from collections.abc import MutableMapping
from typing import Any


POLICY_ENV_VARS: tuple[str, ...] = ()
MODEL_CONFIG_FIELDS: tuple[str, ...] = ()
PROCESSOR_PACKAGE = "relax.backends.sglang.glm53_flash.processors"


def clear_policy_settings(
    args: argparse.Namespace, env: MutableMapping[str, str], *, keep_model_package: bool
) -> None:
    """Drop the GLM-5.3 processor override inherited by an auxiliary engine."""
    del args
    if keep_model_package:
        return
    if env.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE") == PROCESSOR_PACKAGE:
        del env["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"]


def configure_policy(args: argparse.Namespace, kwargs: dict[str, Any]) -> None:
    """Register GLM-5.3's external multimodal processor when no override is
    set."""
    del kwargs
    if getattr(args, "sglang_external_model_package", None):
        return
    if not os.environ.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"):
        os.environ["SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE"] = PROCESSOR_PACKAGE
