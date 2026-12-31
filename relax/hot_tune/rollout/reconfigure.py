# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""SGLang flags applied when replacing the Rollout deployment."""

from argparse import Namespace


def configurable_fields(args: Namespace) -> list[str]:
    return [key for key in ("sglang_disable_radix_cache", "sglang_disable_overlap_schedule") if hasattr(args, key)]


def resolve(args: Namespace, candidate: dict, previous: dict) -> dict:
    for key, value in candidate.items():
        if type(value) is not bool:
            raise ValueError(f"{key} must be a boolean")
    return {k: v for k, v in (previous | candidate).items() if v != getattr(args, k)}
