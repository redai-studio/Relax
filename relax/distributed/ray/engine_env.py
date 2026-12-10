# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Defaults resolved after each engine worker's environment overrides."""

import os


def finalize_engine_env(env_vars: dict[str, str]) -> dict[str, str]:
    sleep_comm = env_vars.get("SGLANG_NPU_SLEEP_COMM", os.environ.get("SGLANG_NPU_SLEEP_COMM", "0"))
    env_vars.setdefault(
        "SGLANG_MEMORY_SAVER_CUDA_GRAPH",
        os.environ.get("SGLANG_MEMORY_SAVER_CUDA_GRAPH", "false" if sleep_comm == "1" else "true"),
    )
    return env_vars
