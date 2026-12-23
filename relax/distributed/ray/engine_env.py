# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Defaults resolved after each engine worker's environment overrides."""

import os


def finalize_engine_env(env_vars: dict[str, str]) -> dict[str, str]:
    sleep_comm = env_vars.get("SGLANG_NPU_SLEEP_COMM", os.environ.get("SGLANG_NPU_SLEEP_COMM", "0"))
    env_vars.setdefault(
        "SGLANG_MEMORY_SAVER_CUDA_GRAPH",
        os.environ.get("SGLANG_MEMORY_SAVER_CUDA_GRAPH", "false" if sleep_comm == "1" else "true"),
    )
    for key in (
        "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
        "SGLANG_OPT_FUSE_MHC_POST_PRE",
        "TASK_QUEUE_ENABLE",
        "ASCEND_USE_FIA",
        "HCCL_OP_EXPANSION_MODE",
        "STREAMS_PER_DEVICE",
        "SGLANG_SET_CPU_AFFINITY",
        "SGLANG_NPU_FUSED_MOE_MODE",
        "TORCH_NPU_DEVICE_CAPABILITY",
    ):
        if key not in env_vars and (val := os.environ.get(key)) is not None:
            env_vars[key] = val
    return env_vars
