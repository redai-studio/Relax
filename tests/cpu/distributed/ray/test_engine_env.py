# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from relax.distributed.ray.engine_env import finalize_engine_env


@pytest.mark.parametrize(
    "driver_sleep,driver_graph,worker,expected",
    [
        ("0", None, {"SGLANG_NPU_SLEEP_COMM": "1"}, "false"),
        ("1", None, {"SGLANG_NPU_SLEEP_COMM": "0"}, "true"),
        ("1", None, {}, "false"),
        ("0", None, {"SGLANG_NPU_SLEEP_COMM": "1", "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true"}, "true"),
        ("1", "true", {}, "true"),
    ],
)
def test_graph_saver_uses_final_worker_env(monkeypatch, driver_sleep, driver_graph, worker, expected):
    monkeypatch.setenv("SGLANG_NPU_SLEEP_COMM", driver_sleep)
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    if driver_graph is not None:
        monkeypatch.setenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", driver_graph)
    assert finalize_engine_env(worker)["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == expected


def test_npu_runtime_envs_forwarded_without_overwriting(monkeypatch):
    forwarded = {
        "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1",
        "SGLANG_OPT_FUSE_MHC_POST_PRE": "0",
        "TASK_QUEUE_ENABLE": "1",
        "ASCEND_USE_FIA": "1",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "STREAMS_PER_DEVICE": "32",
        "SGLANG_SET_CPU_AFFINITY": "1",
        "SGLANG_NPU_FUSED_MOE_MODE": "1",
        "TORCH_NPU_DEVICE_CAPABILITY": "8.0",
    }
    for key in (*forwarded, "HCCL_BUFFSIZE"):
        monkeypatch.delenv(key, raising=False)
    empty_resolved = finalize_engine_env({})
    assert all(key not in empty_resolved for key in (*forwarded, "HCCL_BUFFSIZE"))

    for key, val in forwarded.items():
        monkeypatch.setenv(key, val)
    resolved = finalize_engine_env({})
    assert all(resolved[k] == v for k, v in forwarded.items()) and "HCCL_BUFFSIZE" not in resolved

    explicit = finalize_engine_env({"SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "0", "ASCEND_USE_FIA": "0"})
    assert explicit["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] == "0"
    assert explicit["ASCEND_USE_FIA"] == "0"
    assert explicit["HCCL_OP_EXPANSION_MODE"] == "AIV"
