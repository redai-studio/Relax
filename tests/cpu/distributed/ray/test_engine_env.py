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


def test_npu_acl_format_and_mhc_env_forwarded_without_overwriting(monkeypatch):
    monkeypatch.setenv("SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT", "1")
    monkeypatch.setenv("SGLANG_OPT_FUSE_MHC_POST_PRE", "0")
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    resolved = finalize_engine_env({})
    assert resolved["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] == "1"
    assert resolved["SGLANG_OPT_FUSE_MHC_POST_PRE"] == "0"
    assert resolved["TASK_QUEUE_ENABLE"] == "1"

    explicit = finalize_engine_env({"SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "0", "TASK_QUEUE_ENABLE": "0"})
    assert explicit["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] == "0"
    assert explicit["TASK_QUEUE_ENABLE"] == "0"


def test_npu_g2a_safe_runtime_envs_forwarded_without_overwriting(monkeypatch):
    g2a_safe = {
        "ASCEND_USE_FIA": "1",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "STREAMS_PER_DEVICE": "32",
        "SGLANG_SET_CPU_AFFINITY": "1",
        "SGLANG_NPU_FUSED_MOE_MODE": "1",
        "TORCH_NPU_DEVICE_CAPABILITY": "8.0",
    }
    for key in g2a_safe:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("HCCL_BUFFSIZE", raising=False)

    # Unset variables stay absent (no unintended CUDA/default side effects).
    empty_resolved = finalize_engine_env({})
    for key in (*g2a_safe, "HCCL_BUFFSIZE"):
        assert key not in empty_resolved

    for key, val in g2a_safe.items():
        monkeypatch.setenv(key, val)
    resolved = finalize_engine_env({})
    for key, val in g2a_safe.items():
        assert resolved[key] == val
    assert "HCCL_BUFFSIZE" not in resolved

    # Explicit worker overrides win over driver environment.
    explicit = finalize_engine_env({"ASCEND_USE_FIA": "0", "STREAMS_PER_DEVICE": "16"})
    assert explicit["ASCEND_USE_FIA"] == "0"
    assert explicit["STREAMS_PER_DEVICE"] == "16"
    assert explicit["HCCL_OP_EXPANSION_MODE"] == "AIV"
