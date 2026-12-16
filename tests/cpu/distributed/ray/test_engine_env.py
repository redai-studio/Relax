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
