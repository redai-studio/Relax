# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise optional SwanLab tracking through MetricsService."""

import asyncio
import sys
import threading
from argparse import Namespace
from unittest.mock import Mock

import pytest


@pytest.mark.asyncio
async def test_swanlab_reports_buffered_metrics_and_finishes_once(monkeypatch, tmp_path):
    from relax.utils.metrics.service import LogMetricsBatchRequest, MetricsService, ReportStepRequest

    sdk = Mock()
    # SDK 0.10 registers a SIGINT handler when initialized on the main thread.
    init_threads = []
    sdk.init.side_effect = lambda **kw: init_threads.append(threading.current_thread()) or sdk.init.return_value
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    config = Namespace(
        use_swanlab=True,
        swanlab_project="project",
        swanlab_experiment_name="test",
        swanlab_dir=str(tmp_path),
        swanlab_mode="offline",
    )
    service = MetricsService.func_or_class.__bases__[0](None, None, config)
    sdk.init.assert_called_once_with(project="project", name="test", log_dir=str(tmp_path), mode="offline")
    assert init_threads[0] is not threading.main_thread()
    metrics = {"train/loss": 0.7, "perf/step": 15}
    await service.log_metrics_batch(LogMetricsBatchRequest(step=4, metrics=metrics))
    result = await service.report_step(ReportStepRequest(step=4))
    assert result["results"]["swanlab"] == "success"
    sdk.init.return_value.log.assert_called_once_with(data=metrics, step=4)
    results = await asyncio.gather(service.finish_tracking(), service.finish_tracking())
    assert all(r["results"] == {"swanlab": "success"} for r in results)
    sdk.init.return_value.finish.assert_called_once_with()


@pytest.mark.asyncio
async def test_swanlab_failure_does_not_block_tensorboard(monkeypatch):
    from relax.utils.metrics import service

    sdk = Mock()
    sdk.init.return_value.log.side_effect = RuntimeError("writer failed")
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    tensorboard = Mock()
    config = Namespace(use_swanlab=True, swanlab_mode="offline")
    metrics = service.MetricsService.func_or_class.__bases__[0](None, None, config)
    metrics._adapters["tensorboard"] = tensorboard
    await metrics.log_metrics_batch(service.LogMetricsBatchRequest(step=1, metrics={"loss": 0.1}))
    result = await metrics.report_step(service.ReportStepRequest(step=1))
    assert result["results"]["swanlab"].startswith("error:")
    assert result["results"]["tensorboard"] == "success"
    tensorboard.log.assert_called_once_with(data={"loss": 0.1}, step=1)
    await metrics.finish_tracking()
