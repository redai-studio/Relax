# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise optional SwanLab tracking through MetricsService."""

import asyncio
import sys
import threading
from argparse import Namespace
from unittest.mock import Mock

import pytest

from tests.cpu.utils.test_arguments_opd_teacher_colocate import _opd_args
from tests.cpu.utils.test_arguments_opd_teacher_colocate import arguments_module as _arguments_module_fixture


arguments_module = _arguments_module_fixture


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


@pytest.mark.parametrize(
    "enabled,service,override",
    [(False, False, "use_swanlab: true"), (True, True, "use_metrics_service: false"), (True, False, "")],
)
def test_swanlab_requires_final_metrics_service_config(arguments_module, tmp_path, enabled, service, override):
    args = _opd_args()
    args.use_swanlab = enabled
    args.use_metrics_service = service
    path = tmp_path / "options.yaml"
    path.write_text(override)
    args.custom_config_path = str(path)
    with pytest.raises(ValueError, match="--use-swanlab requires --use-metrics-service"):
        arguments_module.relax_validate_args(args)


@pytest.mark.asyncio
async def test_swanlab_init_error_is_reported_without_exposing_credentials(monkeypatch):
    from relax.utils.metrics import service

    sdk = Mock()
    sdk.init.side_effect = RuntimeError("private credentials")
    monkeypatch.setitem(sys.modules, "swanlab", sdk)
    metrics = service.MetricsService.func_or_class.__bases__[0](None, None, Namespace(use_swanlab=True))
    metrics._adapters["tensorboard"] = Mock()
    await metrics.log_metrics_batch(service.LogMetricsBatchRequest(step=0, metrics={"loss": 1.0}))
    report = await metrics.report_step(service.ReportStepRequest(step=0))
    finished = await metrics.finish_tracking()
    for result in (report, finished):
        assert result["status"] == "error"
        assert result["results"] == {
            "swanlab": "error: initialization failed (RuntimeError)",
            "tensorboard": "success",
        }
    assert await metrics.finish_tracking() == finished


def test_yaml_can_enable_required_metrics_service(arguments_module, tmp_path):
    args = _opd_args()
    args.use_swanlab = True
    args.use_metrics_service = False
    path = tmp_path / "options.yaml"
    path.write_text("use_metrics_service: true")
    args.custom_config_path = str(path)
    arguments_module.relax_validate_args(args)
    assert args.use_metrics_service
