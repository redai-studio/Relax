# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise final tracking persistence without external services or CUDA."""

import asyncio
import threading
from argparse import Namespace
from unittest.mock import Mock

import pytest

from relax.utils.metrics.service import LogMetricsBatchRequest, MetricsService, ReportStepRequest


@pytest.fixture
def service():
    # Instantiate the service behind Ray Serve's ASGI wrapper without starting a replica.
    return MetricsService.func_or_class.__bases__[0](None, None, Namespace())


async def test_finish_persists_last_step_once(service) -> None:
    pending = []
    persisted = []

    def close_reporter() -> None:
        persisted.extend(pending)
        pending.clear()

    adapter = Mock()
    adapter.log.side_effect = lambda data, step: pending.append((step, data))
    adapter.finish.side_effect = close_reporter
    notifications = Mock()
    service._adapters.update(clearml=adapter, apprise=notifications)

    metrics = {"perf/actor_train_tok_per_s_per_card": 700.0}
    await service.log_metrics_batch(LogMetricsBatchRequest(step=9, metrics=metrics))
    await service.report_step(ReportStepRequest(step=9))
    assert pending == [(9, metrics)]
    assert not persisted

    for _ in range(2):
        assert await service.finish_tracking() == {"status": "success", "results": {"clearml": "success"}}
        assert persisted == [(9, metrics)]
    adapter.finish.assert_called_once()
    notifications.finish.assert_not_called()


async def test_finish_one_backend_failure_preserves_other_backends(service, monkeypatch) -> None:
    tensorboard, clearml = Mock(), Mock()
    tensorboard.finish.side_effect = RuntimeError("disk unavailable")
    service._adapters.update(tensorboard=tensorboard, clearml=clearml)
    service._use_wandb = True
    wandb_finish = Mock()
    monkeypatch.setattr("relax.utils.metrics.service.wandb.finish", wandb_finish)

    for _ in range(2):
        assert await service.finish_tracking() == {
            "status": "error",
            "results": {"tensorboard": "error: disk unavailable", "clearml": "success", "wandb": "success"},
        }
        tensorboard.finish.assert_called_once()
        clearml.finish.assert_called_once()
        wandb_finish.assert_called_once()


async def test_finish_keeps_event_loop_responsive_and_survives_waiter_cancellation(service) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def slow_finish() -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5), "test did not release reporter"

    adapter = Mock()
    adapter.finish.side_effect = slow_finish
    service._adapters["clearml"] = adapter

    first = asyncio.create_task(service.finish_tracking())
    second = asyncio.create_task(service.finish_tracking())
    try:
        # The event loop must still be able to cancel a waiter while the reporter blocks.
        await asyncio.wait_for(started.wait(), timeout=2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not second.done()
        release.set()
        expected = {"status": "success", "results": {"clearml": "success"}}
        assert await asyncio.wait_for(second, timeout=2) == expected
        assert await service.finish_tracking() == expected
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
    adapter.finish.assert_called_once()
