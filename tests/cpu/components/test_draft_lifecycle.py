# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import importlib.util
import sys
import threading
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def draft_module(monkeypatch):
    pytest.importorskip("pydantic")
    # Exercise the real replica and Base lifecycle without starting Ray Serve.
    ray = ModuleType("ray")
    ray.serve = SimpleNamespace(deployment=lambda cls: cls, ingress=lambda app: lambda cls: cls)
    monkeypatch.setitem(sys.modules, "ray", ray)
    fastapi = ModuleType("fastapi")
    route = lambda path: lambda fn: fn
    fastapi.FastAPI = lambda: SimpleNamespace(get=route, post=route)
    monkeypatch.setitem(sys.modules, "fastapi", fastapi)
    misc = ModuleType("relax.utils.misc")
    misc.load_function = Mock()
    monkeypatch.setitem(sys.modules, misc.__name__, misc)
    path = Path(__file__).resolve().parents[3] / "relax/components/draft.py"
    spec = importlib.util.spec_from_file_location("draft_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(draft_only):
    resource = {"draft": [1, 8]}
    if not draft_only:
        resource["actor"] = [1, 8]
    return Namespace(resource=resource, draft_backend_factory_path="backend.create")


@pytest.mark.parametrize("draft_only", [False, True])
def test_draft_backend_construction_failure(draft_module, draft_only):
    draft_module.load_function.return_value = Mock(side_effect=RuntimeError("construction failed"))
    healthy = Mock()
    if draft_only:
        with pytest.raises(RuntimeError, match="construction failed"):
            draft_module.Draft(healthy, None, 8, _config(draft_only), "draft")
    else:
        draft = draft_module.Draft(healthy, None, 8, _config(draft_only), "draft")
        assert draft.get_status().state == draft_module.ServiceState.DEGRADED
        assert draft.get_status().healthy is True
        assert draft.get_metrics()["profile"] == "auxiliary"
        asyncio.run(draft.run())
    healthy.report_error.assert_not_called()


@pytest.mark.parametrize("draft_only", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_draft_run_waiting_failure_and_cleanup(draft_module, draft_only, fail):
    started = threading.Event()
    finish = threading.Event()

    def train():
        started.set()
        if not finish.wait(timeout=5):
            raise TimeoutError("test did not release trainer")
        if fail:
            raise RuntimeError("training failed")

    backend = SimpleNamespace(prepare=Mock(), train_forever=train, stop=Mock(), get_metrics=lambda: {})
    draft_module.load_function.return_value = lambda *args: backend
    healthy = Mock()
    draft = draft_module.Draft(healthy, None, 8, _config(draft_only), "draft")

    async def exercise():
        task = asyncio.create_task(draft.run())

        async def wait_started():
            while not started.is_set():
                await asyncio.sleep(0.001)

        try:
            await asyncio.wait_for(wait_started(), timeout=2)
            assert task.done() is not draft_only
        finally:
            finish.set()
        if draft_only and fail:
            with pytest.raises(RuntimeError, match="training failed"):
                await asyncio.wait_for(task, timeout=2)
        else:
            await asyncio.wait_for(task, timeout=2)

    try:
        asyncio.run(exercise())
    finally:
        finish.set()
        if draft._run_thread is not None:
            draft._run_thread.join(timeout=2)
    assert not draft._run_thread.is_alive()
    backend.prepare.assert_called_once_with(pgs=None, num_gpus=8)
    backend.stop.assert_called_once_with()
    healthy.report_error.assert_not_called()
    assert draft.get_metrics()["profile"] == ("standalone" if draft_only else "auxiliary")
    if fail:
        expected = draft_module.ServiceState.ERROR if draft_only else draft_module.ServiceState.DEGRADED
        assert draft.get_status().state == expected
        assert draft.get_status().healthy is not draft_only
    else:
        assert draft.get_status().state == draft_module.ServiceState.STOPPED
