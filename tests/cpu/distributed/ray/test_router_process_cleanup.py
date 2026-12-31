# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from conftest import create_test_manager, make_mock_args

from relax.agentic import rollout as agentic
from relax.distributed.ray import rollout


def _make_manager(**args):
    manager = create_test_manager(args=make_mock_args(**args))
    manager._eval_judge = None
    return manager


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_rollout_manager_dispose_stops_owned_router_even_if_engine_shutdown_fails(monkeypatch, shutdown_fails):
    process = multiprocessing.Process(target=time.sleep, args=(30,))
    process.daemon = True
    process.start()
    monkeypatch.setattr(rollout, "_LAUNCHED_ROUTER_PROCESSES", [process])

    def shutdown_engines():
        assert process.is_alive()
        if shutdown_fails:
            raise RuntimeError("engine shutdown failed")

    manager = _make_manager()
    manager._shutdown_all_engines = Mock(side_effect=shutdown_engines)
    try:
        if shutdown_fails:
            with pytest.raises(RuntimeError, match="engine shutdown failed"):
                manager.dispose()
        else:
            manager.dispose()

        assert not process.is_alive()
        assert rollout._LAUNCHED_ROUTER_PROCESSES == []
        manager._shutdown_all_engines.assert_called_once_with()
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


@pytest.mark.parametrize("entry", ["_EVAL_ENTRY_LOCK", "_RESIDENT_ENTRY_LOCK"])
def test_dispose_releases_engines_transport_and_routers_during_active_rollout(monkeypatch, entry):
    events = []
    finished = threading.Event()
    shutdown = agentic.shutdown_agentic_resident_pipeline

    def cleanup():
        shutdown()
        finished.set()

    monkeypatch.setattr(agentic, "shutdown_agentic_resident_pipeline", cleanup)
    monkeypatch.setattr(rollout, "detach_tq_client", lambda: events.append("detach"))
    monkeypatch.setattr(rollout, "stop_launched_routers", lambda: events.append("routers"))
    manager = _make_manager(use_agentic_rollout=True, eval_interval=1, num_rollout=2, hybrid=True)
    manager.data_system_client = object()
    manager._shutdown_all_engines = lambda: events.append("engines")
    with ThreadPoolExecutor(max_workers=1) as pool, getattr(agentic, entry):
        dispose = pool.submit(manager.dispose)
        assert isinstance(dispose.exception(timeout=3), TimeoutError)
        assert events == ["engines", "detach", "routers"]
        assert not finished.is_set()
    assert finished.wait(3)


def test_dispose_propagates_resident_cleanup_failure(monkeypatch):
    monkeypatch.setattr(
        agentic, "shutdown_agentic_resident_pipeline", Mock(side_effect=RuntimeError("missing receipt"))
    )
    monkeypatch.setattr(rollout, "stop_launched_routers", Mock())
    manager = _make_manager(use_agentic_rollout=True, eval_interval=1, num_rollout=2, hybrid=True)
    manager._shutdown_all_engines = Mock()
    with pytest.raises(RuntimeError, match="missing receipt"):
        manager.dispose()
    manager._shutdown_all_engines.assert_called_once()
    rollout.stop_launched_routers.assert_called_once()
