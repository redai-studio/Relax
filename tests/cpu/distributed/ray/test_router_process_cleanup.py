# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from conftest import HAS_DEPS


pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="Missing ray/sglang dependencies")


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_rollout_manager_dispose_stops_owned_router_even_if_engine_shutdown_fails(monkeypatch, shutdown_fails):
    from relax.distributed.ray import rollout

    process = multiprocessing.Process(target=time.sleep, args=(30,))
    process.daemon = True
    process.start()
    monkeypatch.setattr(rollout, "_LAUNCHED_ROUTER_PROCESSES", [process])

    def shutdown_engines():
        assert process.is_alive()
        if shutdown_fails:
            raise RuntimeError("engine shutdown failed")

    manager = SimpleNamespace(
        _stop_eviction_monitor=Mock(),
        _health_monitors=[],
        _eval_judge=None,
        _shutdown_all_engines=Mock(side_effect=shutdown_engines),
    )
    try:
        if shutdown_fails:
            with pytest.raises(RuntimeError, match="engine shutdown failed"):
                rollout.RolloutManager.dispose.__func__(manager)
        else:
            rollout.RolloutManager.dispose.__func__(manager)

        assert not process.is_alive()
        assert rollout._LAUNCHED_ROUTER_PROCESSES == []
        manager._shutdown_all_engines.assert_called_once_with()
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


@pytest.mark.parametrize("entry", ["_EVAL_ENTRY_LOCK", "_RESIDENT_ENTRY_LOCK"])
def test_dispose_releases_engines_transport_and_routers_during_active_rollout(monkeypatch, entry):
    from relax.agentic import rollout as agentic
    from relax.distributed.ray import rollout

    events = []
    finished = threading.Event()
    shutdown = agentic.shutdown_agentic_resident_pipeline

    def cleanup():
        shutdown()
        finished.set()

    monkeypatch.setattr(agentic, "shutdown_agentic_resident_pipeline", cleanup)
    monkeypatch.setattr(rollout, "detach_tq_client", lambda: events.append("detach"))
    monkeypatch.setattr(rollout, "stop_launched_routers", lambda: events.append("routers"))
    manager = SimpleNamespace(
        args=SimpleNamespace(use_agentic_rollout=True, eval_interval=1, num_rollout=2, hybrid=True),
        _stop_eviction_monitor=Mock(),
        _health_monitors=[],
        _eval_judge=None,
        data_system_client=object(),
        _shutdown_all_engines=lambda: events.append("engines"),
    )
    with ThreadPoolExecutor(max_workers=1) as pool, getattr(agentic, entry):
        dispose = pool.submit(rollout.RolloutManager.dispose.__func__, manager)
        assert isinstance(dispose.exception(timeout=3), TimeoutError)
        assert events == ["engines", "detach", "routers"]
        assert not finished.is_set()
    assert finished.wait(3)


def test_dispose_propagates_resident_cleanup_failure(monkeypatch):
    from relax.agentic import rollout as agentic
    from relax.distributed.ray import rollout

    monkeypatch.setattr(
        agentic, "shutdown_agentic_resident_pipeline", Mock(side_effect=RuntimeError("missing receipt"))
    )
    monkeypatch.setattr(rollout, "stop_launched_routers", Mock())
    manager = SimpleNamespace(
        args=SimpleNamespace(use_agentic_rollout=True, eval_interval=1, num_rollout=2, hybrid=True),
        _stop_eviction_monitor=Mock(),
        _health_monitors=[],
        _eval_judge=None,
        _shutdown_all_engines=Mock(),
    )
    with pytest.raises(RuntimeError, match="missing receipt"):
        rollout.RolloutManager.dispose.__func__(manager)
    manager._shutdown_all_engines.assert_called_once()
    rollout.stop_launched_routers.assert_called_once()
