# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import multiprocessing
import time
from unittest.mock import Mock

import pytest
from conftest import HAS_DEPS


pytestmark = pytest.mark.skipif(not HAS_DEPS, reason="Missing ray/sglang dependencies")


@pytest.mark.parametrize("shutdown_fails", [False, True])
def test_rollout_pool_disposes_router_after_engine_shutdown(monkeypatch, shutdown_fails):
    from relax.distributed.ray import rollout

    process = multiprocessing.Process(target=time.sleep, args=(30,))
    process.daemon = True
    process.start()
    monkeypatch.setattr(rollout, "_LAUNCHED_ROUTER_PROCESSES", [process])

    def shutdown_engines():
        assert process.is_alive()
        if shutdown_fails:
            raise RuntimeError("engine shutdown failed")

    from relax.distributed.ray.rollout import RolloutEnginePool

    pool = object.__new__(RolloutEnginePool)
    pool.__dict__.update(
        _eviction_monitor_thread=None,
        _engine_shutdown_confirmed=False,
        _stop_eviction_monitor=Mock(),
        _health_monitors=[],
        _eval_judge=None,
        _shutdown_all_engines=Mock(side_effect=shutdown_engines),
    )
    pool.data_system_client = None
    try:
        if shutdown_fails:
            with pytest.raises(RuntimeError, match="engine shutdown failed"):
                pool.dispose_rollout_engines()
        else:
            pool.dispose_rollout_engines()

        if shutdown_fails:
            assert process.is_alive()
            pool._shutdown_all_engines.side_effect = None
            pool.dispose_rollout_engines()

        assert not process.is_alive()
        assert rollout._LAUNCHED_ROUTER_PROCESSES == []
        assert pool._shutdown_all_engines.call_count == 1 + shutdown_fails
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
