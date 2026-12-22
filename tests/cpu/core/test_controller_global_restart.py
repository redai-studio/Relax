# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


try:
    import relax.core.controller as controller_module

    Controller = controller_module.Controller
except (ImportError, AssertionError) as exc:
    pytest.skip(f"relax.core.controller requires the full runtime environment: {exc}", allow_module_level=True)


@pytest.mark.parametrize("restarting, fail_finish", [(False, False), (False, True), (True, False)])
def test_reference_cleanup_precedes_tq_teardown_and_failure_is_not_retried(monkeypatch, restarting, fail_finish):
    import relax.distributed.replay_manager as replay

    events = []

    def finish():
        events.append("finish")
        if fail_finish:
            raise RuntimeError("body cleanup failed")

    store = SimpleNamespace(
        close_run=finish,
        abandon_run=lambda: events.append("abandon"),
    )
    manager = replay.ReplayManager(config=replay.ReplayConfig(delivery="reference", run_id="a"))
    manager._store_instance = store
    manager._owns_run = True
    monkeypatch.setattr(replay, "replay_data_manager", manager)
    monkeypatch.setenv("RELAX_REPLAY_RUN_ID", "a")
    monkeypatch.setattr(controller_module, "close_tq_owner", lambda owner: events.append("tq_close"))
    controller = object.__new__(Controller)
    controller.requires_clean_shutdown = True
    controller._shutdown_services = lambda: events.append("stop_services")
    controller.runtime_env = {}
    controller._tq_legacy_init = False
    controller._tq_owner = object()
    if fail_finish:
        with pytest.raises(RuntimeError, match="body cleanup failed"):
            controller.shutdown()
        with pytest.raises(RuntimeError, match="previously failed"):
            manager.finish_run()
        assert events == ["stop_services", "finish", "abandon", "tq_close"]
    elif restarting:
        controller._close_data_system(restarting=True)
        assert events == ["abandon", "tq_close"]
    else:
        controller.shutdown()
        assert events == ["stop_services", "finish", "tq_close"]
    assert controller._tq_owner is None


def test_restart_cycle_ack_is_published_after_old_state_is_cleared():
    controller = object.__new__(Controller)
    controller._restart_lock = threading.RLock()
    controller._restart_done_event = threading.Event()
    controller._restart_done_event.set()
    controller._restart_mode = "local"
    controller._restart_error = None
    controller._restarting = True

    class StartNextCycleOnAck:
        def set(self):
            assert controller._restarting is False
            assert controller._restart_mode is None
            controller._restarting = True
            controller._restart_mode = "global"

    controller._restart_consumed_event = StartNextCycleOnAck()

    restart_mode, restart_error = controller._consume_restart_cycle()

    assert restart_mode == "local"
    assert restart_error is None
    assert controller._restarting is True
    assert controller._restart_mode == "global"


@pytest.mark.parametrize(
    "driver_stopped, actor_fails, manager_pending, initial_router_ip, expected_router_ip, genrm_cleanup",
    [
        (1, False, False, "127.0.0.1", None, None),
        (0, False, False, None, None, None),
        (1, True, False, "127.0.0.1", None, None),
        (1, False, True, "127.0.0.1", None, None),
        (0, False, False, "external-router.example", "external-router.example", None),
        (0, False, False, None, None, "success"),
        (0, False, False, None, None, "timeout"),
    ],
    ids=[
        "agentic-driver",
        "manager",
        "manager-unavailable",
        "manager-query-pending",
        "external-primary-local-auxiliary",
        "genrm-released",
        "genrm-unverified",
    ],
)
def test_global_restart_cleans_both_router_owners(
    monkeypatch, driver_stopped, actor_fails, manager_pending, initial_router_ip, expected_router_ip, genrm_cleanup
):
    events = []
    dispose_ref = object()
    dispose_remote = Mock(side_effect=lambda: events.append("dispose manager") or dispose_ref)
    manager = SimpleNamespace(dispose=SimpleNamespace(remote=dispose_remote))

    async def get_rollout_manager():
        if manager_pending:
            pending = asyncio.get_running_loop().create_future()
            # Release on regressions so a missing timeout fails instead of hanging pytest.
            watchdog = asyncio.get_running_loop().call_later(1, pending.set_result, None)
            try:
                await pending
            except asyncio.CancelledError:
                events.append("manager query cancelled")
                raise
            finally:
                watchdog.cancel()
        return manager

    service = SimpleNamespace(
        _stop_heartbeat_thread=Mock(),
        get_rollout_manager=get_rollout_manager,
    )
    config = SimpleNamespace(
        sglang_router_ip=initial_router_ip, sglang_router_port=3000 if initial_router_ip else None
    )
    controller = object.__new__(Controller)
    controller.config = config
    controller.runtime_env = {}
    controller._global_restart_count = 0
    controller._max_global_restart = 1
    controller._health_manager = SimpleNamespace(_checker=None, stop=Mock())
    controller._cancel_pending_tasks = Mock()
    controller._close_data_system = Mock()
    controller.serve_dict = {controller_module.ROLES.rollout: service}
    if genrm_cleanup:
        config.genrm_elastic = True

        async def dispose(*, force=False):
            events.append(("dispose genrm", force))
            if genrm_cleanup == "timeout":
                raise TimeoutError("unconfirmed GPU release")

        judge = Mock()
        judge.handle.dispose_genrm.remote = dispose
        controller.serve_dict[controller_module.GENRM_ROLE] = judge
    controller._metrics_service_enabled = False
    controller._autoscaler_apps = []
    controller._shutdown_agentic_rollout_services = Mock()
    controller._restart_error = None
    controller._restart_done_event = threading.Event()
    controller._restart_consumed_event = threading.Event()
    controller._restart_consumed_event.set()
    controller._restart_lock = threading.RLock()
    # Exercise the public recovery wrapper and the actual global teardown.
    controller._inference_recovery = None
    controller._terminal_eval_error = None
    controller._local_recovery_thread = None
    controller._restart_serve = lambda role, worker: controller._run_global_restart()

    if manager_pending:
        wait_for = asyncio.wait_for

        async def short_wait_for(awaitable, *, timeout):
            assert timeout == 5.0
            return await wait_for(awaitable, timeout=0.01)

        monkeypatch.setattr(controller_module.asyncio, "wait_for", short_wait_for)

    def get(ref, *, timeout):
        assert ref is dispose_ref and timeout == 35.0
        if actor_fails:
            raise RuntimeError("Manager unavailable")
        return None

    stop_driver = Mock(side_effect=lambda: events.append("stop driver router") or driver_stopped)
    monkeypatch.setitem(
        sys.modules, "relax.distributed.ray.rollout", SimpleNamespace(stop_launched_routers=stop_driver)
    )

    monkeypatch.setattr(controller_module, "recovery_load_path", Mock())
    monkeypatch.setattr(controller_module.ray, "get", get)
    monkeypatch.setattr(controller_module.ray, "shutdown", lambda: events.append("ray shutdown"))
    monkeypatch.setattr(controller_module.ray, "init", Mock())
    monkeypatch.setattr(controller_module.serve, "delete", lambda role: events.append(f"delete {role}"))
    monkeypatch.setattr(controller_module.serve, "shutdown", Mock())
    monkeypatch.setattr(controller_module.serve, "start", Mock())
    monkeypatch.setattr(controller_module.time, "sleep", Mock())

    def reinit(self, config, runtime_env, fault_events=None, fault_recovery=None):
        events.append("reinit")
        assert config is controller.config
        assert runtime_env is controller.runtime_env
        assert fault_events is None
        assert config.sglang_router_ip == expected_router_ip
        assert config.sglang_router_port == (3000 if expected_router_ip else None)

    monkeypatch.setattr(Controller, "__init__", reinit)

    controller.restart_serve(controller_module.ROLES.rollout)

    if manager_pending:
        dispose_remote.assert_not_called()
        assert events.index("manager query cancelled") < events.index(f"delete {controller_module.ROLES.rollout}")
    else:
        dispose_remote.assert_called_once_with()
        assert events.index("dispose manager") < events.index(f"delete {controller_module.ROLES.rollout}")
    stop_driver.assert_called_once_with()
    if genrm_cleanup:
        disposed = events.index(("dispose genrm", True))
        for role in (controller_module.ROLES.rollout, controller_module.GENRM_ROLE):
            assert disposed < events.index(f"delete {role}") < events.index("ray shutdown")
        if genrm_cleanup == "timeout":
            assert isinstance(controller._restart_error.__cause__, TimeoutError)
            controller_module.ray.init.assert_not_called()
            assert "reinit" not in events
            return
    assert events.index("stop driver router") < events.index("ray shutdown") < events.index("reinit")
    controller_module.ray.init.assert_called_once_with(runtime_env=controller.runtime_env)
    assert controller._restart_error is None
    assert controller._restart_done_event.is_set()
