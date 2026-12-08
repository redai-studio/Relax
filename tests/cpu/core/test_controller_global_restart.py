# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import concurrent.futures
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
    "driver_stopped, actor_fails, manager_pending, initial_router_ip, expected_router_ip",
    [
        (1, False, False, "127.0.0.1", None),
        (0, False, False, None, None),
        (1, True, False, "127.0.0.1", None),
        (1, False, True, "127.0.0.1", None),
        (0, False, False, "external-router.example", "external-router.example"),
    ],
    ids=[
        "agentic-driver",
        "manager",
        "manager-unavailable",
        "manager-query-pending",
        "external-primary-local-auxiliary",
    ],
)
def test_global_restart_cleans_both_router_owners(
    monkeypatch, driver_stopped, actor_fails, manager_pending, initial_router_ip, expected_router_ip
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
        delete_deployment=lambda: controller_module.serve.delete("rollout"),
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
    controller._metrics_service_enabled = False
    controller._autoscaler_config = None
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

    if manager_pending or actor_fails:
        if manager_pending:
            dispose_remote.assert_not_called()
            assert "manager query cancelled" in events
        else:
            dispose_remote.assert_called_once_with()
        assert "resource release could not be confirmed" in str(controller._restart_error)
        assert f"delete {controller_module.ROLES.rollout}" not in events
        assert "ray shutdown" not in events
        return
    dispose_remote.assert_called_once_with()
    assert events.index("dispose manager") < events.index(f"delete {controller_module.ROLES.rollout}")
    stop_driver.assert_called_once_with()
    assert events.index("stop driver router") < events.index("ray shutdown") < events.index("reinit")
    controller_module.ray.init.assert_called_once_with(runtime_env=controller.runtime_env)
    assert controller._restart_error is None
    assert controller._restart_done_event.is_set()


@pytest.mark.parametrize("aborted", [False, True])
def test_managed_genrm_cleanup_waits_for_serve_response(monkeypatch, aborted):
    """Serve responses require result(), unlike backend Actor ObjectRefs."""
    from ray.serve._private.common import RequestMetadata
    from ray.serve.handle import DeploymentResponse

    from relax.distributed.ray import inference_handle

    events = []

    def finish_close(timeout_s):
        assert 119 < timeout_s <= 120
        events.append("closed")

    future = concurrent.futures.Future()
    future.set_result(SimpleNamespace(get=finish_close))
    response = DeploymentResponse(future, RequestMetadata("close-genrm", "close-genrm"))
    service = SimpleNamespace(
        _deployed=True,
        _stop_heartbeat_thread=Mock(),
        delete_deployment=lambda: controller_module.serve.delete("genrm"),
        handle=SimpleNamespace(close=SimpleNamespace(remote=lambda: response)),
        pgs=None,
    )
    controller = object.__new__(Controller)
    controller.config = SimpleNamespace()
    controller.serve_dict = {controller_module.GENRM_ROLE: service}
    monkeypatch.setattr(inference_handle, "use_managed_auxiliary", lambda config: True)
    monkeypatch.setattr(controller_module.serve, "delete", lambda role: events.append("deleted"))
    if aborted:
        controller._cleanup_aborted_service(controller_module.GENRM_ROLE, service, deploy=True)
        assert events == ["closed", "deleted"]
    else:
        controller._dispose_managed_genrm()
        assert events == ["closed"]
