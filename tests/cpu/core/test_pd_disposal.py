# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tests.cpu.core.controller_test_utils import load_controller_with_stubbed_dependencies


@pytest.fixture
def controller_module():
    return load_controller_with_stubbed_dependencies("_test_pd_disposal_controller")


@pytest.mark.parametrize("fails", [False, True])
def test_controller_reports_rollout_disposal_result(monkeypatch, controller_module, fails):
    controller = object.__new__(controller_module.Controller)
    dispose = AsyncMock(side_effect=RuntimeError("owner unavailable") if fails else None)
    handle = SimpleNamespace(dispose_rollout=SimpleNamespace(remote=dispose))
    controller.serve_dict = {controller_module.ROLES.rollout: SimpleNamespace(handle=handle)}
    monkeypatch.setattr(controller_module, "run", asyncio.run)

    assert controller._dispose_rollout_manager() is (not fails)
    dispose.assert_awaited_once_with()


def test_controller_times_out_when_rollout_disposal_stalls(monkeypatch, controller_module):
    controller = object.__new__(controller_module.Controller)

    async def unavailable():
        await asyncio.Event().wait()

    handle = SimpleNamespace(dispose_rollout=SimpleNamespace(remote=unavailable))
    controller.serve_dict = {controller_module.ROLES.rollout: SimpleNamespace(handle=handle)}
    monkeypatch.setattr(controller_module, "run", asyncio.run)
    assert not controller._dispose_rollout_manager(dispose_timeout=0.001)


def test_controller_shutdown_disposes_rollout_owner(monkeypatch, controller_module):
    controller = object.__new__(controller_module.Controller)
    events = []
    dispose = AsyncMock(side_effect=lambda: events.append("dispose"))
    service = SimpleNamespace(handle=SimpleNamespace(dispose_rollout=SimpleNamespace(remote=dispose)))
    controller.serve_dict = {controller_module.ROLES.rollout: service}
    controller.config = SimpleNamespace(colocate=False)
    genrm = Mock()
    genrm.handle.close.remote.return_value.result.side_effect = TimeoutError("GenRM unavailable")
    controller.serve_dict[controller_module.GENRM_ROLE] = genrm
    controller._teacher_manager = None
    controller._shutdown_agentic_rollout_services = lambda: events.append("agentic")
    controller._cleanup_s3_model_weights_after_init = Mock()
    monkeypatch.setattr(controller_module, "run", asyncio.run)
    monkeypatch.setattr(controller_module, "shutdown_managed_opd_teacher", lambda _: events.append("teacher"))
    monkeypatch.setitem(
        sys.modules,
        "relax.distributed.ray.rollout",
        SimpleNamespace(stop_launched_routers=lambda: events.append("routers") or 0),
    )

    controller.shutdown()

    dispose.assert_awaited_once_with()
    genrm.handle.close.remote.return_value.result.assert_called_once()
    assert events == ["dispose", "teacher", "agentic", "routers"]
    controller._cleanup_s3_model_weights_after_init.assert_called_once_with(force=True)


def test_global_restart_disposes_owner_before_deleting_deployments(monkeypatch, controller_module):
    controller = object.__new__(controller_module.Controller)
    controller._global_restart_count = 0
    controller._max_global_restart = 3
    controller.config = SimpleNamespace()
    controller.runtime_env = {}
    controller._health_manager = SimpleNamespace(_checker=None, stop=Mock())
    controller.serve_dict = {
        controller_module.ROLES.rollout: SimpleNamespace(
            _stop_heartbeat_thread=Mock(), delete_deployment=lambda: controller_module.serve.delete("inference")
        )
    }
    events = []
    controller._cancel_pending_tasks = lambda: events.append("cancel")
    controller._dispose_rollout_manager = Mock(side_effect=lambda: events.append("dispose") or True)
    monkeypatch.setattr(controller_module, "recovery_load_path", lambda config: None)

    class ReachedDeletion(BaseException):
        pass

    def delete(role):
        events.append("delete")
        raise ReachedDeletion

    monkeypatch.setattr(controller_module.serve, "delete", delete)
    genrm = Mock()
    genrm.handle.close.remote.return_value.result.side_effect = [RuntimeError("GenRM still live"), None]
    controller.serve_dict[controller_module.GENRM_ROLE] = genrm
    with pytest.raises(RuntimeError, match="GenRM still live"):
        controller._run_global_restart()
    assert controller.serve_dict[controller_module.GENRM_ROLE] is genrm
    assert "delete" not in events
    teacher = Mock()
    controller._teacher_manager = teacher
    controller.config._teacher_inference_manager_handle = teacher
    genrm.handle.close.remote.return_value.result.side_effect = None
    monkeypatch.setattr(controller_module.ray, "get", Mock(side_effect=[TimeoutError("Teacher still live"), None]))
    kill = Mock()
    monkeypatch.setattr(controller_module.ray, "kill", kill)
    with pytest.raises(TimeoutError, match="Teacher still live"):
        controller._run_global_restart()
    assert "delete" not in events
    assert controller._teacher_manager is teacher
    assert controller.config._teacher_inference_manager_handle is teacher
    kill.assert_not_called()
    events.clear()
    with pytest.raises(ReachedDeletion):
        controller._run_global_restart()
    assert events == ["cancel", "dispose", "delete"]
    kill.assert_called_once_with(teacher)
    assert controller._teacher_manager is None
    assert not hasattr(controller.config, "_teacher_inference_manager_handle")
