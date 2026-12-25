# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise production control flow without a Ray cluster or GPU workers."""

import asyncio
import importlib.util
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from relax.components.background_loop import BackgroundLoopRunner
from relax.components.recovery import RecoveryGate
from tests.cpu.core.controller_test_utils import load_controller_with_stubbed_dependencies


ROOT = Path(__file__).resolve().parents[3]
_MISSING = object()


def _load_controller_module(monkeypatch, module_name: str = "_test_recovery_controller"):
    import transfer_queue

    # Data-system initialization is a cluster boundary in this contract. Older
    # host TQ builds need only these import names; no sampler behavior is faked.
    for name in ("SeqlenBalancedSampler", "StreamingTokenBudgetSampler"):
        if not hasattr(transfer_queue, name):
            monkeypatch.setattr(transfer_queue, name, type(name, (), {}), raising=False)
    return load_controller_with_stubbed_dependencies(module_name)


def _load_train_module(monkeypatch, module_name: str = "_test_recovery_train"):
    from types import ModuleType

    controller_mod = _load_controller_module(monkeypatch, f"{module_name}_controller")
    saved_ctrl = sys.modules.get("relax.core.controller", _MISSING)
    saved_args = sys.modules.get("relax.utils.arguments", _MISSING)
    core_module = sys.modules.get("relax.core")
    had_ctrl_attr = core_module is not None and hasattr(core_module, "controller")
    orig_ctrl_attr = getattr(core_module, "controller", None) if had_ctrl_attr else None
    utils_module = sys.modules.get("relax.utils")
    had_args_attr = utils_module is not None and hasattr(utils_module, "arguments")
    orig_args_attr = getattr(utils_module, "arguments", None) if had_args_attr else None
    try:
        sys.modules["relax.core.controller"] = controller_mod
        if core_module is not None:
            core_module.controller = controller_mod
        if saved_args is _MISSING:
            args_stub = ModuleType("relax.utils.arguments")
            args_stub.parse_args = lambda: None
            sys.modules["relax.utils.arguments"] = args_stub
            if utils_module is not None:
                utils_module.arguments = args_stub
        train_path = ROOT / "relax" / "entrypoints" / "train.py"
        spec = importlib.util.spec_from_file_location(module_name, train_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(module_name, None)
        if saved_ctrl is _MISSING:
            sys.modules.pop("relax.core.controller", None)
        else:
            sys.modules["relax.core.controller"] = saved_ctrl
        if saved_args is _MISSING:
            sys.modules.pop("relax.utils.arguments", None)
        else:
            sys.modules["relax.utils.arguments"] = saved_args
        if core_module is not None:
            if had_ctrl_attr:
                core_module.controller = orig_ctrl_attr
            elif hasattr(core_module, "controller"):
                delattr(core_module, "controller")
        if utils_module is not None:
            if had_args_attr:
                utils_module.arguments = orig_args_attr
            elif hasattr(utils_module, "arguments"):
                delattr(utils_module, "arguments")


def actor_fixture(monkeypatch, health=True, fail=True, report_fail=False):
    from relax.components.actor import Actor

    reported = threading.Event()
    error = ValueError("training failed")

    def report(*args):
        return object()

    def get(ref, timeout):
        if report_fail:
            raise TimeoutError("health unavailable")
        reported.set()

    cls = Actor.func_or_class.__mro__[1]
    monkeypatch.setattr("relax.utils.tq.lifecycle.detach_tq_client", Mock())
    monkeypatch.setitem(cls._background_run.__globals__, "ray", SimpleNamespace(get=get))
    actor = object.__new__(cls)
    actor.config = SimpleNamespace(num_rollout=2, fully_async=True, use_health_check=health)
    actor._recovery = RecoveryGate(actor.config, "actor")
    actor.role = "actor"
    actor.step = 0
    actor._loop_runner = BackgroundLoopRunner()
    actor._pending_sft_clear = None
    actor._lock = threading.Lock()
    actor._stop_event = threading.Event()
    actor._logger_instance = logging.getLogger(__name__)
    actor.healthy = SimpleNamespace(report_error=SimpleNamespace(remote=report), update_heartbeat=Mock())
    actor.data_system_client = Mock()
    actor._execute_training = Mock(side_effect=error if fail else None, return_value=False)
    return actor, reported, error


def test_actor_failure_waits_for_recovery_and_reaches_all_callers(monkeypatch):
    actor, reported, error = actor_fixture(monkeypatch)

    async def check():
        first = asyncio.create_task(actor.run())
        assert await asyncio.to_thread(reported.wait, 2)
        second = asyncio.create_task(actor.run())
        await asyncio.sleep(0.02)
        assert not first.done() and not second.done()
        actor._stop_event.set()
        results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 2)
        assert all(result is error for result in results)

    asyncio.run(check())


@pytest.mark.parametrize("health,report_fail", [(False, False), (True, True)])
def test_actor_failure_without_recovery_propagates_original(monkeypatch, health, report_fail):
    actor, _, error = actor_fixture(monkeypatch, health=health, report_fail=report_fail)
    with pytest.raises(ValueError) as caught:
        asyncio.run(actor.run())
    assert caught.value is error


def test_actor_only_completes_after_all_steps(monkeypatch):
    actor, _, _ = actor_fixture(monkeypatch, fail=False)
    asyncio.run(actor.run())
    assert actor.step == 2
    assert actor._execute_training.call_count == 2


@pytest.mark.parametrize("health", [False, True])
def test_actor_early_stop_is_not_success_or_health_failure(monkeypatch, health):
    actor, reported, _ = actor_fixture(monkeypatch, health=health, fail=False)
    actor._stop_event.set()
    with pytest.raises(RuntimeError, match="before all training"):
        asyncio.run(actor.run())
    assert not reported.is_set()
    actor._execute_training.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,health,report_fails", [("write", True, False), ("reset", False, False), ("write", True, True)]
)
async def test_advantages_reports_worker_failure_before_recovery(monkeypatch, failure, health, report_fails):
    import torch

    from relax.components import advantages

    error = TimeoutError("TransferQueue acknowledgement lost")
    client = Mock()
    client.reset_consumption.side_effect = error if failure == "reset" else None
    client.async_check_consumption_status = AsyncMock(side_effect=[False, True])
    client.async_get_meta = AsyncMock(return_value=SimpleNamespace(size=1, samples=[0]))
    client.async_get_data = AsyncMock(return_value={})
    client.async_put = AsyncMock(side_effect=error)
    monkeypatch.setattr(advantages, "attach_tq_client", lambda *a, **kw: client)
    monkeypatch.setattr(advantages, "run_", asyncio.run)

    reported = asyncio.Event()

    async def report(role, message):
        reported.set()
        if report_fails:
            raise RuntimeError("health service unavailable")

    health_rpc = AsyncMock(side_effect=report)
    config = SimpleNamespace(
        tq_config={},
        use_health_check=health,
        num_rollout=2,
        global_batch_size=1,
        num_iters_per_train_update=1,
        advantage_estimator="grpo",
        kl_coef=0,
        use_kl_loss=False,
        use_opd=False,
    )
    cls = next(c for c in advantages.Advantages.func_or_class.__mro__ if "_run_blocking" in c.__dict__)
    worker = cls(SimpleNamespace(report_error=SimpleNamespace(remote=health_rpc)), None, 0, config, "advantages")
    worker.set_step(1)
    worker.compute_advantages_and_returns = Mock(return_value={"advantages": torch.tensor([1.0])})
    task = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(reported.wait(), timeout=3)
        if health and not report_fails:
            done, _ = await asyncio.wait({task}, timeout=0.05)
            assert not done
        else:
            with pytest.raises(TimeoutError) as caught:
                await asyncio.wait_for(task, timeout=3)
            assert caught.value.args == error.args
            if report_fails:
                assert isinstance(caught.value.__cause__, RuntimeError)
        health_rpc.assert_awaited_once_with(
            worker.role, f"Advantage computation failed at step 1: TimeoutError: {error}"
        )
        assert client.async_put.await_count == (failure == "write")
        assert worker.step == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        worker.data_system_client = None


def controller_fixture(monkeypatch):
    controller_mod = _load_controller_module(monkeypatch)
    ctrl = object.__new__(controller_mod.Controller)
    ctrl._fault_events = None
    ctrl._fault_recovery = None
    ctrl._fault_rebuild_ready = None
    ctrl._restart_done_event = threading.Event()
    ctrl._restart_lock = threading.RLock()
    ctrl._restart_consumed_event = threading.Event()
    ctrl._restart_consumed_event.set()
    ctrl._restart_mode = None
    ctrl._health_manager = SimpleNamespace(_checker=SimpleNamespace(_stop_event=threading.Event()))
    ctrl._restart_error = None
    ctrl._restarting = False
    ctrl._inference_recovery = None
    ctrl._terminal_eval_error = None
    ctrl._global_restart_count = 0
    ctrl._local_recovery_thread = None
    ctrl._training_wait_done = threading.Event()
    ctrl._training_wait_done.set()
    ctrl._pending_task_refs_lock = threading.Lock()
    ctrl._pending_task_refs = []
    ctrl.config = SimpleNamespace(debug_train_only=True)
    ctrl._cleanup_s3_model_weights_after_init = Mock()
    ctrl._cancel_pending_tasks = Mock()
    ctrl._report_error_to_metrics_service = Mock()
    return controller_mod, ctrl


@pytest.mark.parametrize("failure", [False, True])
def test_restart_publishes_state_and_signals_on_every_exit(monkeypatch, failure):
    _, ctrl = controller_fixture(monkeypatch)
    error = ValueError("checkpoint or teardown failed")
    event = ctrl._restart_done_event

    def restart(role, worker=None):
        assert ctrl._restarting
        assert not ctrl._restart_done_event.is_set()
        if failure:
            raise error

    ctrl._restart_serve = restart
    ctrl.restart_serve("actor")
    assert ctrl._restarting
    assert ctrl._restart_done_event is event
    assert event.is_set()
    assert ctrl._restart_error is (error if failure else None)
    assert ctrl._cancel_pending_tasks.call_count == int(failure)


@pytest.mark.parametrize("recovery_fails", [False, True])
@pytest.mark.parametrize("old_returns", [False, True])
def test_controller_retries_recovery_but_never_reports_failed_recovery_as_success(
    monkeypatch, recovery_fails, old_returns
):
    _, ctrl = controller_fixture(monkeypatch)
    calls = []
    error = ValueError("reinitialization failed")

    def restart(role, worker=None):
        if recovery_fails:
            raise error

    ctrl._restart_serve = restart

    async def service_run():
        calls.append(1)
        if len(calls) == 1:
            ctrl.restart_serve("actor")
            if not old_returns:
                raise RuntimeError("old replica deleted")

    ctrl.serve_dict = {"actor": SimpleNamespace(run=service_run, role="actor")}
    if recovery_fails:
        with pytest.raises(RuntimeError, match="global restart failed"):
            ctrl.training_loop()
        assert len(calls) == 1
        ctrl._report_error_to_metrics_service.assert_called_once_with(error)
    else:
        ctrl.training_loop()
        assert len(calls) == 2
        assert not ctrl._restarting
        assert not ctrl._restart_done_event.is_set()


def test_controller_unhandled_service_failure_propagates(monkeypatch):
    _, ctrl = controller_fixture(monkeypatch)

    async def service_run():
        raise ValueError("worker failed")

    ctrl.serve_dict = {"actor": SimpleNamespace(run=service_run, role="actor")}
    with pytest.raises(RuntimeError, match="worker failed"):
        ctrl.training_loop()
    ctrl._report_error_to_metrics_service.assert_called_once()


def test_next_recovery_waits_until_previous_error_is_consumed(monkeypatch):
    _, ctrl = controller_fixture(monkeypatch)
    error = ValueError("first recovery failed")
    ctrl._restart_serve = Mock(side_effect=error)
    ctrl.restart_serve("actor")
    next_cycle = threading.Thread(target=ctrl.restart_serve, args=("another role",), daemon=True)
    next_cycle.start()
    next_cycle.join(0.05)
    assert next_cycle.is_alive()
    assert ctrl._restart_error is error
    ctrl._restart_serve = Mock()
    mode, failure = ctrl._consume_restart_cycle()
    assert mode == "global" and failure is error
    next_cycle.join(2)
    assert not next_cycle.is_alive()
    ctrl._restart_serve.assert_called_once_with("another role", None)
    assert ctrl._restart_error is None


def test_successful_recovery_allows_later_independent_recovery(monkeypatch):
    _, ctrl = controller_fixture(monkeypatch)
    ctrl._restart_serve = Mock()
    calls = []

    async def service_run():
        calls.append(1)
        if len(calls) in (1, 3):
            ctrl.restart_serve("actor")
            raise RuntimeError("replica deleted")

    ctrl.serve_dict = {"actor": SimpleNamespace(run=service_run, role="actor")}
    ctrl.training_loop()
    ctrl.training_loop()
    assert ctrl._restart_serve.call_count == 2
    assert len(calls) == 4


def test_reinitialization_preserves_recovery_synchronization(monkeypatch):
    module = _load_controller_module(monkeypatch, "_test_recovery_reinit_controller")
    health = Mock()
    monkeypatch.setattr(module, "HealthManager", Mock(return_value=health))
    monkeypatch.setattr(module, "require_control_plane_resource", Mock())
    monkeypatch.setattr(module, "with_control_plane_affinity", lambda config, options: options)
    monkeypatch.setattr(module, "resolve_sft_num_rollout", Mock(return_value=None))
    monkeypatch.setattr(module, "create_dcs_deployment", Mock(return_value=(None, None)))
    monkeypatch.setattr(module.Controller, "_initialize_data_system", Mock())
    monkeypatch.setattr(module.Controller, "register_all_serve", Mock())
    config = SimpleNamespace(
        use_health_check=True,
        use_agentic_rollout=False,
        debug_train_only=False,
        megatron_to_hf_mode="raw",
    )
    ctrl = module.Controller(config)
    event, lock, consumed = ctrl._restart_done_event, ctrl._restart_lock, ctrl._restart_consumed_event
    ctrl._restarting = True
    error = RuntimeError("saved error")
    ctrl._restart_error = error
    ctrl.__init__(config)
    assert ctrl._restart_done_event is event
    assert ctrl._restart_lock is lock
    assert ctrl._restart_consumed_event is consumed
    assert ctrl._restarting
    assert ctrl._restart_error is error


@pytest.mark.parametrize("fails,expected", [(False, 0), (True, 1)])
def test_entrypoint_exits_nonzero_for_training_failure(monkeypatch, fails, expected):
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    train_mod = _load_train_module(monkeypatch)

    def shutdown(*, exit_code):
        raise SystemExit(exit_code)

    class FakeController:
        def __init__(self, *args, **kwargs):
            pass

        def training_loop(self):
            if fails:
                raise ValueError("failed")

    monkeypatch.setattr(train_mod, "Controller", FakeController)
    monkeypatch.setattr(train_mod, "configure_training_replay", Mock())
    monkeypatch.setattr(train_mod, "post_process_env", lambda args, env: env)
    monkeypatch.setattr(train_mod, "ray", SimpleNamespace(is_initialized=lambda: True))
    monkeypatch.setattr(train_mod, "init_tracking", Mock())
    monkeypatch.setattr(train_mod, "maybe_pin_baseline_to_stable", Mock())
    monkeypatch.setattr(train_mod, "signal", Mock())
    monkeypatch.setattr(train_mod, "atexit", Mock())
    monkeypatch.setattr(train_mod, "tracing", SimpleNamespace(initialize_run=Mock(), flush=Mock()))
    monkeypatch.setattr(train_mod, "RunRecorder", Mock(return_value=Mock()))
    monkeypatch.setattr(train_mod, "_graceful_shutdown", shutdown)

    args = SimpleNamespace(fault_events_enabled=False, use_health_check=False, fault_events_port=0)
    with pytest.raises(SystemExit) as caught:
        train_mod.main(args)
    assert caught.value.code == expected


@pytest.mark.parametrize("native_ref", [False, True])
def test_cancel_uses_the_matching_ray_api(monkeypatch, native_ref):
    controller_mod = _load_controller_module(monkeypatch)
    fake_ray = SimpleNamespace(cancel=Mock(), ObjectRef=type("ObjectRef", (), {}))
    monkeypatch.setattr(controller_mod, "ray", fake_ray)
    ctrl = object.__new__(controller_mod.Controller)
    ref = fake_ray.ObjectRef() if native_ref else SimpleNamespace(cancel=Mock())
    ctrl._pending_task_refs = [ref]
    ctrl._pending_task_refs_lock = threading.Lock()
    ctrl._cancel_pending_tasks()
    assert ctrl._pending_task_refs == []
    if native_ref:
        fake_ray.cancel.assert_called_once_with(ref, force=False)
    else:
        ref.cancel.assert_called_once_with()
        fake_ray.cancel.assert_not_called()


def test_failed_recovery_cancels_a_pending_serve_response_and_unblocks_training(monkeypatch):
    controller_mod, ctrl = controller_fixture(monkeypatch)
    monkeypatch.setattr(controller_mod, "ray", SimpleNamespace(ObjectRef=type("ObjectRef", (), {})))
    del ctrl._cancel_pending_tasks
    error = ValueError("failed before replica deletion")
    ctrl._restart_serve = Mock(side_effect=error)

    class Response:
        def __await__(self):
            async def wait():
                self.future = asyncio.get_running_loop().create_future()
                asyncio.get_running_loop().call_soon(ctrl.restart_serve, "actor")
                await self.future

            return wait().__await__()

        def cancel(self):
            self.future.cancel()

    response = Response()
    ctrl.serve_dict = {"actor": SimpleNamespace(run=lambda: response, role="actor")}
    with pytest.raises(RuntimeError, match="global restart failed"):
        ctrl.training_loop()
    ctrl._report_error_to_metrics_service.assert_called_once_with(error)


@pytest.mark.parametrize("failure", ["unknown_role", "counter"])
def test_early_recovery_failure_signals_and_cancels(monkeypatch, failure):
    controller_mod, ctrl = controller_fixture(monkeypatch)
    monkeypatch.setattr(controller_mod, "resolve_sft_algo_key", lambda config: "sft")
    monkeypatch.setattr(controller_mod, "ALGOS", {"sft": {"actor": object}})
    monkeypatch.setattr(controller_mod, "register_extra_roles", lambda config, algo: None)
    monkeypatch.setitem(
        sys.modules,
        "relax.core.registry",
        SimpleNamespace(resolve_algorithm=lambda config: {"actor": object}),
    )
    ctrl._health_manager.increment_restart_count = Mock(side_effect=ValueError("counter failed"))
    ctrl.restart_serve("missing" if failure == "unknown_role" else "actor")
    assert ctrl._restart_done_event.is_set()
    assert ctrl._restart_error is not None
    assert ctrl._health_manager._checker._stop_event.is_set()
    ctrl._cancel_pending_tasks.assert_called_once()


def test_local_recovery_resumes_existing_task_without_restarting_service(monkeypatch):
    _, ctrl = controller_fixture(monkeypatch)
    consumed = []

    async def resumed():
        consumed.append(True)

    def restart(role, worker=None):
        ctrl._restart_mode = "local"
        service._task_ref = resumed()

    async def first():
        ctrl.restart_serve("sft")
        raise RuntimeError("old replica deleted")

    service = SimpleNamespace(run=Mock(side_effect=first), role="sft")
    ctrl._restart_serve = restart
    ctrl.serve_dict = {"sft": service}
    ctrl.training_loop()
    assert consumed == [True]
    service.run.assert_called_once()


@pytest.mark.parametrize("role,global_restart", [("actor", True), ("rollout", True), ("sft", False)])
def test_recovery_dispatch_signals_only_after_work_finishes(role, global_restart, monkeypatch):
    controller_mod, ctrl = controller_fixture(monkeypatch)
    monkeypatch.setattr(controller_mod, "resolve_sft_algo_key", lambda config: "sft")
    monkeypatch.setattr(controller_mod, "ALGOS", {"sft": {role: object}})
    monkeypatch.setattr(controller_mod, "register_extra_roles", lambda config, algo: None)
    monkeypatch.setitem(
        sys.modules,
        "relax.core.registry",
        SimpleNamespace(resolve_algorithm=lambda config: {role: object}),
    )

    def unexpected_exit(code):
        raise AssertionError(f"unexpected drain timeout: {code}")

    monkeypatch.setattr(controller_mod.os, "_exit", unexpected_exit)
    ctrl._inference_recovery_timeout = 1
    ctrl._health_manager.increment_restart_count = Mock(return_value=1)
    ctrl._health_manager.mark_healthy = Mock()

    def work(fault_observer=None):
        assert ctrl._restarting
        assert not ctrl._restart_done_event.is_set()

    ctrl._run_global_restart = Mock(side_effect=work)
    service = SimpleNamespace(restart=Mock(side_effect=work))
    ctrl.serve_dict = {role: service}
    ctrl.restart_serve(role)
    assert ctrl._restart_error is None
    assert ctrl._restart_done_event.is_set()
    assert ctrl._run_global_restart.call_count == int(global_restart)
    assert service.restart.call_count == int(not global_restart)
    assert ctrl._restart_mode == ("global" if global_restart else "local")


def test_real_controller_initialization_wires_health_callback_and_preserves_restart_events(monkeypatch):
    module = _load_controller_module(monkeypatch, "_test_recovery_controller_contract")
    health = Mock()
    monkeypatch.setattr(module, "HealthManager", Mock(return_value=health))
    monkeypatch.setattr(module, "require_control_plane_resource", Mock())
    monkeypatch.setattr(module, "with_control_plane_affinity", lambda config, options: options)
    monkeypatch.setattr(module, "resolve_sft_num_rollout", Mock(return_value=None))
    monkeypatch.setattr(module, "create_dcs_deployment", Mock(return_value=(None, None)))
    monkeypatch.setattr(module.Controller, "_initialize_data_system", Mock())
    monkeypatch.setattr(module.Controller, "register_all_serve", Mock())
    config = SimpleNamespace(
        use_health_check=True,
        use_agentic_rollout=False,
        debug_train_only=False,
        megatron_to_hf_mode="raw",
    )
    controller = module.Controller(config)
    health.start.assert_called_once_with(
        on_unhealthy=controller._on_service_unhealthy, on_fatal=controller._on_service_fatal
    )
    restart = Mock()
    monkeypatch.setattr(controller, "_restart_serve", restart)
    health.start.call_args.kwargs["on_unhealthy"]("actor")
    restart.assert_called_once_with("actor", None)
    done, consumed = controller._restart_done_event, controller._restart_consumed_event
    controller._restart_mode = "global"
    controller._restarting = True
    consumed.clear()
    controller.__init__(config)
    assert controller._restart_done_event is done
    assert controller._restart_consumed_event is consumed
    done.set()
    assert controller._consume_restart_cycle() == ("global", None)
    assert not done.is_set()
    assert consumed.is_set()
    assert not controller._restarting
