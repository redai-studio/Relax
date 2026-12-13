# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise production control flow without a Ray cluster or GPU workers."""

import ast
import asyncio
import logging
import os
import threading
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from ray.exceptions import RayActorError, RayTaskError, TaskCancelledError, WorkerCrashedError
from ray.serve.exceptions import ReplicaUnavailableError, RequestCancelledError
from torch.distributed import DistBackendError, DistNetworkError
from torch.distributed.checkpoint.api import CheckpointException

from relax.components.background_loop import BackgroundLoopRunner
from relax.components.recovery import InferenceRecoveryState, RecoveryGate
from relax.core.controller import Controller


ROOT = Path(__file__).resolve().parents[3]


def load_methods(path, class_name, names, namespace):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    for method in methods:
        method.decorator_list = []
    module = ast.Module(body=methods, type_ignores=[])
    exec(compile(module, str(ROOT / path), "exec"), namespace)
    return type(class_name, (), {name: namespace[name] for name in names})


def actor_fixture(monkeypatch, health=True, fail=True):
    from relax.components.actor import Actor

    error = ValueError("training failed")
    cls = Actor.func_or_class.__mro__[1]
    monkeypatch.setattr("relax.utils.tq.lifecycle.detach_tq_client", Mock())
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
    actor.healthy = Mock()
    actor.data_system_client = Mock()
    actor._execute_training = Mock(side_effect=error if fail else None, return_value=False)
    return actor, error


@pytest.mark.parametrize("health", [False, True])
def test_actor_failure_propagates_original(monkeypatch, health):
    actor, error = actor_fixture(monkeypatch, health=health)
    with pytest.raises(ValueError) as caught:
        asyncio.run(actor.run())
    assert caught.value is error
    actor.healthy.report_error.remote.assert_not_called()


def test_actor_only_completes_after_all_steps(monkeypatch):
    actor, _ = actor_fixture(monkeypatch, fail=False)
    asyncio.run(actor.run())
    assert actor.step == 2
    assert actor._execute_training.call_count == 2


@pytest.mark.parametrize("health", [False, True])
def test_actor_early_stop_is_not_success_or_health_failure(monkeypatch, health):
    actor, _ = actor_fixture(monkeypatch, health=health, fail=False)
    actor._stop_event.set()
    with pytest.raises(RuntimeError, match="before all training"):
        asyncio.run(actor.run())
    actor.healthy.report_error.remote.assert_not_called()
    actor._execute_training.assert_not_called()


def controller_fixture():
    ctrl = object.__new__(Controller)
    ctrl._health_check_enabled = True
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
    ctrl._terminal_service_error = None
    ctrl._global_restart_count = 0
    ctrl._local_recovery_thread = None
    ctrl._local_recovery_role = None
    ctrl._training_wait_done = threading.Event()
    ctrl._training_wait_done.set()
    ctrl._pending_task_refs_lock = threading.Lock()
    ctrl._pending_task_refs = []
    ctrl.config = SimpleNamespace(debug_train_only=True)
    ctrl._cleanup_s3_model_weights_after_init = Mock()
    ctrl._cancel_pending_tasks = Mock()
    ctrl._report_error_to_metrics_service = Mock()
    return ctrl


@pytest.mark.parametrize("failure", [False, True])
def test_restart_publishes_state_and_signals_on_every_exit(failure):
    ctrl = controller_fixture()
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
@pytest.mark.parametrize(
    "cancel",
    [
        None,
        TaskCancelledError(),
        RequestCancelledError("serve"),
        RayTaskError("run", "cancelled", TaskCancelledError()),
    ],
)
def test_controller_retries_recovery_but_never_reports_failed_recovery_as_success(recovery_fails, cancel):
    ctrl = controller_fixture()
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
            if cancel is not None:
                raise cancel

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


def checkpoint_error():
    failure = OSError(9, "Bad file descriptor")
    cause = CheckpointException("write", {0: (failure, traceback.StackSummary())})
    return RayTaskError("save", "checkpoint write failed", cause).as_instanceof_cause()


@pytest.mark.parametrize(
    "error",
    [
        ValueError("worker failed"),
        TimeoutError("application deadline"),
        RayActorError(actor_init_failed=True),
        RayTaskError("train", "bad collective", DistBackendError("invalid argument")),
        RayTaskError("save", "store unavailable", DistNetworkError("store disconnected")),
        RuntimeError("CUDA error"),
        RequestCancelledError("outside-recovery"),
        checkpoint_error(),
    ],
)
def test_controller_unhandled_service_failure_propagates(error):
    ctrl = controller_fixture()
    ctrl.restart_serve = Mock()
    ctrl.serve_dict = {"actor": SimpleNamespace(run=AsyncMock(side_effect=error), role="actor")}
    with pytest.raises(type(error)) as caught:
        ctrl.training_loop()
    assert caught.value is error
    ctrl.restart_serve.assert_not_called()
    ctrl._report_error_to_metrics_service.assert_called_once_with(error)


@pytest.mark.parametrize("restart_fails", [False, True])
def test_checkpoint_failure_wins_over_inflight_restart(restart_fails):
    ctrl = controller_fixture()
    error = checkpoint_error()
    ctrl._restart_serve = Mock(side_effect=RuntimeError("rebuild failed") if restart_fails else None)

    async def save():
        ctrl._on_service_unhealthy("rollout")
        raise error

    ctrl.serve_dict = {"actor": SimpleNamespace(run=AsyncMock(side_effect=save), role="actor")}
    with pytest.raises(type(error)) as caught:
        ctrl.training_loop()
    assert caught.value is error
    assert ctrl._restart_consumed_event.is_set() and not ctrl._restarting
    ctrl._restart_serve.assert_called_once_with("rollout", None)
    ctrl.serve_dict["actor"].run.assert_awaited_once()
    ctrl._report_error_to_metrics_service.assert_called_once_with(error)


@pytest.mark.parametrize("error", [RayActorError(), RayTaskError("train", "worker lost", WorkerCrashedError())])
def test_lost_worker_restarts_after_waiter_exits(error):
    ctrl = controller_fixture()
    ctrl.serve_dict = {"actor": SimpleNamespace(run=AsyncMock(side_effect=[error, None]), role="actor")}

    def restart(role, worker):
        assert ctrl._training_wait_done.is_set()
        assert ctrl._pending_task_refs

    ctrl._restart_serve = Mock(side_effect=restart)
    ctrl.training_loop()
    ctrl._restart_serve.assert_called_once_with("actor", None)
    assert ctrl.serve_dict["actor"].run.await_count == 2
    ctrl._report_error_to_metrics_service.assert_not_called()


def test_lost_advantages_replica_after_admission_requires_global_restart():
    ctrl = controller_fixture()
    ctrl.config = SimpleNamespace(
        advantage_estimator="grpo", fully_async=True, hybrid=False, debug_train_only=False, debug_rollout_only=False
    )
    ctrl._teacher_manager = None
    ctrl._inference_recovery_timeout = 1
    ctrl._health_manager.increment_restart_count = Mock(return_value=1)
    ctrl._health_manager.mark_healthy = Mock()
    state = ctrl._inference_recovery = InferenceRecoveryState.__ray_metadata__.modified_class(has_actor_fwd=True)

    async def lose_replica():
        assert state.enter("advantages", 0, 0)
        raise ReplicaUnavailableError("advantages")

    service = SimpleNamespace(role="advantages", run=lose_replica, restart=Mock(), _task_ref=None)
    ctrl.serve_dict = {"advantages": service}
    ctrl._run_global_restart = Mock(side_effect=ctrl.serve_dict.clear)

    ctrl.training_loop()

    ctrl._run_global_restart.assert_called_once_with()
    service.restart.assert_not_called()


def test_response_failure_publishes_fault_before_planning_recovery(monkeypatch):
    from relax.utils.fault_events.runtime import FaultEventRuntime
    from relax.utils.health_system import HealthStatus

    ctrl = controller_fixture()
    runtime = ctrl._fault_events = FaultEventRuntime()
    generation, seed = runtime.bind_source()
    status = HealthStatus.__ray_metadata__.modified_class(generation, seed)
    status.mark_healthy("actor")
    ctrl._health_manager.status = SimpleNamespace(
        record_service_failure=SimpleNamespace(remote=status.record_service_failure)
    )
    monkeypatch.setattr("relax.core.controller.ray.get", lambda ref, timeout: ref)
    ctrl.config.advantage_estimator = "grpo"
    ctrl._inference_recovery_timeout = 1
    ctrl.serve_dict = {"actor": SimpleNamespace(run=AsyncMock(side_effect=RayActorError()), role="actor")}

    def increment(role):
        runtime.observe_snapshot(status.get_unhealthy_services(include_faults=True))
        return 1

    ctrl._health_manager.increment_restart_count = increment
    ctrl._run_global_restart = Mock(side_effect=ctrl.serve_dict.clear)
    try:
        ctrl.training_loop()
        ctrl._run_global_restart.assert_called_once_with()
        assert status.get_unhealthy_services() == []
        assert [fault.role for fault in ctrl._fault_recovery.members] == ["actor"]
    finally:
        runtime.close()
        runtime._consumer.join(3)


def test_lost_worker_respects_disabled_health_check():
    ctrl = controller_fixture()
    ctrl._health_check_enabled = False
    ctrl.restart_serve = Mock()
    ctrl.serve_dict = {"actor": SimpleNamespace(run=AsyncMock(side_effect=RayActorError()), role="actor")}
    with pytest.raises(RayActorError):
        ctrl.training_loop()
    ctrl.restart_serve.assert_not_called()


def observe_restart_wait(ctrl, monkeypatch):
    waiting = threading.Event()
    consumed = ctrl._restart_consumed_event
    wait = consumed.wait

    def wait_for_ack():
        waiting.set()
        return wait()

    monkeypatch.setattr(consumed, "wait", wait_for_ack)
    return waiting


def test_next_recovery_waits_until_previous_error_is_consumed(monkeypatch):
    ctrl = controller_fixture()
    error = ValueError("first recovery failed")
    ctrl._restart_serve = Mock(side_effect=error)
    ctrl.restart_serve("actor")
    waiting = observe_restart_wait(ctrl, monkeypatch)
    next_cycle = threading.Thread(target=ctrl.restart_serve, args=("another role",))
    next_cycle.start()
    try:
        assert waiting.wait(2)
        assert ctrl._restart_error is error
        ctrl._restart_serve = Mock()
    finally:
        mode, failure = ctrl._consume_restart_cycle()
        next_cycle.join(2)
    assert mode == "global" and failure is error
    assert not next_cycle.is_alive()
    ctrl._restart_serve.assert_called_once_with("another role", None)
    assert ctrl._restart_error is None


def test_health_reports_without_shared_gate_wait_for_ack_but_responses_do_not(monkeypatch):
    ctrl = controller_fixture()
    ctrl._restart_serve = Mock()
    ctrl._on_service_unhealthy("sft")
    ctrl._restart_mode = "local"
    ctrl.restart_serve("sft", source="response", expected_state=None)
    ctrl._restart_serve.assert_called_once_with("sft", None)

    waiting = observe_restart_wait(ctrl, monkeypatch)
    checker = threading.Thread(target=ctrl._on_service_unhealthy, args=("actor",))
    checker.start()
    try:
        assert waiting.wait(2)
        ctrl._restart_serve.assert_called_once_with("sft", None)
    finally:
        ctrl._consume_restart_cycle()
        checker.join(2)
    assert not checker.is_alive()
    assert ctrl._restart_serve.call_count == 2
    ctrl._restart_serve.assert_called_with("actor", None)


def test_successful_recovery_allows_later_independent_recovery():
    ctrl = controller_fixture()
    ctrl._restart_serve = Mock()
    calls = []

    async def service_run():
        calls.append(1)
        if len(calls) in (1, 3):
            ctrl.restart_serve("actor")
            raise TaskCancelledError()

    ctrl.serve_dict = {"actor": SimpleNamespace(run=service_run, role="actor")}
    ctrl.training_loop()
    ctrl.training_loop()
    assert ctrl._restart_serve.call_count == 2
    assert len(calls) == 4


def test_reinitialization_preserves_recovery_synchronization():
    tree = ast.parse((ROOT / "relax/core/controller.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Controller")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    blocks = [
        n
        for n in init.body
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Constant)
            and c.value
            in {
                "_restart_done_event",
                "_restart_lock",
                "_restart_consumed_event",
                "_restart_error",
                "_restarting",
                "_restart_mode",
            }
            for c in ast.walk(n.test)
        )
    ]
    code = compile(ast.Module(body=blocks, type_ignores=[]), "controller.py", "exec")
    ctrl = SimpleNamespace()
    scope = {"self": ctrl, "threading": threading}
    exec(code, scope)
    event, lock = ctrl._restart_done_event, ctrl._restart_lock
    ctrl._restarting = True
    error = RuntimeError("saved error")
    ctrl._restart_error = error
    exec(code, scope)
    assert ctrl._restart_done_event is event
    assert ctrl._restart_lock is lock
    assert ctrl._restarting
    assert ctrl._restart_error is error


@pytest.mark.parametrize("fails,expected", [(False, 0), (True, 1)])
def test_entrypoint_exits_nonzero_for_training_failure(fails, expected):
    tree = ast.parse((ROOT / "relax/entrypoints/train.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    start = next(
        i
        for i, n in enumerate(main.body)
        if isinstance(n, ast.Try)
        and any(isinstance(c, ast.Attribute) and c.attr == "training_loop" for c in ast.walk(n))
    )
    code = compile(ast.Module(body=main.body[start:], type_ignores=[]), "train.py", "exec")

    def shutdown(*, exit_code):
        raise SystemExit(exit_code)

    class Controller:
        def __init__(self, *args):
            pass

        def training_loop(self):
            if fails:
                raise ValueError("failed")

    scope = {
        "Controller": Controller,
        "configure_training_replay": Mock(),
        "os": SimpleNamespace(path=os.path, environ={}),
        "cur_file_dir": str(ROOT),
        "yaml": SimpleNamespace(safe_load=lambda file: {}),
        "args": SimpleNamespace(fault_events_enabled=False, use_health_check=False, fault_events_port=0),
        "post_process_env": lambda args, env: env,
        "ray": SimpleNamespace(is_initialized=lambda: True),
        "init_tracking": Mock(),
        "maybe_pin_baseline_to_stable": Mock(),
        "logger": logging.getLogger(__name__),
        "_graceful_shutdown": shutdown,
        "_fault_runtime": None,
        "_run_recorder": Mock(),
    }
    with pytest.raises(SystemExit) as caught:
        exec(code, scope)
    assert caught.value.code == expected


@pytest.mark.parametrize("native_ref", [False, True])
def test_cancel_uses_the_matching_ray_api(native_ref):
    ray = SimpleNamespace(cancel=Mock(), ObjectRef=type("ObjectRef", (), {}))
    cls = load_methods(
        "relax/core/controller.py",
        "Controller",
        {"_cancel_pending_tasks"},
        {"ray": ray, "logger": logging.getLogger(__name__)},
    )
    ctrl = cls()
    ref = ray.ObjectRef() if native_ref else SimpleNamespace(cancel=Mock())
    ctrl._pending_task_refs = [ref]
    ctrl._pending_task_refs_lock = threading.Lock()
    ctrl._cancel_pending_tasks()
    assert ctrl._pending_task_refs == []
    if native_ref:
        ray.cancel.assert_called_once_with(ref, force=False)
    else:
        ref.cancel.assert_called_once_with()
        ray.cancel.assert_not_called()


def test_failed_recovery_cancels_a_pending_serve_response_and_unblocks_training():
    ctrl = controller_fixture()
    cls = load_methods(
        "relax/core/controller.py",
        "Controller",
        {"_cancel_pending_tasks"},
        {"logger": logging.getLogger(__name__), "ray": SimpleNamespace(ObjectRef=type("ObjectRef", (), {}))},
    )
    ctrl._cancel_pending_tasks = cls._cancel_pending_tasks.__get__(ctrl)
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
def test_early_recovery_failure_signals_and_cancels(failure):
    ctrl = controller_fixture()
    ns = dict(
        threading=threading,
        logger=logging.getLogger(__name__),
        resolve_sft_algo_key=lambda config: "sft",
        ALGOS={"sft": {"actor": object}},
        register_extra_roles=lambda config, algo: None,
    )
    cls = load_methods("relax/core/controller.py", "Controller", {"_restart_serve"}, ns)
    ctrl._restart_serve = cls._restart_serve.__get__(ctrl)
    ctrl._health_manager.increment_restart_count = Mock(side_effect=ValueError("counter failed"))
    ctrl.restart_serve("missing" if failure == "unknown_role" else "actor")
    assert ctrl._restart_done_event.is_set()
    assert ctrl._restart_error is not None
    assert ctrl._health_manager._checker._stop_event.is_set()
    ctrl._cancel_pending_tasks.assert_called_once()


def test_local_recovery_resumes_existing_task_without_restarting_service():
    ctrl = controller_fixture()
    consumed = []

    async def resumed():
        consumed.append(True)

    def restart(role, worker=None):
        ctrl._restart_mode = "local"
        service._task_ref = resumed()

    async def first():
        ctrl.restart_serve("sft")
        raise TaskCancelledError()

    service = SimpleNamespace(run=Mock(side_effect=first), role="sft")
    ctrl._restart_serve = restart
    ctrl.serve_dict = {"sft": service}
    ctrl.training_loop()
    assert consumed == [True]
    service.run.assert_called_once()


@pytest.mark.parametrize("role,global_restart", [("actor", True), ("rollout", True), ("sft", False)])
def test_recovery_dispatch_signals_only_after_work_finishes(role, global_restart, monkeypatch):
    from relax.core import registry

    monkeypatch.setattr(registry, "resolve_algorithm", lambda config: {role: object})
    ctrl = controller_fixture()
    roles = SimpleNamespace(**{name: name for name in ("actor", "rollout", "actor_fwd", "critic", "reference")})
    ns = dict(
        threading=threading,
        logger=logging.getLogger(__name__),
        resolve_sft_algo_key=lambda config: "sft",
        ALGOS={"sft": {role: object}},
        register_extra_roles=lambda config, algo: None,
        ROLES=roles,
        GENRM_ROLE="genrm",
    )
    cls = load_methods("relax/core/controller.py", "Controller", {"_restart_serve"}, ns)
    ctrl._restart_serve = cls._restart_serve.__get__(ctrl)
    import time

    def unexpected_exit(code):
        raise AssertionError(f"unexpected drain timeout: {code}")

    helper_cls = load_methods(
        "relax/core/controller.py",
        "Controller",
        {"_wait_recovery_exit"},
        {
            "threading": threading,
            "time": time,
            "logger": logging.getLogger(__name__),
            "os": SimpleNamespace(_exit=unexpected_exit),
        },
    )
    ctrl._wait_recovery_exit = helper_cls._wait_recovery_exit.__get__(ctrl)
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
    import transfer_queue

    from tests.cpu.core.controller_test_utils import load_controller_with_stubbed_dependencies

    # Data-system initialization is a cluster boundary in this contract. Older
    # host TQ builds need only these import names; no sampler behavior is faked.
    for name in ("SeqlenBalancedSampler", "StreamingTokenBudgetSampler"):
        if not hasattr(transfer_queue, name):
            monkeypatch.setattr(transfer_queue, name, type(name, (), {}), raising=False)
    module = load_controller_with_stubbed_dependencies("_test_recovery_controller_contract")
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
    health.start.assert_called_once()
    assert health.start.call_args.kwargs["on_fatal"] == controller._on_service_fatal
    old_callback = health.start.call_args.kwargs["on_unhealthy"]
    restart = Mock()
    monkeypatch.setattr(controller, "_restart_serve", restart)
    old_callback("actor")
    restart.assert_called_once_with("actor", None)
    done, consumed = controller._restart_done_event, controller._restart_consumed_event
    controller._restart_mode = "global"
    controller._restarting = True
    consumed.clear()
    controller._global_restart_count += 1
    # The driver joins the checker before this restart can be acknowledged.
    restart.reset_mock()
    checker = threading.Thread(target=old_callback, args=("actor",))
    checker.start()
    checker.join(2)
    try:
        assert not checker.is_alive()
        restart.assert_not_called()
    finally:
        if checker.is_alive():
            consumed.set()
            checker.join(2)
    controller.__init__(config)
    assert controller._restart_done_event is done
    assert controller._restart_consumed_event is consumed
    done.set()
    assert controller._consume_restart_cycle() == ("global", None)
    assert not done.is_set()
    assert consumed.is_set()
    assert not controller._restarting

    # An old checker can return from a pending status RPC after reinitialization.
    restart.reset_mock()
    old_callback("actor")
    restart.assert_not_called()
    health.start.call_args.kwargs["on_unhealthy"]("actor")
    restart.assert_called_once_with("actor", None)
