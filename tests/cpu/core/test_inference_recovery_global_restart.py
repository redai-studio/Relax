# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest


try:
    from relax.core import controller as controller_module

    Controller = controller_module.Controller
except (ImportError, AssertionError) as exc:
    pytest.skip(f"relax.core.controller requires the full runtime environment: {exc}", allow_module_level=True)


def _controller_shell():
    controller = object.__new__(Controller)
    with patch.object(
        controller_module, "require_control_plane_resource", side_effect=RuntimeError("stop before runtime startup")
    ):
        with pytest.raises(RuntimeError, match="stop before runtime startup"):
            controller.__init__(SimpleNamespace(debug_train_only=False), {})
    controller._restart_done_event = threading.Event()
    controller._restart_lock = threading.Lock()
    controller._training_wait_done = threading.Event()
    controller._training_wait_done.set()
    controller._local_recovery_thread = None
    controller._local_recovery_role = None
    controller._inference_recovery = None
    controller._inference_recovery_timeout = 2.0
    controller._restart_consumed_event = threading.Event()
    controller._restart_consumed_event.set()
    controller._restart_error = None
    controller._restart_mode = None
    controller._restarting = False
    controller._pending_task_refs = []
    controller._pending_task_refs_lock = threading.Lock()
    controller._global_restart_count = 0
    controller._max_global_restart = 3
    controller._health_manager = SimpleNamespace(_checker=None)
    return controller


def test_global_restart_count_limit_remains_terminal(monkeypatch):
    controller = _controller_shell()
    controller._global_restart_count = 0
    controller._max_global_restart = 0
    controller._health_manager = SimpleNamespace(_checker=None)
    controller._report_error_to_metrics_service = Mock()
    exit_process = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(controller_module.os, "_exit", exit_process)

    with pytest.raises(SystemExit) as raised:
        controller._run_global_restart()

    assert raised.value.code == 1
    assert controller._global_restart_count == 1
    exit_process.assert_called_once_with(1)
    controller._report_error_to_metrics_service.assert_called_once()


def _patch_restart_entry(monkeypatch, controller):
    monkeypatch.setattr(controller_module, "resolve_sft_algo_key", lambda config: "grpo")
    monkeypatch.setattr(controller_module, "ALGOS", {"grpo": {}})
    monkeypatch.setattr(controller_module, "register_extra_roles", Mock())
    monkeypatch.setattr(
        "relax.core.registry.resolve_algorithm",
        lambda config: {"actor": object(), "rollout": object(), "sft": object()},
    )
    controller._health_manager = SimpleNamespace(increment_restart_count=Mock(return_value=1))


@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["isolated", "unverified"])
def test_global_restart_finishes_teardown_after_genrm_dispose(monkeypatch, cleanup_fails):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    controller.config._relax_elastic_genrm_enabled = True
    controller._autoscaler_apps = []
    controller._metrics_service_enabled = False
    controller._health_manager._checker = None
    controller._health_manager.stop = Mock()
    controller._shutdown_agentic_rollout_services = Mock()
    events = []
    cleanup_error = TimeoutError("GenRM disposal timed out")

    async def dispose(*, force=False):
        events.append(("dispose_genrm", force))
        if cleanup_fails:
            raise cleanup_error

    actor = SimpleNamespace(_stop_heartbeat_thread=Mock())
    genrm = SimpleNamespace(
        _stop_heartbeat_thread=Mock(), handle=SimpleNamespace(dispose_genrm=SimpleNamespace(remote=dispose))
    )
    controller.serve_dict = {controller_module.ROLES.actor: actor, controller_module.GENRM_ROLE: genrm}
    controller._close_data_system = lambda *, restarting: events.append(("close_data", restarting))
    monkeypatch.setattr("relax.distributed.ray.rollout.stop_launched_routers", lambda: 0)
    monkeypatch.setattr(controller_module.serve, "delete", lambda role: events.append(("delete", role)))
    monkeypatch.setattr(controller_module.serve, "shutdown", lambda: events.append(("shutdown", "serve")))
    monkeypatch.setattr(controller_module.serve, "start", Mock())
    monkeypatch.setattr(controller_module.ray, "shutdown", lambda: events.append(("shutdown", "ray")))
    monkeypatch.setattr(controller_module.ray, "init", Mock())
    monkeypatch.setattr(controller_module.time, "sleep", Mock())
    monkeypatch.setattr(controller_module, "recovery_load_path", Mock())
    monkeypatch.setattr(Controller, "__init__", lambda *args, **kwargs: events.append(("rebuild", "controller")))

    controller.restart_serve(controller_module.ROLES.actor)
    mode, error = controller._consume_restart_cycle()

    assert mode == "global"
    ray_shutdown = events.index(("shutdown", "ray"))
    assert events[0] == ("dispose_genrm", True)
    assert ("delete", controller_module.ROLES.actor) in events[:ray_shutdown]
    assert ("delete", controller_module.GENRM_ROLE) in events[:ray_shutdown]
    assert ("close_data", True) in events[:ray_shutdown]
    assert ("shutdown", "serve") in events[:ray_shutdown]
    if cleanup_fails:
        assert isinstance(error, RuntimeError)
        assert isinstance(error.__cause__, TimeoutError)
        assert str(error.__cause__) == str(cleanup_error)
        assert ("rebuild", "controller") not in events
        controller_module.ray.init.assert_not_called()
    else:
        assert error is None
        assert events[-1] == ("rebuild", "controller")


@pytest.mark.parametrize("role", ["rollout", "actor_fwd"])
def test_unhealthy_inference_without_local_owner_keeps_original_restart(role):
    controller = _controller_shell()
    controller._inference_recovery = object()
    controller._restart_serve = Mock()

    controller._on_service_unhealthy(role)

    controller._restart_serve.assert_called_once_with(role, None)


def test_unhealthy_inference_defers_only_same_live_local_worker():
    controller = _controller_shell()
    controller._inference_recovery = object()
    controller._restart_serve = Mock()
    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    controller._local_recovery_thread, controller._local_recovery_role = worker, "rollout"
    worker.start()
    try:
        controller._on_service_unhealthy("rollout")
        controller._restart_serve.assert_not_called()
        controller._on_service_unhealthy("actor")
        controller._restart_serve.assert_called_once_with("actor", worker)
        controller._consume_restart_cycle()
        controller._restart_serve.reset_mock()
        controller.restart_serve("rollout", expected_state=controller._inference_recovery)
        controller._restart_serve.assert_called_once_with("rollout", worker)
    finally:
        release.set()
        worker.join(timeout=2)
    controller._consume_restart_cycle()
    controller._restart_serve.reset_mock()
    controller._on_service_unhealthy("rollout")
    controller._restart_serve.assert_called_once_with("rollout", worker)


def test_restart_requests_claim_only_one_cycle(monkeypatch):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    entered, release = threading.Event(), threading.Event()

    def restart_once(role, worker):
        entered.set()
        assert release.wait(2)
        controller._restart_done_event.set()

    controller._inference_recovery = object()
    controller._restart_serve = Mock(side_effect=restart_once)
    first = threading.Thread(target=controller.restart_serve, args=("actor",))
    first.start()
    try:
        assert entered.wait(2)
        controller.restart_serve("rollout", expected_state=controller._inference_recovery)
        controller._restart_serve.assert_called_once_with("actor", None)
        assert not controller._restart_done_event.is_set()
    finally:
        release.set()
        first.join(timeout=2)
    assert not first.is_alive()
    assert controller._restart_done_event.is_set()


def test_restart_rejects_previous_recovery_state(monkeypatch):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    controller._inference_recovery = object()
    controller._restart_serve = Mock()

    controller.restart_serve("rollout", expected_state=object())

    controller._restart_serve.assert_not_called()
    assert not controller._restarting
    assert controller._restart_consumed_event.is_set()


def test_global_takeover_waits_for_actual_worker_exit(monkeypatch):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    release, joining, exited = threading.Event(), threading.Event(), threading.Event()

    def old_work():
        assert release.wait(2)
        exited.set()

    worker = threading.Thread(target=old_work)
    actual_join = worker.join

    def observe_join(*args, **kwargs):
        joining.set()
        return actual_join(*args, **kwargs)

    monkeypatch.setattr(worker, "join", observe_join)
    controller._local_recovery_thread, controller._local_recovery_role = worker, "rollout"

    def teardown():
        assert exited.is_set() and not worker.is_alive()

    controller._run_global_restart = Mock(side_effect=teardown)
    worker.start()
    restart = threading.Thread(target=controller.restart_serve, args=("actor",))
    restart.start()
    try:
        assert joining.wait(2)
        controller._run_global_restart.assert_not_called()
    finally:
        release.set()
        actual_join(timeout=2)
        restart.join(timeout=2)
    assert not restart.is_alive()
    assert controller._restart_error is None
    controller._run_global_restart.assert_called_once_with()


def test_global_takeover_timeout_terminates_before_reinitialization(monkeypatch):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    controller._inference_recovery_timeout = 0.01
    release = threading.Event()
    worker = threading.Thread(target=release.wait)
    controller._local_recovery_thread = worker
    controller._run_global_restart = Mock()
    exit_process = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(controller_module.os, "_exit", exit_process)
    worker.start()
    try:
        controller.restart_serve("actor")
        exit_process.assert_called_once_with(1)
        controller._run_global_restart.assert_not_called()
    finally:
        release.set()
        worker.join(timeout=2)


def test_global_handoff_waits_for_main_service_wait_to_return():
    controller = _controller_shell()
    controller._training_wait_done.clear()
    cancelled, continued = threading.Event(), threading.Event()
    controller._cancel_pending_tasks = Mock(side_effect=cancelled.set)

    def handoff():
        controller._wait_recovery_exit(None)
        continued.set()

    restart = threading.Thread(target=handoff)
    restart.start()
    try:
        assert cancelled.wait(2)
        assert not continued.is_set()
    finally:
        controller._training_wait_done.set()
        restart.join(timeout=2)
    assert not restart.is_alive()
    assert continued.is_set()


def test_original_in_place_restart_keeps_other_service_responses(monkeypatch):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    controller._health_manager.mark_healthy = Mock()
    service = SimpleNamespace(restart=Mock())
    controller.serve_dict = {"sft": service}
    response = Mock()
    controller._pending_task_refs = [response]
    controller._training_wait_done.clear()

    controller.restart_serve("sft")

    service.restart.assert_called_once_with(fault_observer=None)
    response.cancel.assert_not_called()
    assert controller._pending_task_refs == [response]
    assert controller._restart_mode == "local"
    assert controller._restart_done_event.is_set()


@pytest.mark.asyncio
async def test_supervisor_failure_requests_global_outside_async_loop():
    controller = _controller_shell()
    controller._inference_recovery = object()
    controller._recover_inference = Mock(side_effect=RuntimeError("cannot rebuild"))
    controller.restart_serve = Mock()

    async def failed_response():
        raise ValueError("inference failed")

    with pytest.raises(controller_module.GlobalRestartRequired) as raised:
        await controller._supervise_inference("rollout", failed_response(), asyncio.Lock())

    assert raised.value.role == "rollout"
    assert raised.value.state is controller._inference_recovery
    assert isinstance(raised.value.__cause__, RuntimeError)
    controller.restart_serve.assert_not_called()
    assert controller._local_recovery_thread is None


@pytest.mark.parametrize("failure", ["dataset_mismatch", "judge_failure"])
def test_training_loop_preserves_terminal_inference_errors(failure):
    from ray.exceptions import RayTaskError

    from relax.engine.rewards.async_eval import EvalJudgeError
    from relax.engine.rollout.base_types import DatasetStateMismatchError

    controller = _controller_shell()
    controller.config = SimpleNamespace(
        fully_async=True, hybrid=False, debug_train_only=False, debug_rollout_only=False
    )
    controller._inference_recovery = object()
    controller._teacher_manager = None
    controller._cleanup_s3_model_weights_after_init = Mock()
    controller._report_error_to_metrics_service = Mock()
    controller.restart_serve = Mock(side_effect=AssertionError("unexpected restart"))

    if failure == "dataset_mismatch":
        error = DatasetStateMismatchError("saved cursor has a different dataset")
        rollout_error = RayTaskError("load", str(error), error).as_instanceof_cause()
    else:
        error = EvalJudgeError("rollout 3: scoring failed")
        rollout_error = RuntimeError("inference failed")
    controller.serve_dict = {"rollout": SimpleNamespace(role="rollout", run=AsyncMock(side_effect=rollout_error))}
    controller._recover_inference = Mock(side_effect=error)

    with pytest.raises(type(error), match=str(error)):
        controller.training_loop()

    assert controller._recover_inference.call_count == (1 if failure == "judge_failure" else 0)
    controller.restart_serve.assert_not_called()


@pytest.mark.parametrize("actor_already_failed", [False, True])
def test_health_callback_cannot_overwrite_terminal_eval_outcome(monkeypatch, actor_already_failed):
    from relax.engine.rewards.async_eval import EvalJudgeError

    controller = _controller_shell()
    controller.config = SimpleNamespace(debug_train_only=True)
    controller._inference_recovery = object()
    controller._cleanup_s3_model_weights_after_init = Mock()
    controller._report_error_to_metrics_service = Mock()
    controller.serve_dict = {
        "rollout": SimpleNamespace(role="rollout", run=AsyncMock(side_effect=RuntimeError("generation failed")))
    }
    controller._restart_serve = Mock(side_effect=lambda role, worker: controller.serve_dict.clear())
    scoring_error = EvalJudgeError("rollout 1: scoring failed")

    def recover(role, state):
        if actor_already_failed:
            controller._on_service_unhealthy("actor")
        raise scoring_error

    def service_wait(coro):
        try:
            return asyncio.run(coro)
        except EvalJudgeError:
            # The original generation still has an outstanding unhealthy report.
            controller._on_service_unhealthy("rollout")
            raise

    controller._recover_inference = recover
    monkeypatch.setattr(controller_module, "run", service_wait)
    if actor_already_failed:
        controller.training_loop()
        assert [call.args[0] for call in controller._restart_serve.call_args_list] == ["actor"]
    else:
        with pytest.raises(EvalJudgeError) as caught:
            controller.training_loop()
        assert caught.value is scoring_error
        controller._restart_serve.assert_not_called()


@pytest.mark.parametrize("reported_role", ["rollout", "actor"])
def test_pending_health_callback_observes_current_recovery_owner(monkeypatch, reported_role):
    from relax.engine.rollout.base_types import EvalJudgeError

    controller = _controller_shell()
    controller.config = SimpleNamespace(debug_train_only=True, fully_async=False)
    controller._inference_recovery = object()
    controller._cleanup_s3_model_weights_after_init = Mock()
    controller._report_error_to_metrics_service = Mock()
    controller._restart_serve = Mock(side_effect=lambda role, worker: controller.serve_dict.clear())
    monkeypatch.setattr(controller_module, "run", asyncio.run)
    scoring_error = EvalJudgeError("rollout 1: scoring failed")

    # Queue the health callback before the training loop starts its recovery worker.
    with patch.object(controller, "restart_serve") as pending_claim:
        controller._on_service_unhealthy(reported_role)
    pending_claim.assert_called_once()
    claim = pending_claim.call_args

    async def old_eval(*, recovering):
        if reported_role == "rollout":
            # Same-role health reports defer to the local worker even before the judge fails.
            controller.restart_serve(*claim.args, **claim.kwargs)
        raise scoring_error

    controller.serve_dict = {
        "actor": SimpleNamespace(run=lambda: None, get_step=AsyncMock(return_value=0)),
        "rollout": SimpleNamespace(
            role="rollout",
            run=AsyncMock(side_effect=RuntimeError("generation failed")),
            handle=SimpleNamespace(drain_eval_judges=SimpleNamespace(remote=old_eval)),
        ),
    }

    def recover(role, state):
        try:
            return asyncio.run(
                controller._prepare_inference_recovery(
                    role, state, time.monotonic() + controller._inference_recovery_timeout
                )
            )
        except EvalJudgeError:
            if reported_role == "actor":
                # A different role attempts takeover after the drain observed the scoring failure.
                controller.restart_serve(*claim.args, **claim.kwargs)
            raise

    controller._recover_inference = recover
    with pytest.raises(EvalJudgeError) as caught:
        controller.training_loop()
    assert caught.value is scoring_error
    controller._restart_serve.assert_not_called()


def test_training_loop_requests_global_after_service_wait_returns(monkeypatch):
    controller = _controller_shell()
    state = controller._inference_recovery = object()
    stages = []

    def service_wait(coroutine):
        coroutine.close()
        stages.append("wait")
        if len(stages) == 1:
            raise controller_module.GlobalRestartRequired("rollout", state)

    def restart(role, *, expected_state):
        assert controller._training_wait_done.is_set()
        assert expected_state is state
        stages.append("global")
        controller._restarting = True
        controller._restart_mode = "global"
        controller._restart_done_event.set()

    monkeypatch.setattr(controller_module, "run", service_wait)
    controller.restart_serve = Mock(side_effect=restart)

    controller.training_loop()

    assert stages == ["wait", "global", "wait"]
    assert not controller._restarting
    assert controller._restart_consumed_event.is_set()


@pytest.mark.parametrize(
    "rollout_step,advance_tail,needs_global", [(3, True, False), (4, False, True), (4, True, True), (5, False, True)]
)
def test_forward_recovery_falls_back_before_clearing_a_final_rollout(
    monkeypatch, rollout_step, advance_tail, needs_global
):
    from relax.utils.tq import recovery_storage

    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    monkeypatch.setattr("relax.core.registry.resolve_algorithm", lambda config: {"actor_fwd": object()})
    controller.config = SimpleNamespace(
        num_rollout=5, fully_async=True, hybrid=False, debug_train_only=False, debug_rollout_only=False
    )
    controller._teacher_manager = None
    controller._cleanup_s3_model_weights_after_init = Mock()
    controller._report_error_to_metrics_service = Mock()
    monkeypatch.setattr(controller_module, "set_managed_opd_teacher_on_actor_service", AsyncMock())
    monkeypatch.setattr(controller_module, "_needs_rollout_manager_setup", lambda services: False)
    monkeypatch.setattr(controller_module.ray, "get", lambda result, **kwargs: result)
    state = controller._inference_recovery = SimpleNamespace(
        request_recovery=SimpleNamespace(remote=Mock(return_value=1)),
        snapshot=SimpleNamespace(
            remote=Mock(
                return_value=dict(paused=True, unsafe=False, sync=False, failures={"actor_fwd": "error"}, active={})
            )
        ),
        begin_sync=SimpleNamespace(remote=Mock(return_value=True)),
        end_sync=SimpleNamespace(remote=Mock()),
    )
    client = SimpleNamespace(
        async_get_partition_list=AsyncMock(return_value=["train_2"]),
        _get_partition_meta=AsyncMock(return_value=SimpleNamespace(global_indexes=[1, 2])),
    )
    monkeypatch.setattr(controller_module.tq, "get_client", lambda: client)
    monkeypatch.setattr(recovery_storage, "require_strict_clear_contract", Mock())
    clear = AsyncMock()
    monkeypatch.setattr(recovery_storage, "strict_clear_partition", clear)
    discard, reset = AsyncMock(), AsyncMock()

    async def completed():
        return None

    async def failed():
        raise ValueError("explicit forward error")

    def service(role):
        return SimpleNamespace(role=role, run=lambda: asyncio.create_task(completed()), set_step=AsyncMock())

    actor, rollout, forward = [service(role) for role in ("actor", "rollout", "actor_fwd")]
    actor.get_step = AsyncMock(return_value=2)
    # Current Service wrappers await the actual deployment response.
    actor.update_weights_fully_async = AsyncMock()
    forward.recv_weight_fully_async = AsyncMock()
    rollout.step = rollout_step

    async def observe_rollout_step():
        observed = rollout.step
        # The old post-generate tail can finish after the step snapshot, even
        # though admission is paused and no generation operation remains active.
        if advance_tail:
            rollout.step += 1
        return observed

    rollout.get_step = observe_rollout_step

    async def discard_window():
        await discard()
        await reset()

    rollout.handle = SimpleNamespace(
        discard_recovery_window=SimpleNamespace(remote=discard_window),
        drain_eval_judges=SimpleNamespace(remote=AsyncMock()),
    )
    drained = Future()
    drained.set_result(None)
    rollout.get_rollout_manager = AsyncMock(
        return_value=SimpleNamespace(
            reset_data_window=SimpleNamespace(remote=reset),
            drain_eval_judges=SimpleNamespace(remote=lambda: SimpleNamespace(future=lambda: drained)),
        )
    )
    forward.run = lambda: asyncio.create_task(failed())
    forward.rebuild_for_recovery = Mock()
    controller.serve_dict = {service.role: service for service in (actor, rollout, forward)}
    # This case isolates preparation from replacement weight transport, as before.
    synchronize = AsyncMock(return_value=1)
    monkeypatch.setattr(Controller, "_synchronize_inference_recovery", synchronize)
    controller._activate_inference_recovery = AsyncMock(side_effect=lambda *args: asyncio.create_task(completed()))

    def global_restart():
        raise RuntimeError("test reached original global restart")

    controller._run_global_restart = Mock(side_effect=global_restart)
    if needs_global:
        with pytest.raises(RuntimeError, match="test reached original global restart"):
            controller.training_loop()
        controller._run_global_restart.assert_called_once_with()
        clear.assert_not_awaited()
        discard.assert_not_awaited()
        reset.assert_not_awaited()
        forward.rebuild_for_recovery.assert_not_called()
        synchronize.assert_not_awaited()
        controller._activate_inference_recovery.assert_not_awaited()
    else:
        controller.training_loop()
        controller._run_global_restart.assert_not_called()
        clear.assert_awaited_once_with(client, "train_2", [1, 2])
        discard.assert_awaited_once_with()
        reset.assert_awaited_once_with()
        forward.rebuild_for_recovery.assert_called_once()
        assert controller._activate_inference_recovery.await_args.args == ("actor_fwd", state)
        assert synchronize.await_args.args == ("actor_fwd", state, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "consumer,consumer_step,actor_step,fully_async,needs_global",
    [
        ("advantages", 5, 4, True, True),
        ("actor_fwd", 5, 4, True, True),
        ("advantages", 4, 4, True, False),
        (None, None, 5, True, True),
        (None, None, 5, False, False),
    ],
)
async def test_rollout_recovery_checks_final_partition_consumers_before_clear(
    monkeypatch, consumer, consumer_step, actor_step, fully_async, needs_global
):
    from relax.utils.tq import recovery_storage

    controller = _controller_shell()
    state = controller._inference_recovery = object()
    controller.config = SimpleNamespace(num_rollout=5, fully_async=fully_async, disable_eval_async_judge=True)
    discard = AsyncMock()
    controller.serve_dict = {
        "actor": SimpleNamespace(get_step=AsyncMock(return_value=actor_step)),
        "rollout": SimpleNamespace(
            handle=SimpleNamespace(
                discard_recovery_window=SimpleNamespace(remote=discard),
                drain_eval_judges=SimpleNamespace(remote=AsyncMock()),
            )
        ),
    }
    if consumer:
        controller.serve_dict[consumer] = SimpleNamespace(get_step=AsyncMock(return_value=consumer_step))
    client = object()
    clear = AsyncMock()
    monkeypatch.setattr(controller_module.tq, "get_client", lambda: client)
    monkeypatch.setattr(recovery_storage, "clear_pending_training_partitions", clear)

    deadline = time.monotonic() + controller._inference_recovery_timeout
    prepare = controller._prepare_inference_recovery("rollout", state, deadline)
    if needs_global:
        with pytest.raises(RuntimeError, match="require global restart"):
            await prepare
        clear.assert_not_awaited()
        discard.assert_not_awaited()
    else:
        assert await prepare == actor_step
        clear.assert_awaited_once_with(client, actor_step)
        discard.assert_awaited_once_with()


@pytest.mark.parametrize("judge_failed", [False, True])
def test_rollout_snapshot_and_eval_drain_share_one_recovery_deadline(monkeypatch, judge_failed):
    from relax.engine.rewards.async_eval import EvalJudgeError
    from relax.utils.tq import recovery_storage

    controller = _controller_shell()
    controller.config = SimpleNamespace(fully_async=False)
    controller._inference_recovery_timeout = 10.0
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(controller_module, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(controller_module.ray, "get", lambda result, **kwargs: result)
    monkeypatch.setattr(controller_module.tq, "get_client", Mock())
    clear = AsyncMock(side_effect=AssertionError("cleared training partitions after the recovery deadline"))
    monkeypatch.setattr(recovery_storage, "clear_pending_training_partitions", clear)

    def snapshot():
        clock.return_value += 6.0
        return dict(unsafe=False, sync=False, failures={"rollout"}, active={})

    async def finish_eval(*, recovering=True):
        clock.return_value += 6.0
        if judge_failed:
            raise EvalJudgeError("scoring failed before the controller resumed")

    state = controller._inference_recovery = Mock()
    state.snapshot.remote.side_effect = snapshot
    rollout = Mock()
    rollout.handle.drain_eval_judges.remote = AsyncMock(side_effect=finish_eval)
    controller.serve_dict = {"actor": SimpleNamespace(get_step=AsyncMock(return_value=2)), "rollout": rollout}

    with pytest.raises(EvalJudgeError if judge_failed else TimeoutError):
        controller._recover_inference("rollout", state)
    rollout.handle.drain_eval_judges.remote.assert_awaited_once()
    clear.assert_not_awaited()
    rollout.handle.discard_recovery_window.remote.assert_not_called()
    rollout.rebuild_for_recovery.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "scoring_error", "global_takeover", "timeout"])
async def test_rollout_recovery_settles_old_evaluation_before_clearing(monkeypatch, outcome):
    from relax.components.rollout import Rollout
    from relax.distributed.ray.rollout import RolloutManager
    from relax.engine.rewards.async_eval import EvalJudgeError
    from relax.utils.tq import recovery_storage

    controller = _controller_shell()
    controller.config = SimpleNamespace(num_rollout=3, fully_async=True)
    state = controller._inference_recovery = object()
    manager = object.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args = SimpleNamespace(inference_recovery=True)
    manager._eval_judge_tasks = set()
    manager._eval_judge_errors = []
    manager._eval_judge_init_lock = asyncio.Lock()
    score = asyncio.get_running_loop().create_future()
    manager._eval_judge = SimpleNamespace(score=SimpleNamespace(remote=Mock(return_value=score)))
    manager._record_eval_result = Mock()
    result = SimpleNamespace(metrics={})
    generation, submitted = asyncio.Event(), asyncio.Event()

    async def submit_scoring():
        await manager.submit_eval_result(1, result, [object()])
        submitted.set()

    async def finish_generation():
        await generation.wait()
        if outcome == "scoring_error":
            # This evaluation failed during generation while an older judge was still running.
            raise RuntimeError("generation failed")
        await submit_scoring()

    if outcome == "scoring_error":
        await submit_scoring()
    generation_task = asyncio.create_task(finish_generation())
    component = SimpleNamespace(
        _eval_handlers={generation_task: generation_task},
        _eval_error=None,
        rollout_manager=SimpleNamespace(drain_eval_judges=SimpleNamespace(remote=manager.drain_eval_judges)),
    )
    draining = asyncio.Event()

    async def drain(*, recovering):
        draining.set()
        await Rollout.func_or_class.drain_eval_judges(component, recovering=recovering)

    discard = AsyncMock()
    controller.serve_dict = {
        "actor": SimpleNamespace(get_step=AsyncMock(return_value=2)),
        "rollout": SimpleNamespace(
            handle=SimpleNamespace(
                drain_eval_judges=SimpleNamespace(remote=drain),
                discard_recovery_window=SimpleNamespace(remote=discard),
            )
        ),
    }
    monkeypatch.setattr(controller_module.tq, "get_client", Mock())
    clear = AsyncMock()
    monkeypatch.setattr(recovery_storage, "clear_pending_training_partitions", clear)

    if outcome == "timeout":
        controller._inference_recovery_timeout = 0.1
    deadline = time.monotonic() + controller._inference_recovery_timeout
    prepare = asyncio.create_task(controller._prepare_inference_recovery("rollout", state, deadline))
    try:
        await asyncio.wait_for(draining.wait(), timeout=2)
        clear.assert_not_awaited()
        generation.set()
        await asyncio.wait_for(submitted.wait(), timeout=2)
        clear.assert_not_awaited()
        if outcome == "scoring_error":
            score.set_exception(ValueError("scorer unavailable"))
            with pytest.raises(EvalJudgeError, match="rollout 1: scorer unavailable"):
                await asyncio.wait_for(prepare, timeout=2)
            clear.assert_not_awaited()
            discard.assert_not_awaited()
        elif outcome == "timeout":
            # Distinguish the Controller's deadline from the test watchdog.
            done, _ = await asyncio.wait({prepare}, timeout=2)
            assert prepare in done, "unfinished judge did not exhaust the local recovery budget"
            with pytest.raises(TimeoutError):
                await prepare
            clear.assert_not_awaited()
            discard.assert_not_awaited()
        elif outcome == "global_takeover":
            controller._restarting = True
            with pytest.raises(RuntimeError, match="Global restart has taken over"):
                await asyncio.wait_for(prepare, timeout=3)
            clear.assert_not_awaited()
            discard.assert_not_awaited()
        else:
            score.set_result(result)
            assert await asyncio.wait_for(prepare, timeout=2) == 2
            manager._record_eval_result.assert_called_once_with(1, result)
            clear.assert_awaited_once()
            discard.assert_awaited_once()
    finally:
        generation.set()
        if not score.done():
            score.cancel()
        await asyncio.gather(generation_task, prepare, return_exceptions=True)


@pytest.mark.parametrize(
    "component_recovery,takeover",
    [
        (False, None),
        (False, "during_lookup"),
        (False, "after_registration"),
        (True, None),
        (True, "after_registration"),
    ],
)
def test_eval_drain_registration_respects_global_takeover(monkeypatch, component_recovery, takeover):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    controller.config = SimpleNamespace(
        fully_async=True,
        hybrid=False,
        debug_train_only=False,
        debug_rollout_only=False,
        disable_eval_async_judge=component_recovery,
    )
    if component_recovery:
        controller._inference_recovery = object()
        if takeover is None:
            controller._inference_recovery_timeout = 0.025
    controller._teacher_manager = None
    controller._cleanup_s3_model_weights_after_init = Mock()
    controller._report_error_to_metrics_service = Mock()
    monkeypatch.setattr(controller_module, "run", asyncio.run)
    monkeypatch.setattr(controller_module, "set_managed_opd_teacher_on_actor_service", AsyncMock())
    monkeypatch.setattr(controller_module, "_needs_rollout_manager_setup", lambda services: False)
    lookup_started, release_lookup, waiting = threading.Event(), threading.Event(), threading.Event()
    past_recovery_budget = threading.Event()

    class DrainFuture(Future):
        def __await__(self):
            if takeover is None:
                asyncio.get_running_loop().call_later(
                    2 * controller._inference_recovery_timeout, past_recovery_budget.set
                )
            return asyncio.wrap_future(self).__await__()

        def add_done_callback(self, callback):
            super().add_done_callback(callback)
            waiting.set()  # wrap_future runs only after the drain was registered.

    drained = DrainFuture()
    submit = Mock(return_value=SimpleNamespace(future=lambda: drained))
    component_drain = Mock(return_value=drained)
    manager = SimpleNamespace(drain_eval_judges=SimpleNamespace(remote=submit))

    async def get_manager():
        lookup_started.set()
        if takeover == "during_lookup":
            assert await asyncio.to_thread(release_lookup.wait, 2)
        return manager

    async def completed():
        return None

    controller.serve_dict = {
        "rollout": SimpleNamespace(
            role="rollout",
            run=lambda: asyncio.create_task(completed()),
            get_rollout_manager=get_manager,
            handle=SimpleNamespace(drain_eval_judges=SimpleNamespace(remote=component_drain)),
        )
    }
    cancel_pending = controller._cancel_pending_tasks

    def cancel():
        cancel_pending()
        release_lookup.set()  # The delayed lookup returns after the cancellation snapshot.

    controller._cancel_pending_tasks = cancel

    def rebuild():
        assert controller._training_wait_done.is_set()
        controller.serve_dict.clear()  # A fresh empty generation completes without a model.

    controller._run_global_restart = Mock(side_effect=rebuild)
    exit_process = Mock(side_effect=SystemExit(1))
    monkeypatch.setattr(controller_module.os, "_exit", exit_process)
    errors = []

    def train():
        try:
            controller.training_loop()
        except BaseException as error:
            errors.append(error)

    training = threading.Thread(target=train)
    restart = threading.Thread(target=controller.restart_serve, args=("actor",))
    training.start()
    try:
        if takeover == "during_lookup":
            assert lookup_started.wait(2)
        else:
            assert waiting.wait(2)
        if takeover is None:
            if component_recovery:
                assert past_recovery_budget.wait(2), "training loop exited before a healthy final drain finished"
            assert not controller._training_wait_done.is_set()
            drained.set_result(None)
        else:
            restart.start()
            restart.join(timeout=3)
            assert not restart.is_alive()
        exit_process.assert_not_called()
        training.join(timeout=3)
        assert not training.is_alive() and not errors
        assert controller._training_wait_done.is_set()
        if takeover is None:
            if component_recovery:
                component_drain.assert_called_once_with()
                submit.assert_not_called()
            else:
                submit.assert_called_once_with()
            controller._run_global_restart.assert_not_called()
        else:
            controller._run_global_restart.assert_called_once_with()
            if takeover == "during_lookup":
                submit.assert_not_called()
            else:
                assert drained.cancelled()
    finally:
        release_lookup.set()
        drained.cancel()
        training.join(timeout=3)
        if restart.ident is not None:
            restart.join(timeout=3)


def test_old_global_owner_does_not_publish_completion_into_next_cycle(monkeypatch):
    controller = _controller_shell()
    _patch_restart_entry(monkeypatch, controller)
    controller._run_global_restart = Mock()

    class AcknowledgeAndBeginNextCycle(threading.Event):
        def __init__(self):
            super().__init__()
            self.publications = 0

        def set(self):
            self.publications += 1
            super().set()
            if self.publications == 1:
                controller._consume_restart_cycle()
                controller._restarting = True
                controller._restart_mode = "global"
                controller._restart_consumed_event.clear()
                self.clear()

    event = controller._restart_done_event = AcknowledgeAndBeginNextCycle()

    controller.restart_serve("actor")

    assert event.publications == 1
    assert not event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("global_takeover,sync_failure", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("role,hybrid", [("actor_fwd", False), ("rollout", False), ("rollout", True)])
async def test_activation_publishes_and_registers_only_current_recovery(
    monkeypatch, global_takeover, sync_failure, role, hybrid
):
    controller = _controller_shell()
    controller.config = SimpleNamespace(fully_async=True, hybrid=hybrid)
    controller._health_manager = SimpleNamespace(mark_healthy=Mock())
    old_response, replacement = object(), object()
    controller._pending_task_refs = [old_response]

    def resume(step):
        if global_takeover:

            def claim_global():
                with controller._restart_lock:
                    controller._restarting = True

            health_thread = threading.Thread(target=claim_global)
            health_thread.start()
            health_thread.join(timeout=2)
            assert not health_thread.is_alive()
        return 1

    state = controller._inference_recovery = SimpleNamespace(
        begin_sync=SimpleNamespace(remote=Mock(return_value=True)),
        end_sync=SimpleNamespace(remote=Mock()),
        resume=SimpleNamespace(remote=Mock(side_effect=resume)),
    )
    failed = SimpleNamespace(
        set_step=AsyncMock(),
        handle=SimpleNamespace(recv_weight_fully_async=SimpleNamespace(remote=AsyncMock())),
        run=Mock(return_value=replacement),
    )
    engines = [SimpleNamespace(_actor_id=SimpleNamespace(hex=Mock(return_value=actor_id))) for actor_id in ("A", "B")]
    rollout_manager = SimpleNamespace(
        get_rollout_engines_and_lock=SimpleNamespace(remote=AsyncMock(return_value=(engines, None, 0, [], [])))
    )
    rollout = SimpleNamespace(
        set_step=AsyncMock(),
        get_rollout_manager=AsyncMock(return_value=rollout_manager),
        handle=SimpleNamespace(resume_data_source=SimpleNamespace(remote=AsyncMock())),
        run=Mock(return_value=replacement),
    )
    controller.serve_dict = {
        "actor": SimpleNamespace(
            handle=SimpleNamespace(
                rebind_rollout_manager=SimpleNamespace(remote=AsyncMock()),
                reset_inference_transport=SimpleNamespace(remote=AsyncMock()),
                update_weights_fully_async=SimpleNamespace(remote=AsyncMock()),
            )
        ),
        "rollout": rollout,
    }
    if not hybrid:
        controller.serve_dict["actor_fwd"] = failed
    failed = controller.serve_dict[role]
    monkeypatch.setattr(controller_module.ray, "get", lambda value: value)

    sender = controller.serve_dict["actor"].handle
    if sync_failure:
        sender.update_weights_fully_async.remote.side_effect = RuntimeError("Replacement weight sync incomplete")
        with pytest.raises(RuntimeError, match="Replacement weight sync incomplete"):
            await controller._synchronize_inference_recovery(role, state, step=3)
        state.end_sync.remote.assert_not_called()
        state.resume.remote.assert_not_called()
        failed.run.assert_not_called()
        return
    assert await controller._synchronize_inference_recovery(role, state, step=3) == 1
    sender.reset_inference_transport.remote.assert_awaited_once_with(role)
    sync_options = {"sync_step": 3}
    if role == "rollout":
        sync_options["expected_rollout_actor_ids"] = ["A", "B"]
    sender.update_weights_fully_async.remote.assert_awaited_once_with(
        rollout_only=role == "rollout", actor_fwd_only=role == "actor_fwd", **sync_options
    )
    if role == "actor_fwd":
        failed.handle.recv_weight_fully_async.remote.assert_awaited_once_with(sync_step=3)
    activation = controller._activate_inference_recovery(role, state)
    if global_takeover:
        with pytest.raises(RuntimeError, match="Global restart has taken over"):
            await activation
        failed.run.assert_not_called()
        controller._health_manager.mark_healthy.assert_not_called()
        assert controller._pending_task_refs == [old_response]
    else:
        assert await activation is replacement
        failed.run.assert_called_once_with()
        controller._health_manager.mark_healthy.assert_called_once_with(role)
        assert controller._pending_task_refs == [old_response, replacement]
    state.resume.remote.assert_called_once_with(3)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "export", "kv"])
async def test_colocate_recovery_owns_inference_memory_lifecycle(monkeypatch, failure):
    events = []
    engines, lock = [object()], object()
    topology = (engines, lock, 1, [1], [0])

    async def stage(name, *args):
        events.append(name)
        if name == failure:
            raise RuntimeError(f"{name} failed")

    async def weights():
        await stage("weights")

    async def kv():
        await stage("kv")

    async def publish():
        await stage("published")

    async def export(*args):
        assert args == (engines, lock, [1], [0])
        await stage("export")

    manager = SimpleNamespace(
        get_rollout_engines_and_lock=SimpleNamespace(remote=AsyncMock(return_value=topology)),
        onload_weights=SimpleNamespace(remote=AsyncMock(side_effect=weights)),
        onload_kv=SimpleNamespace(remote=AsyncMock(side_effect=kv)),
        clear_num_new_engines=SimpleNamespace(remote=AsyncMock(side_effect=publish)),
    )
    actor = SimpleNamespace(
        set_barriers=AsyncMock(),
        handle=SimpleNamespace(
            rebind_rollout_manager=SimpleNamespace(remote=AsyncMock()),
            recovery_update_weights_colocate=SimpleNamespace(remote=AsyncMock(side_effect=export)),
        ),
    )
    rollout = SimpleNamespace(
        set_step=AsyncMock(),
        get_rollout_manager=AsyncMock(return_value=manager),
        handle=SimpleNamespace(resume_data_source=SimpleNamespace(remote=AsyncMock())),
    )
    state = SimpleNamespace(
        begin_sync=SimpleNamespace(remote=Mock(return_value=True)),
        end_sync=SimpleNamespace(remote=Mock()),
        resume=SimpleNamespace(remote=Mock(return_value=1)),
    )
    monkeypatch.setattr(controller_module.ray, "get", lambda value: value)
    controller = _controller_shell()
    controller.config = SimpleNamespace(fully_async=False, hybrid=False)
    controller.serve_dict = {"actor": actor, "rollout": rollout}
    controller._inference_recovery = state
    if failure:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            await controller._synchronize_inference_recovery("rollout", state, 3)
        state.end_sync.remote.assert_not_called()
        state.resume.remote.assert_not_called()
        assert events == (["weights", "export"] if failure == "export" else ["weights", "export", "kv"])
    else:
        assert await controller._synchronize_inference_recovery("rollout", state, 3) == 1
        assert events == ["weights", "export", "kv", "published"]
        state.end_sync.remote.assert_called_once()
        state.resume.remote.assert_called_once_with(3)
