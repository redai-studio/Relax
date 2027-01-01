# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU regressions for startup failure propagation and bounded cleanup."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from relax.core import controller as controller_mod
from relax.core import service as service_mod
from relax.distributed.ray import rollout as ray_rollout
from relax.distributed.replay_manager import (
    ReplayConfig,
    ReplayManager,
    configure_training_replay,
    reference_environment,
)
from relax.distributed.replay_manager.core import ReplayInventory
from relax.distributed.replay_manager.storage import TQReplayStorage
from relax.entrypoints import train as train_mod
from relax.utils.agentic_obs.run_hooks import RunRecorder


ROOT = Path(__file__).resolve().parents[3]
_TRAIN_GLOBAL_STATE = (
    "_ctrl",
    "_shutdown_done",
    "_training_completed",
    "_kernel_cache_heartbeat",
    "_fault_runtime",
    "_run_recorder",
    "_unhandled_exit_code",
)


@pytest.fixture(autouse=True)
def _isolate_train_globals(monkeypatch):
    for attr in _TRAIN_GLOBAL_STATE:
        monkeypatch.setattr(train_mod, attr, getattr(train_mod, attr))


def _train_module(monkeypatch):
    overrides = {
        "configure_training_replay": Mock(),
        "signal": Mock(SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT, Signals=signal.Signals),
        "atexit": Mock(),
        "logger": Mock(),
        "ray": Mock(),
        "serve": Mock(),
        "Controller": Mock(),
        "post_process_env": lambda args, env: env,
        "init_tracking": Mock(),
        "tracing": SimpleNamespace(initialize_run=Mock(), flush=Mock()),
        "maybe_pin_baseline_to_stable": Mock(),
    }
    for attr, value in overrides.items():
        monkeypatch.setattr(train_mod, attr, value)
    return train_mod


def _main_args(**overrides):
    args = SimpleNamespace(
        fault_events_enabled=False,
        use_health_check=False,
        fault_events_port=0,
        rollout_external=False,
        train_backend="megatron",
        advantage_estimator="grpo",
        debug_train_only=False,
        load_debug_rollout_data=None,
        load_forge_rollout_data=None,
        n_samples_per_prompt=1,
        rollout_batch_size=None,
        fully_async=False,
        hybrid=False,
        qkv_format="thd",
        rollout_function_path="relax.engine.rollout.sglang_rollout.generate_rollout",
        custom_generate_function_path=None,
        custom_convert_samples_to_train_data_path=None,
        dump_agentic_obs=None,
        dump_agentic_obs_media=False,
        megatron_to_hf_mode="raw",
    )
    vars(args).update(overrides)
    return args


@pytest.mark.parametrize(
    ("setting", "overrides", "expected_reference"),
    [
        pytest.param(None, {}, True, id="default"),
        pytest.param(None, {"colocate": False, "fully_async": True}, True, id="fully-async"),
        pytest.param(None, {"fully_async": True, "hybrid": True}, True, id="hybrid"),
        pytest.param("1", {}, True, id="explicit-reference"),
        pytest.param("0", {}, False, id="explicit-full"),
        pytest.param(
            None, {"use_rollout_routing_replay": False, "use_routing_replay": True}, False, id="training-only"
        ),
        pytest.param(None, {"rollout_function_path": "relax.agentic.rollout.generate_rollout"}, True, id="agentic"),
        pytest.param(None, {"colocate": False}, False, id="separate"),
        pytest.param(None, {"sglang_pp_size": 2}, False, id="local-rollout-pp"),
        pytest.param(None, {"dynamic_context_parallel": True}, False, id="dynamic-cp"),
        pytest.param(None, {"debug_train_only": True}, False, id="debug-load"),
        pytest.param(None, {"load_forge_rollout_data": "0.pt"}, False, id="forge-load"),
        pytest.param(
            None,
            {"custom_generate_function_path": "examples.deepeyes.rollout.generate"},
            False,
            id="custom-generation",
        ),
    ],
)
def test_train_resolves_r3_delivery_before_ray_workers_start(monkeypatch, setting, overrides, expected_reference):
    monkeypatch.setenv("RELAX_REPLAY_RUN_ID", "")
    if setting is None:
        monkeypatch.setenv("RELAX_REPLAY_REFERENCES", "")
        monkeypatch.delenv("RELAX_REPLAY_REFERENCES")
    else:
        monkeypatch.setenv("RELAX_REPLAY_REFERENCES", setting)
    monkeypatch.delenv("RELAX_REPLAY_RUN_ID", raising=False)
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    manager = ReplayManager(config=ReplayConfig.from_env())
    monkeypatch.setattr("relax.distributed.replay_manager.core.replay_data_manager", manager)
    manager.register_storage(
        lambda: TQReplayStorage(manager.config, inventory=ReplayInventory(manager.config, lambda _: None))
    )
    train_mod = _train_module(monkeypatch)
    monkeypatch.setattr(train_mod, "configure_training_replay", configure_training_replay)
    train_mod.ray.is_initialized.return_value = False

    def post_process_env(args, env):
        env["env_vars"].update(reference_environment())
        return env

    class FakeController:
        def __init__(self, _args, _runtime_env):
            pass

        training_loop = Mock()
        shutdown = Mock()

    monkeypatch.setattr(train_mod, "post_process_env", post_process_env)
    monkeypatch.setattr(train_mod, "Controller", FakeController)
    monkeypatch.setattr(train_mod, "_hard_exit", Mock(side_effect=SystemExit))
    args = _main_args(
        train_backend="megatron",
        colocate=True,
        use_rollout_routing_replay=True,
        fully_async=False,
        hybrid=False,
        polling_mode=True,
    )
    vars(args).update(overrides)
    if args.fully_async and not args.hybrid:
        # Restore the driver's process-wide TQ timeout after this startup.
        monkeypatch.setattr("transfer_queue.controller.TQ_CONTROLLER_GET_METADATA_TIMEOUT", 1)
    with pytest.raises(SystemExit):
        train_mod.main(args)

    env = train_mod.ray.init.call_args.kwargs["runtime_env"]["env_vars"]
    assert manager.uses_references is expected_reference
    if expected_reference:
        assert env["RELAX_REPLAY_RUN_ID"] == manager.store().run
        assert env["RELAX_REPLAY_REFERENCES"] == "1"
    else:
        assert env.get("RELAX_REPLAY_REFERENCES") == setting
        assert "RELAX_REPLAY_RUN_ID" not in env
    train_mod._hard_exit.assert_called_once_with(0)


@pytest.mark.parametrize("fail_at", ["startup", "training", None])
def test_train_cleans_up_startup_and_training(fail_at, monkeypatch):
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    train_mod = _train_module(monkeypatch)
    events = []
    controller = Mock()

    class FakeController:
        def __init__(self, *args):
            train_mod.signal.signal.assert_any_call(signal.SIGTERM, train_mod._graceful_shutdown)
            train_mod.atexit.register.assert_called_once_with(train_mod._graceful_shutdown)
            if fail_at == "startup":
                raise RuntimeError("Gloo connectFullMesh failed")

        shutdown = controller.shutdown
        training_loop = controller.training_loop

    def hard_exit(code):
        events.append(("exit", code))
        raise SystemExit(code)

    monkeypatch.setattr(train_mod, "Controller", FakeController)
    monkeypatch.setattr(train_mod, "_hard_exit", hard_exit)
    if fail_at == "training":
        controller.training_loop.side_effect = RuntimeError("training failed")
    train_mod.serve.shutdown.side_effect = lambda: events.append("serve")
    train_mod.ray.shutdown.side_effect = lambda: events.append("ray")
    with pytest.raises(SystemExit) as exc:
        train_mod.main(_main_args())
    expected = 1 if fail_at else 0
    assert exc.value.code == expected
    assert train_mod._training_completed is (fail_at is None)
    assert events == ["serve", "ray", ("exit", expected)]
    controller.shutdown.assert_called_once()


def test_train_cleans_up_if_tracking_fails_before_controller(monkeypatch):
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    train_mod = _train_module(monkeypatch)
    events = []

    def hard_exit(code):
        events.append(("exit", code))
        raise SystemExit(code)

    train_mod.init_tracking.side_effect = RuntimeError("tracking failed")
    monkeypatch.setattr(train_mod, "_hard_exit", hard_exit)
    train_mod.serve.shutdown.side_effect = lambda: events.append("serve")
    train_mod.ray.shutdown.side_effect = lambda: events.append("ray")
    with pytest.raises(SystemExit) as exc:
        train_mod.main(_main_args())

    assert exc.value.code == 1
    assert events == ["serve", "ray", ("exit", 1)]
    train_mod.init_tracking.assert_called_once()
    train_mod.Controller.assert_not_called()


@pytest.mark.parametrize("failure_stage", [None, "startup", "training", "checkpoint"])
def test_train_records_run_outcome_before_remote_cleanup(tmp_path, monkeypatch, failure_stage):
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    train_mod = _train_module(monkeypatch)
    path = tmp_path / "run_test/stages/run.jsonl"
    before_cleanup = []

    class FakeController:
        def __init__(self, *args):
            if failure_stage == "startup":
                raise RuntimeError("startup failed")

        def training_loop(self):
            if failure_stage in ("training", "checkpoint"):
                error = OSError("Disk quota exceeded")
                if failure_stage == "checkpoint":
                    error._relax_run_failure_stage = "checkpoint"
                raise error

        def shutdown(self):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            before_cleanup.extend(rows)

    def hard_exit(code):
        raise SystemExit(code)

    monkeypatch.setattr(train_mod, "Controller", FakeController)
    monkeypatch.setattr(train_mod, "_hard_exit", hard_exit)
    args = _main_args(dump_agentic_obs=str(tmp_path), agentic_obs_run_id="run_test")
    with pytest.raises(SystemExit) as caught:
        train_mod.main(args)
    assert caught.value.code == (1 if failure_stage else 0)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(before_cleanup) == 2 and before_cleanup[1]["is_terminal"]
    assert before_cleanup[1]["operation"] == (failure_stage or "training")
    assert before_cleanup[1]["status"] == ("failed" if failure_stage else "completed")
    assert rows[0]["stage_id"] == rows[1]["stage_id"]
    assert rows[1]["occurred_at"] >= rows[0]["occurred_at"]
    if failure_stage:
        assert "failed" in rows[1]["reason"] or "Disk quota exceeded" in rows[1]["reason"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("recorded", [None, "failed", "completed"])
def test_train_signal_preserves_known_run_outcome(tmp_path, monkeypatch, sig, recorded):
    train_mod = _train_module(monkeypatch)
    recorder = RunRecorder(
        SimpleNamespace(
            dump_agentic_obs=str(tmp_path),
            agentic_obs_run_id="run_test",
            dump_agentic_obs_media=False,
            n_samples_per_prompt=1,
            advantage_estimator="grpo",
        )
    )
    recorder.start()
    recorder.set_phase("training")
    if recorded is not None:
        recorder.record_outcome(recorded)
    monkeypatch.setattr(train_mod, "_run_recorder", recorder)

    def hard_exit(code):
        raise SystemExit(code)

    monkeypatch.setattr(train_mod, "_hard_exit", hard_exit)
    with pytest.raises(SystemExit) as caught:
        train_mod._graceful_shutdown(sig)
    assert caught.value.code == 128 + sig
    path = tmp_path / "run_test/stages/run.jsonl"
    start, end = [json.loads(line) for line in path.read_text().splitlines()]
    assert end["status"] == (recorded or "cancelled")
    assert end["is_terminal"] and start["stage_id"] == end["stage_id"]
    if recorded is None:
        assert signal.Signals(sig).name in end["reason"]


def test_train_atexit_does_not_infer_success_from_process_exit(tmp_path, monkeypatch):
    train_mod = _train_module(monkeypatch)
    recorder = RunRecorder(
        SimpleNamespace(
            dump_agentic_obs=str(tmp_path),
            agentic_obs_run_id="run_test",
            dump_agentic_obs_media=False,
        )
    )
    recorder.start()
    monkeypatch.setattr(train_mod, "_run_recorder", recorder)
    train_mod._graceful_shutdown()
    path = tmp_path / "run_test/stages/run.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["status"] == "start"


@pytest.mark.parametrize(
    "error,status",
    [
        (KeyboardInterrupt(), "cancelled"),
        (asyncio.CancelledError(), "cancelled"),
        (SystemExit(0), "cancelled"),
        (SystemExit(2), "failed"),
    ],
)
def test_train_base_exception_records_outcome_without_replacing_error(tmp_path, monkeypatch, error, status):
    monkeypatch.delenv("RELAX_KERNEL_CACHE_DIR", raising=False)
    train_mod = _train_module(monkeypatch)

    class FakeController:
        def __init__(self, *args):
            pass

        def training_loop(self):
            raise error

    monkeypatch.setattr(train_mod, "Controller", FakeController)
    args = _main_args(dump_agentic_obs=str(tmp_path), agentic_obs_run_id="run_test")
    with pytest.raises(type(error)) as caught:
        train_mod.main(args)
    assert caught.value is error
    path = tmp_path / "run_test/stages/run.jsonl"
    timer = Mock()
    monkeypatch.setattr(train_mod, "threading", SimpleNamespace(Timer=Mock(return_value=timer)))
    recorder = train_mod._run_recorder
    original_flush = recorder.flush

    def guarded_flush():
        timer.start.assert_called_once()
        original_flush()

    monkeypatch.setattr(recorder, "flush", guarded_flush)
    # Simulate the registered atexit callback after the original exception.
    train_mod._graceful_shutdown()
    expected_code = (
        error.code if isinstance(error, SystemExit) else (130 if isinstance(error, KeyboardInterrupt) else 1)
    )
    assert train_mod.threading.Timer.call_args.kwargs["args"] == (expected_code,)
    start, end = [json.loads(line) for line in path.read_text().splitlines()]
    assert start["status"] == "start"
    assert end["status"] == status and end["operation"] == "training"


_HARD_EXIT_SCENARIOS = (
    {"id": "sigterm", "kind": "sigterm"},
    *(
        {"id": f"deadline-{hang_at}-{exit_code}", "kind": "deadline", "hang_at": hang_at, "exit_code": exit_code}
        for hang_at in ("serve", "controller")
        for exit_code in (0, 1, 143)
    ),
)

_HARD_EXIT_BATCH_RUNNER = """
import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

root, base_dir, scenarios_json = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, root)

from relax.entrypoints import train as train_mod
from relax.utils.agentic_obs.run_hooks import RunRecorder


def _run_case(spec, case_dir):
    train_mod.logger = Mock()
    train_mod.ray = Mock()
    train_mod.serve = Mock()
    train_mod.tracing = SimpleNamespace(initialize_run=Mock(), flush=Mock())
    recorder = RunRecorder(
        SimpleNamespace(
            dump_agentic_obs=str(case_dir),
            agentic_obs_run_id="run_test",
            dump_agentic_obs_media=False,
            n_samples_per_prompt=1,
            advantage_estimator="grpo",
        )
    )
    recorder.start()
    if spec["kind"] == "sigterm":
        recorder.set_phase("training")
        train_mod._run_recorder = recorder
        signal.signal(signal.SIGTERM, train_mod._graceful_shutdown)
        os.kill(os.getpid(), signal.SIGTERM)
        os._exit(200)
    exit_code = spec["exit_code"]
    recorder.record_outcome("completed" if exit_code == 0 else "failed")
    train_mod._run_recorder = recorder
    train_mod._SHUTDOWN_TIMEOUT_SEC = 0.05
    train_mod._NORMAL_SHUTDOWN_TIMEOUT_SEC = 0.05
    if spec["hang_at"] == "controller":
        train_mod._ctrl = SimpleNamespace(shutdown=threading.Event().wait)
    else:
        train_mod.serve.shutdown.side_effect = threading.Event().wait
    train_mod._graceful_shutdown(exit_code=exit_code)
    os._exit(201)


results = {}
for spec in json.loads(scenarios_json):
    case_dir = base_dir / spec["id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    err_path = case_dir / "stderr.log"
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        try:
            err_fd = os.open(err_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.dup2(err_fd, 2)
            os.close(err_fd)
            _run_case(spec, case_dir)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(202)
    deadline = time.monotonic() + 5.0
    status = None
    while time.monotonic() < deadline:
        waited_pid, wait_status = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            status = wait_status
            break
        time.sleep(0.01)
    timed_out = status is None
    if timed_out:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
    results[spec["id"]] = {
        "case_dir": str(case_dir),
        "timed_out": timed_out,
        "returncode": None if timed_out else os.waitstatus_to_exitcode(status),
        "stderr": err_path.read_text(encoding="utf-8", errors="replace") if err_path.exists() else "",
    }

(base_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
"""


@pytest.fixture(scope="module")
def _hard_exit_results(tmp_path_factory):
    """Import relax.entrypoints.train once in a clean subprocess and fork each hard-exit case."""
    base_dir = tmp_path_factory.mktemp("hard_exit_scenarios")
    proc = subprocess.Popen(
        [sys.executable, "-c", _HARD_EXIT_BATCH_RUNNER, str(ROOT), str(base_dir), json.dumps(_HARD_EXIT_SCENARIOS)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        pytest.fail(f"hard-exit batch runner timed out:\nstdout:\n{stdout}\nstderr:\n{stderr}")
    assert proc.returncode == 0, f"hard-exit batch runner failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    return json.loads((base_dir / "results.json").read_text(encoding="utf-8"))


def test_train_sigterm_flushes_run_outcome_before_hard_exit(_hard_exit_results):
    outcome = _hard_exit_results["sigterm"]
    assert not outcome["timed_out"], outcome["stderr"]
    assert outcome["returncode"] == 128 + signal.SIGTERM, outcome["stderr"]
    path = Path(outcome["case_dir"]) / "run_test/stages/run.jsonl"
    start, end = [json.loads(line) for line in path.read_text().splitlines()]
    assert end["status"] == "cancelled" and "SIGTERM" in end["reason"]
    assert start["stage_id"] == end["stage_id"]


@pytest.mark.parametrize("hang_at", ["serve", "controller"])
@pytest.mark.parametrize("exit_code", [0, 1, 143])
def test_train_shutdown_deadline_exits_blocked_process(_hard_exit_results, hang_at, exit_code):
    outcome = _hard_exit_results[f"deadline-{hang_at}-{exit_code}"]
    assert not outcome["timed_out"], outcome["stderr"]
    assert outcome["returncode"] == exit_code, outcome["stderr"]
    path = Path(outcome["case_dir"]) / "run_test/stages/run.jsonl"
    start, end = [json.loads(line) for line in path.read_text().splitlines()]
    assert end["is_terminal"] and end["status"] == ("completed" if exit_code == 0 else "failed")


class _RecordingRemovePG:
    def __init__(self):
        self.calls = []

    def __call__(self, pg):
        self.calls.append(pg)


def _service_phase(monkeypatch, fully_async, *, phase_name="DEPLOY", serve_dict=None, remove_pg=None):
    fake_serve = Mock()
    monkeypatch.setattr(controller_mod, "serve", fake_serve)
    monkeypatch.setattr(controller_mod, "logger", Mock())
    monkeypatch.setattr(controller_mod, "remove_placement_group", remove_pg or (lambda pg: None))
    phase = getattr(controller_mod.ServiceStartupPhase, phase_name)
    controller = object.__new__(controller_mod.Controller)
    controller.config = SimpleNamespace(fully_async=fully_async)
    controller._startup_abort_event = threading.Event()
    controller._startup_services = []
    controller.serve_dict = {} if serve_dict is None else serve_dict
    controller._serve = fake_serve
    controller._validate_service_close_receipt = lambda receipt: None
    return controller, lambda task, args: controller._run_service_phase(phase, task, args)


def test_controller_serial_startup_stops_at_first_failure(monkeypatch):
    calls = []

    def task(role):
        calls.append(role)
        return role, None, "Gloo failed"

    _, run = _service_phase(monkeypatch, False)
    with pytest.raises(RuntimeError, match="actor: Gloo failed"):
        run(task, [("actor",), ("rollout",)])
    assert calls == ["actor"]


def test_controller_parallel_startup_does_not_wait_for_blocked_sibling(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    errors = []

    def task(role):
        if role == "rollout":
            started.set()
            release.wait()
            return role, object(), None
        assert started.wait(2)
        return role, None, "Gloo failed"

    controller, run = _service_phase(monkeypatch, True)

    def run_phase():
        try:
            run(task, [("rollout",), ("actor",)])
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            finished.set()

    thread = threading.Thread(target=run_phase, daemon=True)
    thread.start()
    try:
        assert finished.wait(3), "failure waited for the blocked sibling"
        assert errors == ["Failed to deploy service actor: Gloo failed"]
        controller._serve.delete.assert_called_once_with("rollout")
    finally:
        release.set()
        thread.join(3)


@pytest.mark.parametrize("fully_async", [False, True])
def test_controller_startup_returns_successful_services(monkeypatch, fully_async):
    services = {"actor": object(), "rollout": object()}
    _, run = _service_phase(monkeypatch, fully_async)
    assert run(lambda role: (role, services[role], None), [(r,) for r in services]) == services


def test_controller_deploy_phase_failure_keeps_successful_services_for_shutdown(monkeypatch):
    # DEPLOY successes are alive Serve deployments; shutdown() needs them in
    # serve_dict to dispose SGLang engines and release handles.
    deployed = object()
    remove_pg = _RecordingRemovePG()
    controller, run = _service_phase(monkeypatch, False, phase_name="DEPLOY", remove_pg=remove_pg)

    def task(role):
        if role == "actor":
            return role, deployed, None
        return role, None, "Gloo failed"

    with pytest.raises(RuntimeError, match="rollout: Gloo failed"):
        run(task, [("actor",), ("rollout",)])
    assert controller.serve_dict == {"actor": deployed}
    assert remove_pg.calls == []


def test_controller_allocate_phase_failure_releases_pgs_without_touching_serve_dict(monkeypatch):
    # ALLOCATE successes have placement groups but no handle. Adding them to
    # serve_dict would make shutdown() AttributeError on .handle; release the
    # PGs here so ray.shutdown() is not the only backstop.
    actor_pg = object()
    rollout_pg = object()
    remove_pg = _RecordingRemovePG()
    prepared_actor = SimpleNamespace(pgs=(actor_pg, [0], ["gpu-0"]))
    failed_rollout = SimpleNamespace(pgs=(rollout_pg, [0], ["gpu-0"]))
    controller, run = _service_phase(monkeypatch, False, phase_name="ALLOCATE_RESOURCES", remove_pg=remove_pg)

    def task(role):
        if role == "actor":
            return role, prepared_actor, None
        return role, failed_rollout, "resource unavailable"

    with pytest.raises(RuntimeError, match="rollout: resource unavailable"):
        run(task, [("actor",), ("rollout",)])
    assert controller.serve_dict == {}
    assert remove_pg.calls == [actor_pg, rollout_pg]


def test_controller_allocate_phase_abort_survives_pg_cleanup_failure(monkeypatch):
    # A broken placement group during phase abort must not mask the original
    # startup failure.
    def raiser(_):
        raise RuntimeError("pg gone")

    controller, run = _service_phase(monkeypatch, False, phase_name="ALLOCATE_RESOURCES", remove_pg=raiser)
    prepared_actor = SimpleNamespace(pgs=(object(), [0], ["gpu-0"]))

    def task(role):
        if role == "actor":
            return role, prepared_actor, None
        return role, None, "resource unavailable"

    with pytest.raises(RuntimeError, match="rollout: resource unavailable"):
        run(task, [("actor",), ("rollout",)])
    assert controller.serve_dict == {}


@pytest.mark.parametrize("has_data_source", [False, True])
def test_service_constructor_failure_is_bounded_and_propagated(monkeypatch, has_data_source):
    fake_serve = Mock()
    fake_serve.run.side_effect = RuntimeError("constructor failed")
    monkeypatch.setattr(service_mod, "serve", fake_serve)
    monkeypatch.setattr(service_mod, "logger", Mock())
    monkeypatch.setattr(service_mod, "with_control_plane_affinity", lambda config, options: options)
    service = object.__new__(service_mod.Service)
    service.cls = Mock()
    service.config = SimpleNamespace()
    service.runtime_env = None
    service.healthy = Mock()
    service.role = "actor"
    service.num_gpus = 0
    service.data_source = object() if has_data_source else None
    service.pgs = None
    service._is_shared_pgs = False
    service._deployed = False
    # Lifecycle attributes introduced with the recovery-hardened Service.
    service._heartbeat_thread = None
    service._stop_heartbeat = threading.Event()
    with pytest.raises(RuntimeError, match="constructor failed"):
        service.deploy()
    assert service.cls.options.call_args.kwargs["max_constructor_retry_count"] == 1
    assert service._deployed is False


def test_service_deploy_failure_releases_owned_pg(monkeypatch):
    remove_pg = Mock()
    fake_serve = Mock()
    fake_serve.run.side_effect = RuntimeError("deploy failed")
    monkeypatch.setattr(service_mod, "serve", fake_serve)
    monkeypatch.setattr(service_mod, "logger", Mock())
    monkeypatch.setattr(service_mod, "remove_placement_group", remove_pg)
    monkeypatch.setattr(service_mod, "with_control_plane_affinity", lambda config, options: options)
    service = object.__new__(service_mod.Service)
    service.cls = Mock()
    service.config = SimpleNamespace()
    service.runtime_env = None
    service.healthy = Mock()
    service.role = "actor"
    service.num_gpus = 1
    service.data_source = None
    pg = object()
    service.pgs = (pg, [0], ["gpu-0"])
    service._is_shared_pgs = False
    service._deployed = False
    # Lifecycle attributes introduced with the recovery-hardened Service.
    service._heartbeat_thread = None
    service._stop_heartbeat = threading.Event()

    with pytest.raises(RuntimeError, match="deploy failed"):
        service.deploy()

    fake_serve.delete.assert_called_once_with("actor")
    remove_pg.assert_called_once_with(pg)
    assert service.pgs is None


def test_train_normal_shutdown_arms_long_watchdog_and_cancels_it(monkeypatch):
    train_mod = _train_module(monkeypatch)
    fake_threading = Mock()
    timer = Mock()
    fake_threading.Timer.return_value = timer
    monkeypatch.setattr(train_mod, "threading", fake_threading)
    monkeypatch.setattr(train_mod, "_hard_exit", Mock())
    train_mod._graceful_shutdown(exit_code=0)
    # Normal exit still installs a watchdog so a hanging shutdown cannot keep
    # the Ray Job alive forever; the timeout is the larger normal-path budget.
    fake_threading.Timer.assert_called_once()
    call = fake_threading.Timer.call_args
    assert train_mod._NORMAL_SHUTDOWN_TIMEOUT_SEC > train_mod._SHUTDOWN_TIMEOUT_SEC > 0
    assert call.args[0] == train_mod._NORMAL_SHUTDOWN_TIMEOUT_SEC
    assert call.args[1] is train_mod.os._exit
    assert call.kwargs["args"] == (0,)
    timer.start.assert_called_once()
    timer.cancel.assert_called_once()
    train_mod._hard_exit.assert_called_once_with(0)


def test_train_failure_shutdown_uses_short_watchdog_budget(monkeypatch):
    train_mod = _train_module(monkeypatch)
    fake_threading = Mock()
    monkeypatch.setattr(train_mod, "threading", fake_threading)
    monkeypatch.setattr(train_mod, "_hard_exit", Mock())
    train_mod._graceful_shutdown(exit_code=1)
    call = fake_threading.Timer.call_args
    assert train_mod._NORMAL_SHUTDOWN_TIMEOUT_SEC > train_mod._SHUTDOWN_TIMEOUT_SEC > 0
    assert call.args[0] == train_mod._SHUTDOWN_TIMEOUT_SEC
    assert call.kwargs["args"] == (1,)


@pytest.mark.parametrize("mode", ["missing_config", "text_sft", "i2i", "i2i_stop_failure"])
def test_controller_partial_startup_cleans_teacher_and_routers(monkeypatch, mode):
    stop_routers = Mock(return_value=1)
    monkeypatch.setattr(ray_rollout, "stop_launched_routers", stop_routers)
    stop_teacher = Mock()
    monkeypatch.setattr(controller_mod, "run", asyncio.run)
    monkeypatch.setattr(controller_mod, "logger", Mock())
    monkeypatch.setattr(
        controller_mod, "require_control_plane_resource", Mock(side_effect=ValueError("startup failed"))
    )
    monkeypatch.setattr(controller_mod, "shutdown_managed_opd_teacher", stop_teacher)
    partial_controller = controller_mod.Controller.__new__(controller_mod.Controller)
    with pytest.raises(ValueError, match="startup failed"):
        partial_controller.__init__(SimpleNamespace(debug_train_only=False))
    teacher = object()
    partial_controller._teacher_manager = teacher
    partial_controller._shutdown_agentic_rollout_services = Mock()
    partial_controller._close_data_system = Mock()
    partial_controller._cleanup_s3_model_weights_after_init = Mock()
    stop_image = AsyncMock(side_effect=RuntimeError("producer unavailable") if mode == "i2i_stop_failure" else None)
    if mode != "missing_config":
        partial_controller.config = SimpleNamespace(
            loss_type="sft", generation_task="i2i" if mode.startswith("i2i") else "t2i"
        )
        partial_controller.serve_dict["sft"] = SimpleNamespace(
            handle=SimpleNamespace(stop=SimpleNamespace(remote=stop_image)),
            _stop_heartbeat_thread=Mock(),
        )
    else:
        del partial_controller.config
    partial_controller.shutdown()
    if mode.startswith("i2i"):
        stop_image.assert_awaited_once()
    else:
        stop_image.assert_not_called()
    stop_teacher.assert_called_once_with(teacher)
    stop_routers.assert_called_once_with()
    partial_controller._close_data_system.assert_called_once_with()
    partial_controller._shutdown_agentic_rollout_services.assert_called_once()
    partial_controller._cleanup_s3_model_weights_after_init.assert_called_once_with(force=True)


@pytest.mark.parametrize("health", [False, True])
@pytest.mark.parametrize("outcome", ["success", "failure", "signal", "atexit"])
def test_tracking_finishes_only_after_confirmed_training_completion(monkeypatch, health, outcome):
    train_mod = _train_module(monkeypatch)
    events = []
    monkeypatch.setattr(
        train_mod,
        "_ctrl",
        SimpleNamespace(shutdown=Mock(), _metrics_service_enabled=True, _health_check_enabled=health),
    )
    monkeypatch.setattr(train_mod, "_training_completed", outcome in {"success", "signal"})
    monkeypatch.setattr(train_mod, "_hard_exit", Mock())
    finish = train_mod.serve.get_app_handle.return_value.finish_tracking.remote
    finish.side_effect = lambda: events.append("finish") or Mock(result=Mock(return_value={"status": "success"}))
    train_mod.serve.shutdown.side_effect = lambda: events.append("shutdown")
    train_mod._graceful_shutdown(
        sig=signal.SIGTERM if outcome == "signal" else None,
        exit_code={"success": 0, "failure": 1, "signal": 0, "atexit": None}[outcome],
    )
    assert events == (["finish", "shutdown"] if outcome == "success" else ["shutdown"])


@pytest.mark.parametrize("manager_fails", [False, True])
def test_controller_shutdown_cleans_routers_in_both_processes(monkeypatch, manager_fails):
    stop_routers = Mock(return_value=1)
    monkeypatch.setattr(ray_rollout, "stop_launched_routers", stop_routers)
    dispose_ref = object()
    dispose_remote = Mock(return_value=dispose_ref)
    manager = SimpleNamespace(dispose=SimpleNamespace(remote=dispose_remote))
    service = SimpleNamespace(
        get_rollout_manager=AsyncMock(return_value=manager),
        _stop_heartbeat_thread=Mock(),
    )
    ray_get = Mock(side_effect=RuntimeError("Manager unavailable") if manager_fails else None)
    monkeypatch.setattr(controller_mod, "run", asyncio.run)
    monkeypatch.setattr(controller_mod, "logger", Mock())
    monkeypatch.setattr(controller_mod, "ray", SimpleNamespace(get=ray_get))
    monkeypatch.setattr(controller_mod, "shutdown_managed_opd_teacher", Mock())
    controller = object.__new__(controller_mod.Controller)
    controller.serve_dict = {"rollout": service}
    controller._teacher_manager = None
    controller._shutdown_agentic_rollout_services = Mock()
    controller._close_data_system = Mock()
    controller._cleanup_s3_model_weights_after_init = Mock()

    controller.shutdown()

    dispose_remote.assert_called_once_with()
    ray_get.assert_called_once_with(dispose_ref, timeout=35.0)
    controller._close_data_system.assert_called_once_with()
    stop_routers.assert_called_once_with()
