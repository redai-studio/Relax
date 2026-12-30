# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared server lifecycle tests; no model, GPU, or Ray runtime is started."""

import multiprocessing
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.backends.sglang import sglang_engine as module


def test_custom_scheduler_uses_the_loading_timeout_and_rejects_conflicting_hooks(monkeypatch):
    scheduler = Mock(return_value="ready")
    server = Mock()
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", SimpleNamespace(launch_server=server))
    monkeypatch.setenv("RELAX_OPTIMIZE_ROUTING_REPLAY", "0")
    monkeypatch.setenv("RELAX_MODEL_LOADING_TIMEOUT_S", "17")
    module._launch_server_with_patches(SimpleNamespace(nnodes=1), None, scheduler_entrypoint=scheduler)
    wrapped = server.call_args.kwargs["run_scheduler_process_func"]
    from sglang.srt.model_executor.model_runner_components import load_model_utils

    monkeypatch.setattr(load_model_utils, "UNBALANCED_MODEL_LOADING_TIMEOUT_S", 1)
    assert wrapped("request") == "ready"
    scheduler.assert_called_once_with("request")
    assert load_model_utils.UNBALANCED_MODEL_LOADING_TIMEOUT_S == 17
    with pytest.raises(ValueError, match="conflicts"):
        module._launch_server_with_patches(SimpleNamespace(nnodes=1), None, True, scheduler_entrypoint=scheduler)
    monkeypatch.setenv("RELAX_OPTIMIZE_ROUTING_REPLAY", "1")
    with pytest.raises(ValueError, match="conflicts"):
        module._launch_server_with_patches(SimpleNamespace(nnodes=1), None, scheduler_entrypoint=scheduler)


@pytest.mark.parametrize("startup_timeout", [None, 900.0, 1200.0])
def test_shared_startup_keeps_callers_timeout_authority(monkeypatch, startup_timeout):
    # Legacy callers may permit an hour for weight loading and compilation.
    clock = [0.0]
    process = Mock(pid=123)
    process.is_alive.return_value = True
    monkeypatch.setattr(module.multiprocessing, "Process", lambda **kw: process)
    monkeypatch.setattr(module.multiprocessing, "set_start_method", lambda *a, **kw: None)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    stopped = Mock()
    monkeypatch.setattr(module, "stop_server_process", stopped)
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)

    def ready(*args, **kwargs):
        clock[0] = 1000.0
        return SimpleNamespace(status_code=200)

    session.get.side_effect = ready
    monkeypatch.setattr(module.requests, "Session", lambda: session)
    kwargs = {} if startup_timeout is None else {"startup_timeout": startup_timeout}
    engine = module.SGLangEngine(SimpleNamespace(), rank=0, **kwargs)
    args = SimpleNamespace(node_rank=0, api_key=None, url=lambda: "http://test")
    if startup_timeout == 900.0:
        with pytest.raises(TimeoutError):
            module.launch_server_process(args, startup_timeout=engine.startup_timeout)
        stopped.assert_called_once()
    else:
        assert module.launch_server_process(args, startup_timeout=engine.startup_timeout) is process
        stopped.assert_not_called()
        assert session.get.call_count == 2


@pytest.mark.parametrize("node_rank", [0, 1])
def test_launch_publishes_process_before_health_and_returns_followers(monkeypatch, node_rank):
    process = Mock(pid=123)
    events = []
    process.start.side_effect = lambda: events.append("start")
    monkeypatch.setattr(module.multiprocessing, "Process", lambda **kw: process)
    monkeypatch.setattr(module.multiprocessing, "set_start_method", lambda *a, **kw: None)
    monkeypatch.setattr(module, "_wait_server_healthy", lambda **kw: events.append(("ready", kw["timeout"])))
    args = SimpleNamespace(node_rank=node_rank, api_key=None, url=lambda: "http://test")
    result = module.launch_server_process(args, startup_timeout=7, on_started=lambda p: events.append("owned"))
    assert result is process
    assert events == ["start", "owned"] + ([("ready", 7)] if node_rank == 0 else [])


@pytest.mark.parametrize("stage", ["callback", "health", "interrupt"])
def test_launch_failure_cleans_owned_process(monkeypatch, stage):
    process = Mock(pid=123)
    monkeypatch.setattr(module.multiprocessing, "Process", lambda **kw: process)
    monkeypatch.setattr(module.multiprocessing, "set_start_method", lambda *a, **kw: None)
    stopped = Mock()
    monkeypatch.setattr(module, "stop_server_process", stopped)

    def fail(*a, **kw):
        if stage == "interrupt":
            raise KeyboardInterrupt("startup")
        raise TimeoutError("startup")

    monkeypatch.setattr(module, "_wait_server_healthy", fail)
    args = SimpleNamespace(node_rank=0, api_key=None, url=lambda: "http://test")
    with pytest.raises((TimeoutError, KeyboardInterrupt), match="startup"):
        module.launch_server_process(args, on_started=fail if stage == "callback" else None)
    stopped.assert_called_once_with(process, timeout=30)


def test_launch_cancelled_before_start_has_no_process(monkeypatch):
    cancel = threading.Event()
    cancel.set()
    construct = Mock()
    monkeypatch.setattr(module.multiprocessing, "Process", construct)
    with pytest.raises(RuntimeError, match="cancelled"):
        module.launch_server_process(SimpleNamespace(), cancel_event=cancel)
    construct.assert_not_called()


@pytest.mark.parametrize("phase", ["health_generate", "flush_cache"])
def test_health_timeout_and_cancellation_are_bounded(monkeypatch, phase):
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    timeouts = []

    def get(url, *, headers, timeout):
        timeouts.append(timeout)
        return SimpleNamespace(status_code=503 if url.endswith(phase) else 200)

    session.get.side_effect = get
    monkeypatch.setattr(module.requests, "Session", lambda: session)
    with pytest.raises(TimeoutError, match=phase):
        module._wait_server_healthy("http://test", None, lambda: True, timeout=0.02)
    assert timeouts and all(0 < timeout <= 0.02 for timeout in timeouts)
    assert session.trust_env is False
    cancel = threading.Event()
    session.get.side_effect = lambda *a, **kw: cancel.set() or SimpleNamespace(status_code=200)
    with pytest.raises(RuntimeError, match="cancelled"):
        module._wait_server_healthy("http://test", None, lambda: True, timeout=1, cancel_event=cancel)


@pytest.mark.parametrize("listener", ["owned", "anonymous", "other_key"])
def test_health_verifies_private_service_before_warmup_or_flush(monkeypatch, listener):
    calls = []
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)

    def get(url, *, timeout, headers=None):
        calls.append((url.rsplit("/", 1)[-1], bool(headers)))
        assert timeout <= 5
        if url.endswith("get_model_info"):
            allowed = listener == "anonymous" or (listener == "owned" and headers)
            return SimpleNamespace(status_code=200 if allowed else 401)
        return SimpleNamespace(status_code=200)

    session.get.side_effect = get
    monkeypatch.setattr(module.requests, "Session", lambda: session)
    if listener == "owned":
        module._wait_server_healthy("http://test", "private-key", lambda: True, timeout=5)
        assert calls == [
            ("get_model_info", True),
            ("get_model_info", False),
            ("health_generate", True),
            ("flush_cache", True),
        ]
    else:
        with pytest.raises(RuntimeError, match="API key"):
            module._wait_server_healthy("http://test", "private-key", lambda: True, timeout=5)
        assert all(endpoint == "get_model_info" for endpoint, _ in calls)


def test_external_engine_accepts_a_gateway_without_private_listener_probing(monkeypatch):
    engine = module.SGLangEngine(SimpleNamespace(rollout_external=True), rank=0)
    engine.server_host, engine.server_port = "external", 8000
    engine._skip_router_registration = True
    calls = []

    def get(url, *, timeout, headers=None):
        calls.append(url.rsplit("/", 1)[-1])
        return SimpleNamespace(status_code=200 if headers else 403)

    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    session.get.side_effect = get
    monkeypatch.setattr(module.requests, "Session", lambda: session)
    monkeypatch.setattr(module.requests, "get", Mock(return_value=Mock(json=lambda: {})))
    engine._init_external({"api_key": "inference"}, [])
    assert calls == ["health_generate", "flush_cache"]


@pytest.mark.parametrize("api_key", [None, "inference"])
def test_health_uses_admin_key_only_for_flush(monkeypatch, api_key):
    calls = []
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)

    def get(url, *, timeout, headers=None):
        endpoint = url.rsplit("/", 1)[-1]
        authorization = (headers or {}).get("Authorization")
        calls.append((endpoint, authorization))
        status = 401 if endpoint == "get_model_info" and not authorization else 200
        return SimpleNamespace(status_code=status)

    session.get.side_effect = get
    monkeypatch.setattr(module.requests, "Session", lambda: session)
    module._wait_server_healthy("http://test", api_key, lambda: True, timeout=5, admin_api_key="admin")
    expected = [("get_model_info", "Bearer inference"), ("get_model_info", None)] if api_key else []
    assert calls == [
        *expected,
        ("health_generate", "Bearer inference" if api_key else None),
        ("flush_cache", "Bearer admin"),
    ]


def test_shutdown_can_cancel_an_engine_before_init(monkeypatch):
    engine = module.SGLangEngine(SimpleNamespace(rollout_external=False), rank=0)
    engine.shutdown()
    assert engine._startup_cancel.is_set()
    process = Mock(pid=123)
    with pytest.raises(RuntimeError, match="cancelled"):
        engine._set_server_process(process)
    stopped = Mock()
    monkeypatch.setattr(module, "stop_server_process", stopped)
    engine.shutdown()
    engine.shutdown()
    stopped.assert_called_once_with(process, timeout=30)


def test_shutdown_unregisters_engine_after_deferred_registration(monkeypatch):
    engine = module.SGLangEngine(SimpleNamespace(rollout_external=False), rank=0)
    engine.node_rank = 0
    # Scale-out engines skip registration during init, then register later.
    engine._skip_router_registration = True
    unregister = Mock()
    monkeypatch.setattr(engine, "unregister_from_router", unregister)
    engine.shutdown()
    unregister.assert_called_once_with(timeout=5.0)


@pytest.mark.parametrize(
    ("engine_class", "startup_timeout"),
    [(module.SGLangEngine, None), (module.SGLangEngine, 7), (module.GenRMEngine, None)],
)
@pytest.mark.parametrize("node_rank", [0, 1])
def test_teacher_and_genrm_retain_shared_initialization_and_idempotent_cleanup(
    monkeypatch, engine_class, startup_timeout, node_rank
):
    args = SimpleNamespace(
        rollout_external=False,
        genrm_engine_config={},
        sglang_router_ip="",
        sglang_router_port=0,
        train_backend=None,
        optimize_routing_replay=False,
        sglang_external_model_package=None,
        warm_hf_checkpoint_page_cache=False,
    )
    server_args = {"node_rank": node_rank, "dp_size": 1, "host": "127.0.0.1", "port": 20000}
    for name in ("_compute_server_args", "_compute_genrm_server_args"):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: (server_args.copy(), []))
    monkeypatch.setattr(module, "_apply_sglang_policy_load_plan", lambda value, args: value)
    monkeypatch.setattr(module, "ServerArgs", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(
        module, "Envs", SimpleNamespace(RELAX_OPD_PER_POS_TOKEN_IDS=False, RELAX_REPLAY_REFERENCES=False)
    )
    process = Mock(pid=123)
    launches = []

    def launch(server_args, **kwargs):
        launches.append(kwargs)
        kwargs["on_started"](process)
        return process

    monkeypatch.setattr(module, "launch_server_process", launch)
    stopped = Mock()
    monkeypatch.setattr(module, "stop_server_process", stopped)
    engine = engine_class(args, rank=node_rank, startup_timeout=startup_timeout)
    router, dcs = Mock(), Mock()
    monkeypatch.setattr(engine, "register_to_router", router)
    monkeypatch.setattr(engine, "register_dcs", dcs)
    monkeypatch.setattr(engine, "get_pid_and_node_id", lambda: {"pid": 123, "node_id": "test"})
    init_kwargs = (
        {"skip_router_registration": True, "skip_dcs_registration": True}
        if engine_class is module.SGLangEngine
        else {}
    )
    engine.init("127.0.0.1:20002", 20000, 20001, **init_kwargs)
    assert engine.process is process
    assert launches[0]["startup_timeout"] == startup_timeout
    assert launches[0]["isolate_process_group"] is False
    router.assert_not_called()
    dcs.assert_not_called()
    engine.shutdown()
    engine.shutdown()
    stopped.assert_called_once_with(process, timeout=30)


def _orphan_worker(ready, connection) -> None:
    os.setsid()
    ready.value = True
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        connection.send(os.getpid())
        connection.close()
        while True:
            time.sleep(1)
    os._exit(0)


@pytest.mark.skipif(os.name != "posix" or not Path("/proc").exists(), reason="requires Linux process groups")
def test_stop_cleans_orphaned_worker_after_session_leader_exits(monkeypatch):
    ctx = multiprocessing.get_context("fork")
    ready = ctx.RawValue("b", False)
    receive, send = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_orphan_worker, args=(ready, send))
    process._relax_session_ready = ready
    process.start()
    send.close()
    try:
        assert receive.poll(5)
        worker = receive.recv()
        process.join(timeout=5)
        assert not process.is_alive()
        engine = module.SGLangEngine(SimpleNamespace(rollout_external=False), rank=0)
        engine.process = process
        # A failed stop must retain ownership for the next colocate shutdown attempt.
        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", lambda *args: None)
            with pytest.raises(TimeoutError, match="workers did not stop"):
                engine.shutdown(wait_for_exit=0)
        assert engine.process is process
        engine.shutdown(wait_for_exit=2)
        assert engine.process is None
        # Cleanup must have completed before returning, not eventually later.
        try:
            state = Path(f"/proc/{worker}/stat").read_text().split(") ", 1)[1][0]
        except FileNotFoundError:
            state = "gone"
        assert state in ("Z", "gone")
        module.stop_server_process(process, timeout=2)
    finally:
        receive.close()
        if ready.value:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.join(timeout=2)


def _sleep_forever() -> None:
    while True:
        time.sleep(1)


@pytest.mark.parametrize("discovery_time", [0.25, 1.25])
def test_stop_server_process_passes_remaining_budget_to_tree_cleanup(monkeypatch, discovery_time):
    import psutil

    clock = [0.0]
    process = Mock(pid=123, _relax_session_ready=None, _relax_stopped=False)
    process.is_alive.return_value = False
    parent = Mock()
    parent.is_running.return_value = False

    def discover(*, recursive):
        clock[0] += discovery_time
        return []

    parent.children.side_effect = discover
    monkeypatch.setattr(psutil, "Process", lambda pid: parent)
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    budgets = []

    def kill_tree(pid, *, wait_timeout=60):
        budgets.append(wait_timeout)
        clock[0] += wait_timeout

    monkeypatch.setattr("sglang.srt.utils.kill_process_tree", kill_tree)
    module.stop_server_process(process, timeout=1)

    # Discovery consumes the same budget as reap/join; an exhausted deadline
    # still kills the tree but must not grant it another blocking wait.
    assert budgets == [max(0, 1 - discovery_time)]
    assert clock[0] == max(1, discovery_time)
    process.join.assert_called_once_with(timeout=0)
    assert process._relax_stopped


def test_stop_discovers_workers_after_killing_leader(monkeypatch):
    import psutil

    events = []
    process = Mock(pid=123, _relax_session_ready=SimpleNamespace(value=True))
    process._relax_stopped = False
    process.is_alive.return_value = False
    process.join.side_effect = lambda **kw: events.append("join")
    worker = Mock(pid=124)
    worker.is_running.return_value = True
    worker.status.return_value = psutil.STATUS_RUNNING

    def scan():
        events.append("scan")
        # A worker created during leader termination is visible after join.
        return [worker] if events.count("scan") == 1 else []

    monkeypatch.setattr(psutil, "process_iter", scan)
    monkeypatch.setattr(module.os, "getpgid", lambda pid: 123)
    monkeypatch.setattr(module.os, "killpg", lambda *args: events.append("kill"))
    module.stop_server_process(process, timeout=2)
    assert events == ["kill", "join", "scan", "kill", "scan"]


@pytest.mark.skipif(os.name != "posix", reason="requires fork")
def test_stop_before_session_handshake_avoids_callers_process_group(monkeypatch):
    ctx = multiprocessing.get_context("fork")
    process = ctx.Process(target=_sleep_forever)
    process._relax_session_ready = ctx.RawValue("b", False)
    process.start()
    kill_group = Mock()
    monkeypatch.setattr(module.os, "killpg", kill_group)
    try:
        module.stop_server_process(process, timeout=2)
        assert not process.is_alive()
        kill_group.assert_not_called()
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=2)


@pytest.mark.skipif(os.name != "posix", reason="requires fork")
def test_concurrent_cleanup_is_idempotent_and_waits_for_process(monkeypatch):
    from sglang.srt.utils import kill_process_tree

    entered, release, second_started = threading.Event(), threading.Event(), threading.Event()
    process = multiprocessing.get_context("fork").Process(target=_sleep_forever)

    def blocked_kill(pid, **kwargs):
        assert not entered.is_set(), "cleanup re-entered"
        entered.set()
        assert release.wait(5)
        kill_process_tree(pid, **kwargs)

    def stop_again():
        second_started.set()
        module.stop_server_process(process, timeout=2)

    monkeypatch.setattr("sglang.srt.utils.kill_process_tree", blocked_kill)
    process.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(module.stop_server_process, process, timeout=2)
            try:
                assert entered.wait(2)
                second = pool.submit(stop_again)
                assert second_started.wait(2)
                with pytest.raises(TimeoutError):
                    second.result(timeout=0.1)
            finally:
                release.set()
            first.result(timeout=5)
            second.result(timeout=5)
        assert not process.is_alive()
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=2)


def _fake_http_server(connection) -> None:
    child = os.fork()
    if child == 0:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        _sleep_forever()
    connection.send((os.getpid(), child))
    connection.close()
    _sleep_forever()


def _cpu_server_owner(connection) -> None:
    ctx = multiprocessing.get_context("fork")
    child = ctx.Process(
        target=module.run_in_session, args=(ctx.RawValue("b", False), os.getpid(), _fake_http_server, connection)
    )
    child.start()
    _sleep_forever()


@pytest.mark.skipif(os.name != "posix" or not Path("/proc").exists(), reason="requires Linux process groups")
def test_session_watchdog_stops_server_group_when_owner_dies():
    ctx = multiprocessing.get_context("fork")
    receive, send = ctx.Pipe(duplex=False)
    owner = ctx.Process(target=_cpu_server_owner, args=(send,))
    owner.start()
    send.close()
    server = None
    try:
        assert receive.poll(5)
        server, worker = receive.recv()
        owner.kill()
        owner.join(timeout=2)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            running = []
            for pid in (server, worker):
                try:
                    state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0]
                    if state != "Z":
                        running.append(pid)
                except FileNotFoundError:
                    pass
            if not running:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"Owner watchdog left live processes: {running}")
    finally:
        receive.close()
        if owner.is_alive():
            owner.kill()
        owner.join(timeout=2)
        if server is not None:
            try:
                os.killpg(server, signal.SIGKILL)
            except ProcessLookupError:
                pass
