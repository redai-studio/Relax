# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real Linux descendants and ownership-bound receipts govern slot reuse."""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from examples.claude_code_harbor import sif_cache
from examples.claude_code_harbor.resource_release import ResourceReleaseGuard


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper, pidfd and /proc contract")


@pytest.fixture
def guard(tmp_path, monkeypatch):
    monkeypatch.setenv("RELAX_REQUIRE_RESOURCE_RELEASE", "1")
    monkeypatch.setenv("RELAX_RESOURCE_RELEASE_PATH", str(tmp_path / "release.json"))
    monkeypatch.setenv("RELAX_RESOURCE_RELEASE_NONCE", "this-session-owner")
    monkeypatch.setenv("RELAX_SESSION_ID", "owned-session")
    monkeypatch.setenv("HARBOR_SESSION_POOL_RELEASE_PATH", str(tmp_path / "pool-release.json"))
    monkeypatch.setenv("RELAX_MANAGED_TERMINATION_PROFILE", "resource_release_v1")
    return ResourceReleaseGuard()


def _wait_for_file(path: Path, process: subprocess.Popen, timeout: float = 8) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return
        assert process.poll() is None, "supervisor exited before its payload became ready"
        time.sleep(0.01)
    raise AssertionError(f"Payload did not publish readiness: {path}")


@contextmanager
def _adopt_test_orphans():
    # The test becomes the fallback owner only when a deliberately killed
    # supervisor cannot reap its payload. Restore the process setting afterward.
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    assert libc.prctl(37, ctypes.byref(previous), 0, 0, 0) == 0  # PR_GET_CHILD_SUBREAPER
    assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    try:
        yield
    finally:
        assert libc.prctl(36, previous.value, 0, 0, 0) == 0


@contextmanager
def _owned_supervisor(guard, tmp_path, command):
    guard.before_start()
    log = (tmp_path / "supervisor.log").open("wb")
    process = subprocess.Popen(
        [sys.executable, sif_cache.__file__, "run", str(os.getpid()), *command],
        env=guard.supervisor_environment(),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    guard.supervisor_pid = process.pid
    try:
        yield process
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        log.close()


def _assert_receipt(tmp_path, status):
    expected = {"schema": 1, "session_id": "owned-session", "nonce": "this-session-owner", "status": status}
    assert json.loads((tmp_path / "release.json").read_text()) == expected
    assert json.loads((tmp_path / "pool-release.json").read_text()) == expected


@pytest.mark.parametrize("outcome", ["normal", "cancel", "payload_failure"])
def test_supervisor_reaps_detached_descendant_before_release(tmp_path, guard, outcome):
    ready, control = tmp_path / "descendant.pid", tmp_path / "control"
    os.mkfifo(control)
    control_fd = os.open(control, os.O_RDWR | os.O_NONBLOCK)
    child = (
        "import os,signal;from pathlib import Path;"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        f"Path({str(ready)!r}).write_text(str(os.getpid()));"
        "signal.pause()"
    )
    payload = (
        "import subprocess,sys;"
        f"subprocess.Popen([sys.executable,'-c',{child!r}],start_new_session=True);"
        f"open({str(control)!r},'rb',buffering=0).read(1);"
        f"sys.exit({23 if outcome == 'payload_failure' else 0})"
    )
    descriptor = None
    try:
        with _owned_supervisor(guard, tmp_path, [sys.executable, "-c", payload]) as process:
            _wait_for_file(ready, process)
            pid = int(ready.read_text())
            descriptor = os.pidfd_open(pid)
            assert os.getpgid(pid) != process.pid
            _assert_receipt(tmp_path, "unknown")
            if outcome == "cancel":
                process.send_signal(signal.SIGTERM)
            else:
                os.write(control_fd, b"x")
            assert process.wait(timeout=12) == {"normal": 0, "cancel": 143, "payload_failure": 23}[outcome]
            assert not Path(f"/proc/{pid}").exists(), "a zombie is not a completed reap"
            asyncio.run(guard.wait_after_stop(supervisor_exited=True))
            guard.finish()
            _assert_receipt(tmp_path, "released")
    finally:
        os.close(control_fd)
        if descriptor is not None:
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.close(descriptor)


def test_killed_supervisor_cannot_release_slot_with_live_payload(tmp_path, guard):
    ready = tmp_path / "payload.pid"
    payload = (
        f"import os,signal;from pathlib import Path;Path({str(ready)!r}).write_text(str(os.getpid()));signal.pause()"
    )
    with _adopt_test_orphans(), _owned_supervisor(guard, tmp_path, [sys.executable, "-c", payload]) as process:
        _wait_for_file(ready, process)
        pid = int(ready.read_text())
        descriptor = os.pidfd_open(pid)
        try:
            process.kill()
            assert process.wait(timeout=3) == -signal.SIGKILL
            assert Path(f"/proc/{pid}").exists()
            with pytest.raises(RuntimeError, match="release remains unconfirmed"):
                asyncio.run(guard.wait_after_stop(supervisor_exited=True))
            guard.finish()
            _assert_receipt(tmp_path, "unknown")
            assert not (tmp_path / "release.supervisor.json").exists()
            assert json.loads((tmp_path / "release.diagnostic.json").read_text())["children_reaped"] is False
        finally:
            signal.pidfd_send_signal(descriptor, signal.SIGKILL)
            os.close(descriptor)
            assert os.waitpid(pid, 0)[0] == pid


def test_supervisor_spawn_failure_leaves_unknown_receipt(tmp_path, guard):
    with _owned_supervisor(guard, tmp_path, [str(tmp_path / "missing-program")]) as process:
        assert process.wait(timeout=3) != 0
        with pytest.raises(RuntimeError, match="release remains unconfirmed"):
            guard.after_stop(supervisor_exited=True)
        guard.finish()
        _assert_receipt(tmp_path, "unknown")


@pytest.mark.parametrize("field", ["session_id", "nonce", "attempt", "pid", "children_reaped"])
def test_release_rejects_receipt_for_wrong_owner_or_unreaped_children(tmp_path, guard, field):
    guard.before_start()
    guard.supervisor_pid = 123
    receipt = {
        "schema": 1,
        "session_id": "owned-session",
        "nonce": "this-session-owner",
        "attempt": guard.attempt_nonce,
        "pid": 123,
        "children_reaped": True,
    }
    receipt[field] = {"pid": 456, "children_reaped": False}.get(field, "another-owner")
    (tmp_path / "release.supervisor.json").write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="release remains unconfirmed"):
        guard.after_stop(supervisor_exited=True)
    guard.finish()
    _assert_receipt(tmp_path, "unknown")


def test_valid_receipt_requires_supervisor_exit_and_cannot_cover_next_attempt(tmp_path, guard):
    with _owned_supervisor(guard, tmp_path, [sys.executable, "-c", "pass"]) as process:
        assert process.wait(timeout=3) == 0
        assert guard.supervisor_reaped()
        with pytest.raises(RuntimeError, match="release remains unconfirmed"):
            guard.after_stop(supervisor_exited=False)
        guard.after_stop(supervisor_exited=True)
        guard.before_start()
        # Reusing the PID still cannot make a prior attempt's receipt valid.
        guard.supervisor_pid = process.pid
        with pytest.raises(RuntimeError, match="release remains unconfirmed"):
            guard.after_stop(supervisor_exited=True)
        guard.finish()
        _assert_receipt(tmp_path, "unknown")


@pytest.mark.parametrize("outcome", ["normal", "cancel", "supervisor_failure"])
def test_environment_stop_uses_supervisor_proof_without_task_cgroup(tmp_path, guard, outcome):
    pytest.importorskip("harbor.environments.singularity")
    from examples.claude_code_harbor.harbor_environment import BoundedApptainerEnvironment

    async def execute():
        environment = object.__new__(BoundedApptainerEnvironment)
        environment._resource_guard = guard
        environment._server_log_path = tmp_path / "adapter-supervisor.log"
        environment._http_client = None
        environment.logger = logging.getLogger(__name__)
        ready = tmp_path / "adapter-ready"
        control = tmp_path / "adapter-control"
        os.mkfifo(control)
        descriptor = os.open(control, os.O_RDWR | os.O_NONBLOCK)
        command = [str(tmp_path / "missing-program")]
        if outcome != "supervisor_failure":
            payload = (
                "from pathlib import Path;"
                f"Path({str(ready)!r}).write_text('ready');"
                f"open({str(control)!r},'rb',buffering=0).read(1)"
            )
            command = [sys.executable, "-c", payload]
        guard.before_start()
        process = None
        try:
            with environment._server_log_path.open("wb") as log:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    sif_cache.__file__,
                    "run",
                    str(os.getpid()),
                    *command,
                    env=guard.supervisor_environment(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                environment._server_process = process
                guard.supervisor_pid = process.pid
                if outcome == "supervisor_failure":
                    assert await asyncio.wait_for(process.wait(), timeout=3) != 0
                    with pytest.raises(RuntimeError, match="release remains unconfirmed"):
                        await environment._stop_server()
                else:
                    deadline = asyncio.get_running_loop().time() + 8
                    while not ready.exists():
                        assert process.returncode is None
                        assert asyncio.get_running_loop().time() < deadline
                        await asyncio.sleep(0.01)
                    if outcome == "normal":
                        os.write(descriptor, b"x")
                        assert await asyncio.wait_for(process.wait(), timeout=3) == 0
                    await environment._stop_server()
                    assert process.returncode == (143 if outcome == "cancel" else 0)
                guard.finish()
                assert environment._server_process is None
                _assert_receipt(tmp_path, "unknown" if outcome == "supervisor_failure" else "released")
        finally:
            os.close(descriptor)
            if process is not None and process.returncode is None:
                process.terminate()
                await asyncio.wait_for(process.wait(), timeout=12)

    asyncio.run(execute())
