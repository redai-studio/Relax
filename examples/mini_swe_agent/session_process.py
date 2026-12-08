#!/usr/bin/env python3
# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Linux per-session process ownership, independent of cgroup version.

The supervisor stays alive until its worker, named instance and all adopted
descendants have settled. Only ECHILD is a positive child-release proof.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil


def enable_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")


def direct_children() -> list[psutil.Process]:
    """Enumerate our children even when procfs hides other users' processes."""
    parent = psutil.Process()
    try:
        return parent.children()
    except psutil.AccessDenied:
        # The bulk lookup aborts if even an unrelated PID is unreadable.
        children = []
        for pid in psutil.pids():
            try:
                process = psutil.Process(pid)
                if process.ppid() == parent.pid:
                    children.append(process)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return children


def reap_exited_children(worker_pid: int) -> None:
    """Reap daemonized exits while the worker is still verifying instance stop.

    Apptainer treats a zombie instance PID as still present. Waiting until the
    worker exits would make its cleanup falsely fail. Never steal the Popen
    worker's status and never terminate live children here.
    """
    while True:
        try:
            child = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return
        if child is None or child.si_pid == worker_pid:
            return
        os.waitpid(child.si_pid, 0)


def reap_children(deadline: float) -> bool:
    """Terminate only our direct, adopted children and wait for ECHILD."""
    while time.monotonic() < deadline:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        if pid:
            continue
        # WNOHANG=0 means at least one child is still alive.
        for child in direct_children():
            try:
                child.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        time.sleep(0.02)
    return False


def instance_absent(spec: dict, deadline: float, *, stop: bool) -> bool:
    executable, global_args = spec["apptainer_args"]
    name = spec["instance_name"]

    def command(argv: list[str]) -> subprocess.CompletedProcess:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Instance cleanup deadline elapsed")
        return subprocess.run(
            argv,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=min(remaining, 12.0),
            check=False,
        )

    if stop:
        command([executable, *global_args, "instance", "stop", "--timeout", "10", name])
    result = command([executable, *global_args, "instance", "list"])
    if result.returncode:
        raise RuntimeError("Cannot verify the session's Apptainer instance")
    return not any(line.split() and line.split()[0] == name for line in result.stdout.splitlines()[1:])


def supervise(
    spec_path: Path, report_path: Path, *, worker_command: list[str] | None = None, cancel_fd: int | None = None
) -> None:
    """Own the cancellation pipe until supervision and cleanup have settled."""
    try:
        if cancel_fd is not None:
            os.set_blocking(cancel_fd, False)
        _supervise(spec_path, report_path, worker_command=worker_command, cancel_fd=cancel_fd)
    finally:
        if cancel_fd is not None:
            os.close(cancel_fd)


def _supervise(spec_path: Path, report_path: Path, *, worker_command: list[str] | None, cancel_fd: int | None) -> None:
    cancelled_at: float | None = None
    parent_pid = os.getppid()

    def cancel(_signum, _frame):
        nonlocal cancelled_at
        if cancelled_at is None:
            cancelled_at = time.monotonic()

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    enable_subreaper()
    spec = json.loads(spec_path.read_text())
    parent_pid = spec.get("server_pid", parent_pid)

    def check_cancel() -> None:
        if os.getppid() != parent_pid:
            cancel(0, None)
        if cancel_fd is not None:
            try:
                if not os.read(cancel_fd, 1):
                    cancel(0, None)
            except BlockingIOError:
                pass

    check_cancel()
    result_path = report_path.with_suffix(".worker.json")
    command = worker_command or [
        sys.executable,
        str(Path(__file__).with_name("agent_server.py")),
        "--session-worker",
        str(spec_path),
        str(result_path),
    ]
    worker = None if cancelled_at is not None else subprocess.Popen(command, start_new_session=True)
    sent_term = False
    supervisor_error = ""
    try:
        while worker is not None and worker.poll() is None:
            reap_exited_children(worker.pid)
            check_cancel()
            if cancelled_at is not None:
                try:
                    if not sent_term:
                        os.killpg(worker.pid, signal.SIGTERM)
                        sent_term = True
                    if time.monotonic() - cancelled_at >= 12.0:
                        os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            time.sleep(0.02)
    except BaseException as exc:
        supervisor_error = f"{type(exc).__name__}: {exc}"
    finally:
        if worker is not None:
            if worker.poll() is None:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            worker.wait()
    deadline = (cancelled_at + 35.0) if cancelled_at is not None else time.monotonic() + 25.0
    error = supervisor_error
    absent = False
    try:
        absent = instance_absent(spec, deadline, stop=worker is not None)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    children_reaped = reap_children(deadline)
    if children_reaped:
        try:
            absent = instance_absent(spec, deadline, stop=False)
        except Exception as exc:
            absent = False
            error = f"{type(exc).__name__}: {exc}"
        # The verification subprocess was also wait()ed, but verify the invariant again.
        children_reaped = reap_children(deadline)
    result = {"info": {}, "error": "Session cancelled before worker launch"}
    if worker is not None:
        result["error"] = f"Session worker exited with code {worker.returncode} without a valid result"
        try:
            candidate = json.loads(result_path.read_text())
            if not isinstance(candidate, dict) or not isinstance(candidate.get("info"), dict):
                raise ValueError("Worker result has invalid info")
            if not isinstance(candidate.get("error"), str):
                raise ValueError("Worker result has invalid error")
            result = candidate
        except (OSError, ValueError) as exc:
            result["error"] += f": {type(exc).__name__}: {exc}"
        if not result["error"]:
            if worker.returncode != 0:
                result["error"] = f"Session worker exited with code {worker.returncode}"
            elif cancelled_at is not None:
                result["error"] = "Session supervisor cancelled the worker"
            elif supervisor_error:
                result["error"] = supervisor_error
    report = {
        **result,
        "nonce": spec["release_nonce"],
        "client_session_id": spec["record"]["session_id"],
        "resources_released": absent and children_reaped,
        "children_reaped": children_reaped,
        "instance_absent": absent,
        "cleanup_error": error,
    }
    temporary = report_path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(report))
        temporary.replace(report_path)
    finally:
        # A deadline or failed result write is not permission to orphan descendants.
        while not children_reaped:
            children_reaped = reap_children(time.monotonic() + 5.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--cancel-fd", type=int)
    arguments = parser.parse_args()
    supervise(arguments.spec, arguments.report, cancel_fd=arguments.cancel_fd)
