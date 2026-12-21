# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Own the SGLang server process group and reap workers on cancellation."""

import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable
from typing import Any


def run_in_session(ready: Any, owner_pid: int, target: Callable, *args: Any) -> None:
    """Isolate an owned server before it can create scheduler children."""
    os.setsid()
    ready.value = True

    def watch_owner() -> None:
        while os.getppid() == owner_pid:
            time.sleep(1)
        # Ray may forcibly kill the owning actor before shutdown can run.
        os.killpg(os.getpid(), signal.SIGKILL)

    threading.Thread(target=watch_owner, daemon=True).start()
    target(*args)


def stop_server_process(process: multiprocessing.Process, timeout: float = 30.0) -> None:
    """Stop an owned server, including descendants of an exited group
    leader."""
    import psutil
    from sglang.srt.utils import kill_process_tree

    if process.pid is None:
        return
    # init failure and a threaded actor's shutdown can race on the same handle.
    lock = process.__dict__.setdefault("_relax_stop_lock", threading.Lock())
    with lock:
        if getattr(process, "_relax_stopped", False):
            return
        deadline = time.monotonic() + timeout
        session_ready = getattr(process, "_relax_session_ready", None)
        if session_ready is not None:
            handshake_deadline = min(deadline, time.monotonic() + 1)
            while not session_ready.value and process.is_alive() and time.monotonic() < handshake_deadline:
                time.sleep(0.01)
            if not session_ready.value and process.is_alive():
                # No scheduler can start before the session handshake. Stop the
                # leader first, then recheck a possible concurrent setsid().
                process.kill()
        isolated = session_ready is not None and session_ready.value
        members = []
        if isolated:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            try:
                parent = psutil.Process(process.pid)
                members = [parent, *parent.children(recursive=True)]
            except psutil.NoSuchProcess:
                pass
            kill_process_tree(process.pid, wait_timeout=max(0, deadline - time.monotonic()))
        process.join(timeout=max(0, deadline - time.monotonic()))
        isolated = session_ready is not None and session_ready.value
        while True:
            if isolated:
                # Discover members after killing/reaping the leader as well:
                # startup can fork workers while a previous scan is in flight.
                members = []
                for member in psutil.process_iter():
                    try:
                        if os.getpgid(member.pid) == process.pid:
                            members.append(member)
                    except (ProcessLookupError, PermissionError, psutil.NoSuchProcess):
                        pass
            live = []
            for member in members:
                try:
                    if member.is_running() and member.status() != psutil.STATUS_ZOMBIE:
                        live.append(member)
                except psutil.NoSuchProcess:
                    pass
            members = live
            if not members:
                break
            if isolated:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"SGLang workers did not stop within {timeout}s: {[p.pid for p in members]}")
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        if process.is_alive():
            raise TimeoutError(f"SGLang process {process.pid} did not stop within {timeout}s")
        process._relax_stopped = True
