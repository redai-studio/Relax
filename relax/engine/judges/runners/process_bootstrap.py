# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Linux parent-death guardian for one supervised Python module.

The guardian is a fresh process-group leader. Only its forked child runs user
code. A blocked parent-death signal wakes the otherwise idle guardian and kills
the whole owned group, even if user Python code is blocked in a native call. On
ordinary target exit the guardian reaps abandoned descendants before reporting
the original exit status.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import runpy
import signal
import sys
import time
from pathlib import Path


_PR_SET_PDEATHSIG = 1
_PR_SET_CHILD_SUBREAPER = 36


def _set_process_control(option: int, value: int, error_message: str) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    library.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    library.prctl.restype = ctypes.c_int
    if library.prctl(option, value, 0, 0, 0) != 0:
        raise RuntimeError(error_message)


def _parent_death_signal(signum: int, expected_parent: int) -> None:
    _set_process_control(_PR_SET_PDEATHSIG, signum, "parent_death_protection_setup_failed")
    if os.getppid() != expected_parent:
        raise RuntimeError("supervisor_parent_changed_before_start")


def _run_target(module: str, args: list[str]) -> int:
    sys.argv = [module, *args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return 0


def _kill_group() -> None:
    os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(125)


def _propagate_status(status: int) -> int:
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        signum = os.WTERMSIG(status)
        if signum not in (signal.SIGKILL, signal.SIGSTOP):
            signal.signal(signum, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signum})
        os.kill(os.getpid(), signum)
        os._exit(128 + signum)
    return 125


def _reap_children(signaled: set[int]) -> bool:
    """Reap exited children and report whether any children remain."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return False
        if pid == 0:
            return True
        signaled.discard(pid)


def _direct_children() -> list[int]:
    parent = os.getpid()
    try:
        children = Path(f"/proc/self/task/{parent}/children").read_bytes()
        return [int(pid) for pid in children.split()]
    except OSError:
        # Some Linux kernels omit the optional per-task children file.
        pass

    pids = []
    parent_id = str(parent).encode()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            stat = (entry / "stat").read_bytes()
        except OSError:
            # Processes may disappear or be hidden from this user.
            continue
        # comm can contain spaces, parentheses and non-UTF-8 bytes.
        _, separator, tail = stat.rpartition(b")")
        fields = tail.split(maxsplit=2)
        if not separator or len(fields) < 2 or fields[1] != parent_id:
            continue
        pid = int(entry.name)
        # A mounted procfs may use another PID namespace. Confirm ownership
        # with the kernel without reaping a PID that we may still signal.
        try:
            os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            continue
        pids.append(pid)
    return pids


def _drain_descendants(watched: set[signal.Signals], term_grace: float, kill_wait: float) -> bool:
    signaled: set[int] = set()
    for signum, timeout in ((signal.SIGTERM, term_grace), (signal.SIGKILL, kill_wait)):
        signaled.clear()
        deadline = time.monotonic() + timeout
        while _reap_children(signaled):
            for pid in _direct_children():
                if pid in signaled:
                    continue
                # This guardian is their sole reaper. Child PIDs cannot
                # be recycled between the snapshot and these signals.
                try:
                    os.kill(pid, signum)
                except ProcessLookupError:
                    continue
                signaled.add(pid)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            received = signal.sigtimedwait(watched, min(0.05, remaining))
            if received is not None:
                if received.si_signo == signal.SIGUSR1:
                    _kill_group()
                if received.si_signo == signal.SIGTERM:
                    return False
        else:
            return True
    if _reap_children(signaled):
        raise TimeoutError("judge_descendant_cleanup_timeout")
    return True


def _guard(
    module: str, args: list[str], expected_parent: int, term_grace: float, kill_wait: float, cleanup_failure: Path
) -> int:
    if os.getpgrp() != os.getpid():
        raise RuntimeError("bootstrap_requires_a_new_process_group")
    watched = {signal.SIGUSR1, signal.SIGCHLD, signal.SIGTERM}
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
    _parent_death_signal(signal.SIGUSR1, expected_parent)
    _set_process_control(_PR_SET_CHILD_SUBREAPER, 1, "child_subreaper_setup_failed")
    guardian_pid = os.getpid()
    child_pid = os.fork()
    if child_pid == 0:
        _parent_death_signal(signal.SIGKILL, guardian_pid)
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        return _run_target(module, args)
    closing = False
    child_status: int | None = None
    while True:
        if os.getppid() != expected_parent:
            _kill_group()
        if child_status is None:
            pid, status = os.waitpid(child_pid, os.WNOHANG)
            if pid == child_pid:
                child_status = status
        if signal.SIGTERM in signal.sigpending():
            closing = True
        if child_status is not None and not closing:
            try:
                drained = _drain_descendants(watched, term_grace, kill_wait)
            except OSError:
                # Distinguish a failed drain from a target that exited by
                # SIGKILL. Kill our own group while we still own its ID.
                try:
                    cleanup_failure.touch()
                finally:
                    _kill_group()
            if drained and signal.SIGTERM not in signal.sigpending():
                return _propagate_status(child_status)
            closing = True
        # During supervisor TERM cleanup, hold the group leader/PID until its
        # final KILL, so an ignoring descendant cannot outlive a quick parent.
        received = signal.sigwaitinfo(watched)
        if received is None:
            continue
        if received.si_signo == signal.SIGUSR1:
            _kill_group()
        elif received.si_signo == signal.SIGTERM:
            closing = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--term-grace", type=float, required=True)
    parser.add_argument("--kill-wait", type=float, required=True)
    parser.add_argument("--cleanup-failure", type=Path, required=True)
    parser.add_argument("--development-no-parent-death-protection", action="store_true")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    if options.parent_pid <= 1 or os.getppid() != options.parent_pid:
        return 125
    args = options.args[1:] if options.args[:1] == ["--"] else options.args
    if sys.platform != "linux":
        if not options.development_no_parent_death_protection:
            return 125
        return _run_target(options.module, args)
    return _guard(
        options.module, args, options.parent_pid, options.term_grace, options.kill_wait, options.cleanup_failure
    )


if __name__ == "__main__":
    sys.exit(main())
