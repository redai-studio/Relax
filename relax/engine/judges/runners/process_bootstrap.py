# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Linux parent-death guardian for one supervised Python module.

The guardian is a fresh process-group leader. Only its forked child runs user
code. A blocked parent-death signal wakes the otherwise idle guardian and kills
the whole owned group, even if user Python code is blocked in a native call.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import runpy
import signal
import sys
from typing import Any


_PR_SET_PDEATHSIG = 1


def _parent_death_signal(signum: int, expected_parent: int) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    library.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    library.prctl.restype = ctypes.c_int
    if library.prctl(_PR_SET_PDEATHSIG, signum, 0, 0, 0) != 0:
        raise RuntimeError("parent_death_protection_setup_failed")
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


def _guard(module: str, args: list[str], expected_parent: int) -> int:
    if os.getpgrp() != os.getpid():
        raise RuntimeError("bootstrap_requires_a_new_process_group")
    watched = {signal.SIGUSR1, signal.SIGCHLD, signal.SIGTERM}
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
    _parent_death_signal(signal.SIGUSR1, expected_parent)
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
            return _propagate_status(child_status)
        # During supervisor TERM cleanup, hold the group leader/PID until its
        # final KILL, so an ignoring descendant cannot outlive a quick parent.
        received: Any = signal.sigwaitinfo(watched)
        if received.si_signo == signal.SIGUSR1:
            _kill_group()
        elif received.si_signo == signal.SIGTERM:
            closing = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--module", required=True)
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
    return _guard(options.module, args, options.parent_pid)


if __name__ == "__main__":
    sys.exit(main())
