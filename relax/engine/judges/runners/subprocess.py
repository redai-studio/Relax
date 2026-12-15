# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Own CPU Python process groups, including cancellation during process spawn.

Create one ProcessSupervisor per owner/event loop and await close() when that
owner ends. Linux is required for production parent-death protection. The
explicit non-Linux flag exists only for development tests, not deployment.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4


BOOTSTRAP_MODULE = "relax.engine.judges.runners.process_bootstrap"


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    pid: int
    elapsed_seconds: float
    stdout_path: Path
    stderr_path: Path


class ProcessTimeoutError(TimeoutError):
    def __init__(self, result: ProcessResult) -> None:
        super().__init__("python_process_timeout")
        self.result = result


class ProcessLaunchError(RuntimeError):
    def __init__(self, stdout_path: Path, stderr_path: Path, cause_type: str) -> None:
        super().__init__("python_process_launch_failed")
        self.stdout_path = stdout_path
        self.stderr_path = stderr_path
        self.cause_type = cause_type

    def __reduce__(self) -> tuple[type[ProcessLaunchError], tuple[Path, Path, str], dict[str, Any]]:
        return type(self), (self.stdout_path, self.stderr_path, self.cause_type), self.__dict__.copy()


class ProcessCleanupError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("python_process_cleanup_failed")

    def __reduce__(self) -> tuple[type[ProcessCleanupError], tuple[()], dict[str, Any]]:
        return type(self), (), self.__dict__.copy()


@dataclass(eq=False)
class _Run:
    started: float
    stdout_path: Path
    stderr_path: Path
    process: asyncio.subprocess.Process | None = None
    spawn: asyncio.Task[Any] | None = None
    completion: asyncio.Task[Any] | None = None
    cleanup: asyncio.Task[Any] | None = None
    reap_timeout: tuple[Any, asyncio.Task[Any], int] | None = None

    @property
    def cleanup_failure(self) -> Path:
        return self.stderr_path.with_name("cleanup-failed")


def _positive_seconds(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("process_deadlines_must_be_positive_finite_seconds")
    return float(value)


async def _finish_despite_cancellation(task: asyncio.Task[Any]) -> tuple[Any, bool]:
    cancelled = False
    while True:
        try:
            return await asyncio.shield(task), cancelled
        except asyncio.CancelledError:
            if task.cancelled():
                raise ProcessCleanupError() from None
            cancelled = True


class ProcessSupervisor:
    def __init__(
        self,
        *,
        terminate_grace_seconds: float = 2.0,
        kill_wait_seconds: float = 5.0,
        allow_unsupported_platform: bool = False,
    ) -> None:
        if type(allow_unsupported_platform) is not bool:
            raise ValueError("development_platform_flag_must_be_boolean")
        if sys.platform != "linux" and not allow_unsupported_platform:
            raise RuntimeError("linux_parent_death_protection_required")
        if os.name != "posix":
            raise RuntimeError("posix_process_groups_required")
        self._grace = _positive_seconds(terminate_grace_seconds)
        self._kill_wait = _positive_seconds(kill_wait_seconds)
        self._development = allow_unsupported_platform
        self._runs: set[_Run] = set()
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None

    def _bind_loop(self) -> None:
        current = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not current:
            raise RuntimeError("process_supervisor_cannot_cross_event_loops")
        self._loop = current

    async def _spawn(self, run: _Run, command: list[str], cwd: Path, env: dict[str, str]) -> Any:
        with run.stdout_path.open("xb") as stdout, run.stderr_path.open("xb") as stderr:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=str(cwd), env=env, stdout=stdout, stderr=stderr, start_new_session=True
            )
            run.process = process
            return process

    async def _completion(self, run: _Run) -> int:
        process = await asyncio.shield(run.spawn)
        return await process.wait()

    @staticmethod
    def _signal_group(process: asyncio.subprocess.Process, signum: int) -> None:
        # start_new_session makes the child PID its own session/group ID. Never
        # target the caller's group or look up processes by executable/name.
        if sys.platform == "linux" and process.returncode is not None:
            return
        if process.pid <= 1 or process.pid == os.getpgrp():
            raise ProcessCleanupError()
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    async def _cleanup(self, run: _Run) -> None:
        try:
            process = await asyncio.shield(run.spawn)
        except asyncio.CancelledError as error:
            self._cleanup_diagnostic(run, "spawn_wait", error)
            raise
        except Exception:
            if run.completion is not None:
                await asyncio.gather(run.completion, return_exceptions=True)
            return
        stage = "send_sigterm"
        try:
            self._signal_group(process, signal.SIGTERM)
            # The Linux guardian holds its group identity until final KILL.
            stage = "terminate_grace"
            await asyncio.sleep(self._grace)
            stage = "send_sigkill"
            self._signal_group(process, signal.SIGKILL)
            binding = (process, run.completion, process.pid)
            stage = "reap_wait"
            try:
                await asyncio.wait_for(asyncio.shield(run.completion), timeout=self._kill_wait)
            except asyncio.TimeoutError as error:
                self._cleanup_diagnostic(run, stage, error)
                # Retry only reaping the original child, never signal its PID
                # again: it may have exited and the PID may have been reused.
                stage = "reap_wait_extension"
                try:
                    await asyncio.wait_for(asyncio.shield(binding[1]), timeout=self._kill_wait)
                except asyncio.TimeoutError as error:
                    run.reap_timeout = binding
                    self._cleanup_diagnostic(run, stage, error)
                    raise ProcessCleanupError() from None
                except asyncio.CancelledError as error:
                    self._cleanup_diagnostic(run, stage, error)
                    raise ProcessCleanupError() from None
                if not self._exit_confirmed(run, binding):
                    self._cleanup_diagnostic(run, "reap_exit_unconfirmed", ProcessCleanupError())
                    raise ProcessCleanupError()
            except asyncio.CancelledError as error:
                self._cleanup_diagnostic(run, stage, error)
                raise ProcessCleanupError() from None
        except BaseException as error:
            # Diagnostic failures must never replace the actual cleanup error.
            if not isinstance(error, ProcessCleanupError) or stage not in {"reap_wait", "reap_wait_extension"}:
                self._cleanup_diagnostic(run, stage, error)
            raise

    @staticmethod
    def _exit_confirmed(run: _Run, binding: tuple[Any, asyncio.Task[Any], int]) -> bool:
        process, completion, pid = binding
        return (
            run.process is process
            and run.completion is completion
            and run.spawn is not None
            and run.spawn.done()
            and not run.spawn.cancelled()
            and run.spawn.exception() is None
            and run.spawn.result() is process
            and process.pid == pid
            and type(process.returncode) is int
            and completion.done()
            and not completion.cancelled()
            and completion.exception() is None
            and completion.result() == process.returncode
        )

    @staticmethod
    def _cleanup_diagnostic(run: _Run, stage: str, error: BaseException) -> None:
        try:
            from relax.utils.logging_utils import get_logger

            process = run.process
            get_logger(__name__).warning(
                "Judge process cleanup stage=%s pid=%s returncode=%s exception_type=%s",
                stage,
                None if process is None else process.pid,
                None if process is None else process.returncode,
                type(error).__name__,
            )
        except BaseException:
            pass

    async def _confirm_late_exit(self, run: _Run) -> None:
        if run.reap_timeout is None or not self._exit_confirmed(run, run.reap_timeout):
            raise ProcessCleanupError()
        self._runs.discard(run)

    def _start_cleanup(self, run: _Run) -> asyncio.Task[Any]:
        if run.cleanup is None:
            run.cleanup = asyncio.create_task(self._cleanup(run))
        elif (
            run.cleanup.done()
            and not run.cleanup.cancelled()
            and isinstance(run.cleanup.exception(), ProcessCleanupError)
            and run.reap_timeout is not None
            and self._exit_confirmed(run, run.reap_timeout)
        ):
            # A later close may confirm cleanup; the original run_python caller
            # still owns its already-raised failure and must not accept a score.
            run.cleanup = asyncio.create_task(self._confirm_late_exit(run))
        return run.cleanup

    def _result(self, run: _Run) -> ProcessResult:
        if run.process is None or run.process.returncode is None:
            raise ProcessCleanupError()
        if run.process.returncode == -signal.SIGKILL and run.cleanup_failure.exists():
            raise ProcessCleanupError()
        return ProcessResult(
            run.process.returncode, run.process.pid, time.monotonic() - run.started, run.stdout_path, run.stderr_path
        )

    async def run_python(
        self,
        module: str,
        args: list[str],
        *,
        python: Path,
        cwd: Path,
        env: dict[str, str],
        timeout: float,
        output_dir: Path,
    ) -> ProcessResult:
        self._bind_loop()
        if self._closed:
            raise RuntimeError("process_supervisor_closed")
        if not isinstance(module, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module):
            raise ValueError("python_module_name_required")
        if type(args) is not list or any(not isinstance(arg, str) or "\0" in arg for arg in args):
            raise ValueError("python_arguments_must_be_strings")
        if type(env) is not dict or any(
            not isinstance(key, str)
            or not key
            or "=" in key
            or "\0" in key
            or not isinstance(value, str)
            or "\0" in value
            for key, value in env.items()
        ):
            raise ValueError("explicit_process_environment_required")
        deadline = _positive_seconds(timeout)
        # Do not resolve a venv Python symlink to the base interpreter: doing so
        # would discard the deliberately isolated environment's pyvenv.cfg.
        interpreter = Path(python).absolute()
        directory = Path(cwd).resolve(strict=True)
        if not interpreter.is_file() or not directory.is_dir():
            raise ValueError("python_interpreter_and_working_directory_required")
        job_dir = Path(output_dir).resolve() / f"process-{uuid4().hex}"
        job_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
        run = _Run(time.monotonic(), job_dir / "stdout.log", job_dir / "stderr.log")
        command = [
            str(interpreter),
            "-m",
            BOOTSTRAP_MODULE,
            "--parent-pid",
            str(os.getpid()),
            "--module",
            module,
            "--term-grace",
            str(self._grace),
            "--kill-wait",
            str(self._kill_wait),
            "--cleanup-failure",
            str(run.cleanup_failure),
        ]
        if self._development:
            command.append("--development-no-parent-death-protection")
        command.extend(["--", *args])
        # Register before either spawn or its first await. close/cancel_all can
        # therefore find a process even while create_subprocess_exec is pending.
        self._runs.add(run)
        run.spawn = asyncio.create_task(self._spawn(run, command, directory, dict(env)))
        run.completion = asyncio.create_task(self._completion(run))
        cleanup_complete = False
        try:
            try:
                await asyncio.wait_for(asyncio.shield(run.completion), timeout=deadline)
            except asyncio.TimeoutError:
                _, cancelled = await _finish_despite_cancellation(self._start_cleanup(run))
                cleanup_complete = True
                if cancelled:
                    raise asyncio.CancelledError()
                raise ProcessTimeoutError(self._result(run)) from None
            except asyncio.CancelledError:
                await _finish_despite_cancellation(self._start_cleanup(run))
                cleanup_complete = True
                raise
            except Exception as error:
                _, cancelled = await _finish_despite_cancellation(self._start_cleanup(run))
                cleanup_complete = True
                if cancelled:
                    raise asyncio.CancelledError() from None
                raise ProcessLaunchError(run.stdout_path, run.stderr_path, type(error).__name__) from None
            if run.cleanup is not None:
                _, cancelled = await _finish_despite_cancellation(run.cleanup)
                cleanup_complete = True
                if cancelled:
                    raise asyncio.CancelledError()
            return self._result(run)
        finally:
            clean = (
                run.cleanup is not None
                and run.cleanup.done()
                and not run.cleanup.cancelled()
                and run.cleanup.exception() is None
            )
            if run.cleanup is None or cleanup_complete or clean:
                self._runs.discard(run)

    async def cancel_all(self) -> None:
        """Stop the currently registered batch; future launches remain
        allowed."""
        self._bind_loop()
        pending = [self._start_cleanup(run) for run in tuple(self._runs)]
        if not pending:
            return

        async def finish() -> None:
            results = await asyncio.gather(*pending, return_exceptions=True)
            if any(isinstance(result, BaseException) for result in results):
                raise ProcessCleanupError()

        _, cancelled = await _finish_despite_cancellation(asyncio.create_task(finish()))
        if cancelled:
            raise asyncio.CancelledError()

    async def close(self) -> None:
        """Permanently reject new launches and finish cleanup despite
        cancellation."""
        self._bind_loop()
        self._closed = True
        await self.cancel_all()
