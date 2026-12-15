# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from __future__ import annotations

import asyncio
import ctypes
import json
import os
import signal
import sys
import tempfile
import time
import unittest
import venv
from pathlib import Path
from unittest.mock import patch

from relax.engine.judges.runners.subprocess import (
    ProcessCleanupError,
    ProcessLaunchError,
    ProcessSupervisor,
    ProcessTimeoutError,
)


_TARGET = """
import json,os,signal,subprocess,sys,time
from pathlib import Path
mode,ready=sys.argv[1:3]
if mode == 'prefix':
    print(json.dumps({'prefix':sys.prefix,'base_prefix':sys.base_prefix}))
elif mode == 'normal':
    print('PRIVATE stdout body')
    sys.stderr.write('PRIVATE stderr body\\n')
    sys.exit(int(sys.argv[3]))
elif mode in ('signal', 'kill'):
    os.kill(os.getpid(), signal.SIGTERM if mode == 'signal' else signal.SIGKILL)
elif mode in ('exit-tree', 'signal-tree'):
    worker = (
        "import ctypes, os, signal, time\\n"
        "ctypes.CDLL(None).prctl(15, b'worker (nested)', 0, 0, 0)\\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
        "descendant = os.fork()\\n"
        "if descendant:\\n"
        "    print(descendant, flush=True)\\n"
        "time.sleep(3600)\\n"
    )
    child = subprocess.Popen([sys.executable, '-c', worker], stdout=subprocess.PIPE, text=True)
    descendant = int(child.stdout.readline())
    Path(ready).write_text(json.dumps({
        'child': child.pid, 'descendant': descendant, 'group': os.getpgrp(),
    }))
    if mode == 'signal-tree':
        os.kill(os.getpid(), signal.SIGTERM)
else:
    child=None
    if mode == 'tree':
        child=subprocess.Popen([sys.executable,'-c',
            'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(3600)'])
    Path(ready).write_text(json.dumps({'target':os.getpid(),'group':os.getpgrp(),
                                     'child':child.pid if child else None}))
    print('PRIVATE timeout body',flush=True)
    time.sleep(3600)
"""

_OWNER = """
import asyncio,os,sys
from pathlib import Path
from relax.engine.judges.runners.subprocess import ProcessSupervisor
async def main():
    supervisor=ProcessSupervisor(terminate_grace_seconds=0.1)
    await supervisor.run_python('judge_test_target',['tree',sys.argv[1]],python=Path(sys.executable),
        cwd=Path.cwd(),env=dict(os.environ),timeout=3600,output_dir=Path(sys.argv[2]))
asyncio.run(main())
"""


def running(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if sys.platform == "linux":
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return False
        return state not in ("Z", "X")
    return True


class TestSupervisor(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        (self.root / "judge_test_target.py").write_text(_TARGET)
        (self.root / "judge_test_owner.py").write_text(_OWNER)
        implementation = Path(__file__).resolve().parents[4]
        self.env = dict(os.environ)
        self.env["PYTHONPATH"] = os.pathsep.join((str(self.root), str(implementation)))
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.supervisor = ProcessSupervisor(
            terminate_grace_seconds=0.1, kill_wait_seconds=3, allow_unsupported_platform=sys.platform != "linux"
        )
        self.owned_pids = set()
        self.subreaper_previous = None
        if sys.platform == "linux":
            # Adopt and reap only this test's orphaned descendants after the
            # intentional owner death, rather than relying on container PID 1.
            self.libc = ctypes.CDLL(None, use_errno=True)
            previous = ctypes.c_int()
            if self.libc.prctl(37, ctypes.byref(previous), 0, 0, 0) != 0:
                raise RuntimeError("test_subreaper_query_failed")
            self.subreaper_previous = previous.value
            if self.libc.prctl(36, 1, 0, 0, 0) != 0:
                raise RuntimeError("test_subreaper_setup_failed")

    async def asyncTearDown(self) -> None:
        await self.supervisor.close()
        for pid in self.owned_pids:
            if running(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if sys.platform == "linux":
            for pid in self.owned_pids:
                try:
                    await asyncio.to_thread(os.waitpid, pid, 0)
                except ChildProcessError:
                    pass
            if self.subreaper_previous is not None:
                self.libc.prctl(36, self.subreaper_previous, 0, 0, 0)
        self.directory.cleanup()

    def start(self, mode: str, *, timeout: float = 10, ready: Path | None = None, python: Path | None = None):
        ready = ready or self.root / f"{mode}.ready.json"
        args = [mode, str(ready)] + (["7"] if mode == "normal" else [])
        return asyncio.create_task(
            self.supervisor.run_python(
                "judge_test_target",
                args,
                python=python or Path(sys.executable),
                cwd=self.root,
                env=self.env,
                timeout=timeout,
                output_dir=self.root / "logs",
            )
        )

    async def ready(self, path: Path) -> dict:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if path.exists():
                try:
                    result = json.loads(path.read_text())
                except json.JSONDecodeError:
                    await asyncio.sleep(0.01)
                    continue
                self.owned_pids.update(pid for pid in result.values() if type(pid) is int)
                return result
            await asyncio.sleep(0.01)
        self.fail("child_ready_deadline_exceeded")

    async def assert_stopped(self, pids: dict) -> None:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and any(running(pid) for pid in pids.values()):
            await asyncio.sleep(0.02)
        self.assertFalse(any(running(pid) for pid in pids.values()), "owned descendant is still running")

    async def test_normal_exit_preserves_code_and_redirection(self) -> None:
        first = await self.start("normal")
        second = await self.start("normal")
        self.assertEqual(first.returncode, 7)
        self.assertEqual(second.returncode, 7)
        self.assertGreater(first.pid, 1)
        self.assertGreater(first.elapsed_seconds, 0)
        self.assertNotEqual(first.stdout_path.parent, second.stdout_path.parent)
        self.assertEqual(first.stdout_path.read_text(), "PRIVATE stdout body\n")
        self.assertEqual(first.stderr_path.read_text(), "PRIVATE stderr body\n")

    def restrict_proc_files(self, *names: str) -> None:
        # Apply the restriction in the newly started guardian interpreter.
        (self.root / "sitecustomize.py").write_text(
            "from pathlib import Path\n"
            "original_open = Path.open\n"
            "def restricted_open(path, *args, **kwargs):\n"
            f"    if path.name in {names!r} and str(path).startswith('/proc/'):\n"
            "        raise FileNotFoundError(path)\n"
            "    return original_open(path, *args, **kwargs)\n"
            "Path.open = restricted_open\n"
        )

    @unittest.skipUnless(sys.platform == "linux", "production guardian requires Linux")
    async def test_target_exit_reaps_term_resistant_descendant_and_preserves_status(self) -> None:
        await self.assert_tree_reaped()

    @unittest.skipUnless(sys.platform == "linux", "production guardian requires Linux")
    async def test_reaps_descendants_without_proc_children(self) -> None:
        self.restrict_proc_files("children")
        await self.assert_tree_reaped()

    @unittest.skipUnless(sys.platform == "linux", "production guardian requires Linux")
    async def test_unconfirmed_descendant_cleanup_fails_before_job_timeout(self) -> None:
        self.restrict_proc_files("children", "stat")
        path = self.root / "exit-tree.ready.json"
        task = self.start("exit-tree", ready=path)
        pids = await self.ready(path)
        with self.assertRaises(ProcessCleanupError):
            await task
        await self.assert_stopped(pids)

    async def assert_tree_reaped(self) -> None:
        for mode, returncode in (("exit-tree", 0), ("signal-tree", -signal.SIGTERM)):
            with self.subTest(mode=mode):
                path = self.root / f"{mode}.ready.json"
                task = self.start(mode, ready=path)
                pids = await self.ready(path)
                result = await task

                self.assertEqual(result.returncode, returncode)
                self.assertEqual(result.pid, pids["group"])
                for pid in (pids["child"], pids["descendant"]):
                    self.assertFalse(Path(f"/proc/{pid}").exists(), f"descendant {pid} still exists")

    async def test_target_signal_preserves_negative_returncode(self) -> None:
        result = await self.start("signal")
        self.assertEqual(result.returncode, -signal.SIGTERM)
        self.assertEqual((await self.start("kill")).returncode, -signal.SIGKILL)

    async def test_timeout_kills_ignoring_descendant_and_retains_result_without_body_in_exception(self) -> None:
        path = self.root / "tree.ready.json"
        task = self.start("tree", timeout=1.0, ready=path)
        pids = await self.ready(path)
        with self.assertRaises(ProcessTimeoutError) as caught:
            await task
        result = caught.exception.result
        self.assertLess(result.returncode, 0)
        self.assertEqual(result.pid, pids["group"])
        self.assertNotIn("PRIVATE", str(caught.exception))
        self.assertIn("PRIVATE timeout body", result.stdout_path.read_text())
        await self.assert_stopped(pids)

    async def test_repeated_caller_cancellation_waits_for_entire_group_cleanup(self) -> None:
        path = self.root / "tree.ready.json"
        task = self.start("tree", ready=path)
        pids = await self.ready(path)
        task.cancel()
        await asyncio.sleep(0.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.assert_stopped(pids)

    async def test_cancellation_during_spawn_return_registration_race_has_no_leaked_process(self) -> None:
        original = asyncio.create_subprocess_exec
        spawned, release = asyncio.Event(), asyncio.Event()
        processes = []

        async def delayed_return(*args, **kwargs):
            process = await original(*args, **kwargs)
            processes.append(process)
            spawned.set()
            await release.wait()
            return process

        path = self.root / "tree.ready.json"
        with patch("asyncio.create_subprocess_exec", side_effect=delayed_return):
            task = self.start("tree", ready=path)
            await asyncio.wait_for(spawned.wait(), 5)
            pids = await self.ready(path)
            task.cancel()
            await asyncio.sleep(0.03)
            task.cancel()
            self.assertFalse(task.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNotNone(processes[0].returncode)
        await self.assert_stopped(pids)

    async def test_close_during_spawn_is_idempotent_and_waits_for_registration(self) -> None:
        original = asyncio.create_subprocess_exec
        spawned, release = asyncio.Event(), asyncio.Event()

        async def delayed_return(*args, **kwargs):
            process = await original(*args, **kwargs)
            spawned.set()
            await release.wait()
            return process

        path = self.root / "sleep.ready.json"
        with patch("asyncio.create_subprocess_exec", side_effect=delayed_return):
            task = self.start("sleep", ready=path)
            await asyncio.wait_for(spawned.wait(), 5)
            pids = await self.ready(path)
            first = asyncio.create_task(self.supervisor.close())
            second = asyncio.create_task(self.supervisor.close())
            await asyncio.sleep(0.02)
            first.cancel()
            self.assertFalse(second.done())
            release.set()
            outcomes = await asyncio.gather(first, second, return_exceptions=True)
            self.assertIsInstance(outcomes[0], asyncio.CancelledError)
            self.assertIsNone(outcomes[1])
            self.assertLess((await task).returncode, 0)
        await self.assert_stopped(pids)
        with self.assertRaisesRegex(RuntimeError, "process_supervisor_closed"):
            await self.start("normal")

    async def test_cancel_all_cleans_concurrent_jobs_and_allows_a_new_batch(self) -> None:
        paths = [self.root / f"tree-{index}.ready.json" for index in range(2)]
        tasks = [self.start("tree", ready=path) for path in paths]
        pids = [await self.ready(path) for path in paths]
        await asyncio.gather(self.supervisor.cancel_all(), self.supervisor.cancel_all())
        results = await asyncio.gather(*tasks)
        self.assertTrue(all(result.returncode < 0 for result in results))
        for group in pids:
            await self.assert_stopped(group)
        self.assertEqual((await self.start("normal")).returncode, 7)

    async def test_cleanup_never_kills_an_unrelated_owned_fixture_group(self) -> None:
        unrelated = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time;time.sleep(3600)", start_new_session=True
        )
        try:
            path = self.root / "sleep.ready.json"
            task = self.start("sleep", ready=path)
            pids = await self.ready(path)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await self.assert_stopped(pids)
            self.assertIsNone(unrelated.returncode)
            self.assertTrue(running(unrelated.pid))
        finally:
            unrelated.kill()
            await unrelated.wait()

    async def test_venv_interpreter_symlink_is_preserved_and_uses_its_own_prefix(self) -> None:
        environment = self.root / "isolated-python"
        await asyncio.to_thread(venv.EnvBuilder(with_pip=False, symlinks=True).create, environment)
        interpreter = environment / "bin/python"
        self.assertTrue(interpreter.is_symlink())
        result = await self.start("prefix", python=interpreter)
        self.assertEqual(result.returncode, 0)
        prefix = json.loads(result.stdout_path.read_text())
        self.assertEqual(Path(prefix["prefix"]).resolve(), environment.resolve())
        self.assertNotEqual(prefix["prefix"], prefix["base_prefix"])

    async def test_spawn_failure_has_fixed_message_and_no_unretrieved_process(self) -> None:
        interpreter = self.root / "not-an-executable"
        interpreter.write_text("PRIVATE invalid executable")
        with self.assertRaises(ProcessLaunchError) as caught:
            await self.start("normal", python=interpreter)
        self.assertEqual(str(caught.exception), "python_process_launch_failed")
        self.assertNotIn("PRIVATE", str(caught.exception))
        await self.supervisor.close()

    @unittest.skipUnless(sys.platform == "linux", "production PDEATHSIG guardian requires Linux")
    async def test_parent_death_kills_guardian_target_and_ignoring_descendant(self) -> None:
        path = self.root / "owner-tree.ready.json"
        owner = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "judge_test_owner",
            str(path),
            str(self.root / "owner-logs"),
            cwd=self.root,
            env=self.env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            pids = await self.ready(path)
            owner.kill()
            await owner.wait()
            await self.assert_stopped(pids)
        finally:
            if owner.returncode is None:
                owner.kill()
                await owner.wait()

    async def test_non_linux_production_requires_explicit_development_flag(self) -> None:
        with patch("relax.engine.judges.runners.subprocess.sys.platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "linux_parent_death_protection_required"):
                ProcessSupervisor()
            development = ProcessSupervisor(allow_unsupported_platform=True)
            await development.close()


if __name__ == "__main__":
    unittest.main()
