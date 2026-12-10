# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Linux subreaper regression with real local processes and Unix transport."""

import asyncio
import json
import os
import shlex
import shutil
import signal
import sys
from pathlib import Path

import pytest

from relax.agentic.runner import ipc


pytestmark = [pytest.mark.asyncio, pytest.mark.skipif(sys.platform != "linux", reason="requires Linux subreaper")]


async def eventually(predicate):
    async with asyncio.timeout(10):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("exit_mode", ["normal", "terminate", "nonzero"])
async def test_root_exit_returns_before_detached_descendant_cleanup(tmp_path, exit_mode):
    ready, release = tmp_path / "ready", tmp_path / "release"
    child_code = f"""import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(ready)!r}).write_text(str(os.getpid()))
while not Path({str(release)!r}).exists():
    time.sleep(0.01)
"""
    root_code = (
        "import json,os,signal,subprocess,sys,time;from pathlib import Path;"
        f"subprocess.Popen([sys.executable,'-c',{child_code!r}],start_new_session=True);"
        "signal.signal(signal.SIGTERM,lambda *_:sys.exit(0));"
        f"\nwhile not Path({str(ready)!r}).exists(): time.sleep(0.01)\n"
        "Path(os.environ['RELAX_OUTPUT_JSON']).write_text(json.dumps({'reward':1}));"
    )
    root_code += (
        "\nwhile True: time.sleep(0.01)\n"
        if exit_mode == "terminate"
        else (f"sys.exit({7 if exit_mode == 'nonzero' else 0})")
    )
    handlers = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            await ipc._handle_launcher_client(reader, writer)
        finally:
            handlers.discard(task)

    socket_path = str(tmp_path / "launcher.sock")
    server = await asyncio.start_unix_server(handle, path=socket_path)
    process = ipc.ManagedAgentProcess(
        ipc.LauncherClient(socket_path),
        ipc.ManagedCommandAppSpec(
            command=f"{shlex.quote(sys.executable)} -c {shlex.quote(root_code)}", cwd=str(tmp_path)
        ),
        ipc.SessionInput(session_id="s", group_id="g", rollout_mode="train"),
    )
    child_pid = None
    try:
        await eventually(ready.exists)
        child_pid = int(ready.read_text())
        if exit_mode == "terminate":
            await asyncio.wait_for(process.terminate_and_join(), 10)
        elif exit_mode == "nonzero":
            with pytest.raises(ipc.AgentExecutionError) as caught:
                await asyncio.wait_for(process.wait(), 10)
            assert caught.value.reason_code == "agent_exit_nonzero"
        else:
            await asyncio.wait_for(process.wait(), 10)
            assert process.output.reward == 1
        os.kill(child_pid, 0)
        assert not release.exists()
        release.touch()
        await eventually(lambda: not Path(f"/proc/{child_pid}").exists())
        await eventually(lambda: not handlers)
    finally:
        release.touch()
        server.close()
        await server.wait_closed()
        if child_pid is not None and Path(f"/proc/{child_pid}").exists():
            os.kill(child_pid, signal.SIGKILL)
        if handlers:
            await asyncio.wait(tuple(handlers), timeout=10)


@pytest.mark.parametrize("receipt", ["released", "unknown", "wrong_nonce", "missing"])
async def test_resource_release_confirmation_controls_session_directory_gc(tmp_path, receipt):
    location = tmp_path / "session-directory"
    root_code = (
        "import json,os;from pathlib import Path;"
        f"Path({str(location)!r}).write_text(os.environ['RELAX_SESSION_IO_DIR']);"
        "Path(os.environ['RELAX_OUTPUT_JSON']).write_text(json.dumps({'reward':1}));"
    )
    if receipt != "missing":
        nonce = repr("wrong-nonce") if receipt == "wrong_nonce" else "os.environ['RELAX_RESOURCE_RELEASE_NONCE']"
        root_code += (
            "proof={'schema':1,'session_id':os.environ['RELAX_SESSION_ID'],"
            f"'nonce':{nonce},"
            f"'status':{'released' if receipt == 'wrong_nonce' else receipt!r}}};"
            "Path(os.environ['RELAX_RESOURCE_RELEASE_PATH']).write_text(json.dumps(proof));"
        )
    handlers = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            await ipc._handle_launcher_client(reader, writer)
        finally:
            handlers.discard(task)

    server = await asyncio.start_unix_server(handle, path=str(tmp_path / "private.sock"))
    process = ipc.ManagedAgentProcess(
        ipc.LauncherClient(str(tmp_path / "private.sock")),
        ipc.ManagedCommandAppSpec(
            command=f"{shlex.quote(sys.executable)} -c {shlex.quote(root_code)}", cwd=str(tmp_path)
        ),
        ipc.SessionInput(session_id="receipt-session", group_id="g", rollout_mode="train"),
        require_resource_release=True,
    )
    session_dir = None
    try:
        await asyncio.wait_for(process.wait(), 10)
        session_dir = Path(location.read_text())
        await asyncio.wait_for(process.wait_resource_release(), 10)
        await eventually(lambda: not handlers)
        assert process.output.reward == 1
        assert process.resource_released is (receipt == "released")
        assert session_dir.exists() is (receipt != "released")
        if receipt not in {"released", "missing"}:
            proof = json.loads((session_dir / "task-resource-release.json").read_text())
            assert proof["status"] == ("released" if receipt == "wrong_nonce" else receipt)
    finally:
        await asyncio.wait_for(process.terminate_and_join(), 10)
        server.close()
        await server.wait_closed()
        if handlers:
            await asyncio.wait(tuple(handlers), timeout=10)
        if session_dir is not None:
            shutil.rmtree(session_dir, ignore_errors=True)


@pytest.mark.parametrize("acknowledge", [False, True])
async def test_owner_ack_controls_receipt_gc_after_root_exit(tmp_path, acknowledge):
    session_dir = tmp_path / "relax-agentic-command-disconnected"
    session_dir.mkdir()
    release_path = session_dir / "task-resource-release.json"
    release_path.write_text(json.dumps({"schema": 1, "session_id": "s", "nonce": "n", "status": "released"}))
    handlers = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            await ipc._handle_launcher_client(reader, writer)
        finally:
            handlers.discard(task)

    socket_path = str(tmp_path / "private.sock")
    server = await asyncio.start_unix_server(handle, path=socket_path)
    process = None
    try:
        process = await ipc.LauncherClient(socket_path).launch(
            command=f"{shlex.quote(sys.executable)} -c pass",
            cwd=str(tmp_path),
            env={**os.environ, "RELAX_REQUIRE_RESOURCE_RELEASE": "1"},
            log_path=str(session_dir / "command.log"),
            session_dir=str(session_dir),
        )
        assert await asyncio.wait_for(process.wait_closed(), 10)
        if acknowledge:
            # A termination control can race root exit and precede the ACK.
            for _ in range(3):
                await ipc._write_launcher_message(process._writer, {"op": "terminate"})
            await process.acknowledge_resource_release()
        await process.close()
        await eventually(lambda: not handlers)
        assert release_path.exists() is (not acknowledge)
    finally:
        if process is not None:
            await process.close()
        server.close()
        await server.wait_closed()
        if handlers:
            await asyncio.wait(tuple(handlers), timeout=10)


@pytest.mark.parametrize("proof", ["released", "unknown", "wrong_nonce"])
async def test_pool_recovers_release_after_launcher_gc_and_owner_crash(tmp_path, proof):
    from examples.claude_code_harbor.session_pool import SessionPool

    cache, location = tmp_path / "cache", tmp_path / "session-location"
    root_code = f"""
import asyncio, json, os
from pathlib import Path
from examples.claude_code_harbor.session_pool import SessionPool
from examples.claude_code_harbor.resource_release import ResourceReleaseGuard

async def run():
    directory = Path(os.environ["RELAX_SESSION_IO_DIR"])
    Path({str(location)!r}).write_text(str(directory))
    pool = SessionPool(Path({str(cache)!r}), "launcher-crash", 1)
    async with pool.acquire(os.environ["RELAX_SESSION_ID"], directory, asyncio.Event()) as lease:
        os.environ.update(lease.arm())
        guard = ResourceReleaseGuard()
        if {proof!r} == "unknown":
            guard.before_start()
        guard.finish()
        if {proof!r} == "wrong_nonce":
            for key in ("RELAX_RESOURCE_RELEASE_PATH", "HARBOR_SESSION_POOL_RELEASE_PATH"):
                path = Path(os.environ[key])
                data = json.loads(path.read_text())
                data["nonce"] = "different-owner"
                path.write_text(json.dumps(data))
        Path(os.environ["RELAX_OUTPUT_JSON"]).write_text(json.dumps({{"reward": 1}}))
        # Crash after publishing proof, before the pool persists removal of its debit.
        os._exit(0)
asyncio.run(run())
"""
    handlers = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            await ipc._handle_launcher_client(reader, writer)
        finally:
            handlers.discard(task)

    socket_path = str(tmp_path / "pool.sock")
    server = await asyncio.start_unix_server(handle, path=socket_path)
    process = ipc.ManagedAgentProcess(
        ipc.LauncherClient(socket_path),
        ipc.ManagedCommandAppSpec(
            command=f"{shlex.quote(sys.executable)} -c {shlex.quote(root_code)}", cwd=str(tmp_path)
        ),
        ipc.SessionInput(session_id="crashed-owner", group_id="g", rollout_mode="train"),
        require_resource_release=True,
    )
    session_dir = None
    try:
        await asyncio.wait_for(process.wait(), 15)
        await asyncio.wait_for(process.wait_resource_release(), 10)
        await eventually(lambda: not handlers)
        session_dir = Path(location.read_text())
        assert process.resource_released is (proof == "released")
        assert session_dir.exists() is (proof != "released")
        pool = SessionPool(cache, "launcher-crash", 1)
        if proof == "released":
            async with asyncio.timeout(2):
                async with pool.acquire("replacement", tmp_path, asyncio.Event()):
                    pass
            assert not list(pool.directory.glob("release-*.json"))
        else:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.5):
                    async with pool.acquire("replacement", tmp_path, asyncio.Event()):
                        pytest.fail("unknown or mismatched proof released physical capacity")
    finally:
        await asyncio.wait_for(process.terminate_and_join(), 10)
        server.close()
        await server.wait_closed()
        if handlers:
            await asyncio.wait(tuple(handlers), timeout=10)
        if session_dir is not None:
            shutil.rmtree(session_dir, ignore_errors=True)


@pytest.mark.parametrize("phase", ["queue", "startup", "first_ir", "foreign_grant"])
async def test_first_ir_deadline_distinguishes_slot_queue_and_actual_startup(tmp_path, phase):
    ready = tmp_path / "agent-ready"
    root_code = "import json,os,time;from pathlib import Path;"
    nonce = "'another-execution'" if phase == "foreign_grant" else "os.environ['RELAX_AGENT_STARTUP_NONCE']"
    reported_phase = "queued" if phase == "queue" else "acquired"
    root_code += (
        "p=Path(os.environ['RELAX_AGENT_STARTUP_READY_PATH']);"
        "marker={'session_id':os.environ['RELAX_SESSION_ID'],"
        f"'nonce':{nonce},'phase':{reported_phase!r},'at_monotonic':time.monotonic()}};"
        "q=p.with_suffix('.tmp');q.write_text(json.dumps(marker));q.replace(p);"
    )
    root_code += f"Path({str(ready)!r}).touch();\nwhile True: time.sleep(0.01)\n"
    handlers = set()

    async def handle(reader, writer):
        task = asyncio.current_task()
        handlers.add(task)
        try:
            await ipc._handle_launcher_client(reader, writer)
        finally:
            handlers.discard(task)

    socket_path = str(tmp_path / "launcher.sock")
    server = await asyncio.start_unix_server(handle, path=socket_path)
    process = ipc.ManagedAgentProcess(
        ipc.LauncherClient(socket_path),
        ipc.ManagedCommandAppSpec(
            command=f"{shlex.quote(sys.executable)} -c {shlex.quote(root_code)}",
            cwd=str(tmp_path),
        ),
        ipc.SessionInput(session_id="startup-budget", group_id="g", rollout_mode="train"),
    )
    waiter = None
    try:
        await eventually(ready.exists)
        first_ir = asyncio.Event()
        waiter = asyncio.create_task(
            process.wait_for_first_ir(
                first_ir,
                queue_timeout_s=0.1 if phase in ("queue", "first_ir") else 2,
                startup_timeout_s=0.1 if phase == "startup" else 2,
            )
        )
        if phase == "first_ir":
            # The former queue deadline must not kill startup after a valid grant.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiter), 0.25)
            first_ir.set()
            await asyncio.wait_for(waiter, 1)
        elif phase == "foreign_grant":
            with pytest.raises(ipc.LauncherProtocolError, match="identity differs"):
                await asyncio.wait_for(waiter, 1)
        else:
            with pytest.raises(ipc.AgentExecutionError) as caught:
                await asyncio.wait_for(waiter, 1)
            expected = "agent_slot_queue_timeout" if phase == "queue" else "agent_startup_timeout"
            assert caught.value.reason_code == expected
    finally:
        if waiter is not None:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        await asyncio.wait_for(process.terminate_and_join(), 10)
        server.close()
        await server.wait_closed()
        if handlers:
            await asyncio.wait_for(asyncio.gather(*tuple(handlers)), 10)
