# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Real-process slot admission; Harbor execution is the external boundary."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.claude_code_harbor.resource_release import ResourceReleaseGuard
from examples.claude_code_harbor.session_pool import SessionPool


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Harbor slots use Linux process identities and flock")


def _worker(cache: str, session_root: str, session_id: str, capacity: int, connection, proof: str) -> None:
    for key in ("RELAX_REQUIRE_RESOURCE_RELEASE", "RELAX_RESOURCE_RELEASE_PATH", "RELAX_RESOURCE_RELEASE_NONCE"):
        os.environ.pop(key, None)
    os.environ["RELAX_SESSION_ID"] = session_id
    root = Path(session_root) / session_id
    root.mkdir(parents=True)

    async def execute() -> None:
        pool = SessionPool(Path(cache), "controlled-run", capacity)
        stop = asyncio.Event()
        finish = asyncio.Event()

        async def listen() -> None:
            command = await asyncio.to_thread(connection.recv)
            if command == "cancel":
                stop.set()
            else:
                assert command == "release"
                finish.set()

        control = asyncio.create_task(listen())
        # A full pool reaches its first await only after registering this waiter.
        asyncio.get_running_loop().call_soon(connection.send, ("ready", session_id))
        try:
            async with pool.acquire(session_id, root, stop) as lease:
                os.environ.update(lease.arm())
                guard = ResourceReleaseGuard()
                if proof == "unknown":
                    guard.before_start()
                connection.send(("acquired", session_id))
                await finish.wait()
                # Real producer, never-started external task: no sandbox was allocated.
                guard.finish()
                if proof == "wrong_nonce":
                    import json

                    for key in ("RELAX_RESOURCE_RELEASE_PATH", "HARBOR_SESSION_POOL_RELEASE_PATH"):
                        path = Path(os.environ[key])
                        receipt = json.loads(path.read_text())
                        receipt["nonce"] = "another-attempt"
                        path.write_text(json.dumps(receipt))
        except asyncio.CancelledError:
            connection.send(("cancelled", session_id))
        finally:
            await control
            connection.send(("done", session_id))

    asyncio.run(execute())


def test_session_resource_guard_handoff_cannot_release_an_unconfirmed_attempt(tmp_path, monkeypatch):
    from examples.claude_code_harbor.resource_release import session_resource_release

    path = tmp_path / "resource.json"
    monkeypatch.setenv("RELAX_REQUIRE_RESOURCE_RELEASE", "1")
    monkeypatch.setenv("RELAX_RESOURCE_RELEASE_PATH", str(path))
    monkeypatch.setenv("RELAX_RESOURCE_RELEASE_NONCE", "owned-attempt")
    monkeypatch.setenv("RELAX_SESSION_ID", "owned")
    with pytest.raises(RuntimeError, match="controlled startup failure"):
        with session_resource_release():
            guard = ResourceReleaseGuard.for_environment()
            with pytest.raises(RuntimeError, match="exactly one Environment"):
                ResourceReleaseGuard.for_environment()
            guard.before_start()
            raise RuntimeError("controlled startup failure")
    assert json.loads(path.read_text())["status"] == "unknown"


@pytest.fixture
def workers(tmp_path):
    processes = []
    ctx = multiprocessing.get_context("spawn")

    def start(session_id: str, capacity: int = 1, proof: str = "released", wrapper: bool = False):
        parent, child = ctx.Pipe()
        process = ctx.Process(
            target=_wrapper_waiter if wrapper else _worker,
            args=(str(tmp_path / "cache"), str(tmp_path / "sessions"), session_id, capacity, child, proof),
        )
        process.start()
        child.close()
        processes.append((process, parent))
        return process, parent

    yield start
    for process, connection in processes:
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        assert not process.is_alive()
        connection.close()


def _until(connection, expected: str, timeout: float = 8) -> None:
    while True:
        assert connection.poll(timeout), f"worker did not report {expected}"
        kind, _session_id = connection.recv()
        if kind == expected:
            return
        assert kind == "ready", (kind, expected)


def _release(worker) -> None:
    process, connection = worker
    connection.send("release")
    _until(connection, "done")
    process.join(timeout=5)
    assert process.exitcode == 0


def test_finished_member_releases_slot_before_sibling_group_finishes(workers):
    short = workers("group-a.member-0", capacity=2)
    tail = workers("group-a.member-1", capacity=2)
    _until(short[1], "acquired")
    _until(tail[1], "acquired")
    replacement = workers("group-b.member-0", capacity=2)
    _until(replacement[1], "ready")
    assert not replacement[1].poll(0.6), "more than two physical Sessions ran"
    _release(short)
    _until(replacement[1], "acquired")
    assert tail[0].is_alive(), "replacement must run before the old Group finishes"
    _release(replacement)
    _release(tail)


def test_cancelled_fifo_waiter_does_not_take_next_slot(workers):
    active = workers("active")
    _until(active[1], "acquired")
    cancelled = workers("cancelled")
    _until(cancelled[1], "ready")
    next_worker = workers("next")
    _until(next_worker[1], "ready")
    cancelled[1].send("cancel")
    _until(cancelled[1], "cancelled")
    _until(cancelled[1], "done")
    cancelled[0].join(timeout=5)
    assert cancelled[0].exitcode == 0
    assert not next_worker[1].poll(0.6)
    _release(active)
    _until(next_worker[1], "acquired")
    _release(next_worker)


def test_dead_queued_process_does_not_block_fifo(workers):
    active = workers("active")
    _until(active[1], "acquired")
    dead = workers("dead-waiter")
    _until(dead[1], "ready")
    dead[0].kill()
    dead[0].join(timeout=5)
    assert dead[0].exitcode == -signal.SIGKILL
    replacement = workers("replacement")
    _until(replacement[1], "ready")
    _release(active)
    _until(replacement[1], "acquired")
    _release(replacement)


@pytest.mark.parametrize("proof", ["unknown", "wrong_nonce"])
def test_unconfirmed_or_mismatched_release_keeps_physical_debit(workers, proof):
    original = workers("original", proof=proof)
    _until(original[1], "acquired")
    _release(original)
    blocked = workers("blocked")
    _until(blocked[1], "ready")
    assert not blocked[1].poll(0.8), "unconfirmed resources were counted as free"
    blocked[1].send("cancel")
    _until(blocked[1], "cancelled")
    _until(blocked[1], "done")


def test_killed_active_owner_is_not_release_proof(workers):
    original = workers("original")
    _until(original[1], "acquired")
    original[0].kill()
    original[0].join(timeout=5)
    assert original[0].exitcode == -signal.SIGKILL
    blocked = workers("blocked")
    _until(blocked[1], "ready")
    assert not blocked[1].poll(0.8), "process death must not imply sandbox release"
    blocked[1].send("cancel")
    _until(blocked[1], "cancelled")
    _until(blocked[1], "done")


def test_conflicting_capacity_cannot_expand_existing_pool(tmp_path):
    SessionPool(tmp_path, "same-run", 1)
    with pytest.raises(RuntimeError, match="capacity differs"):
        SessionPool(tmp_path, "same-run", 2)


def test_wrapper_uses_pool_and_restores_resource_environment(tmp_path, monkeypatch):
    from examples.claude_code_harbor.session_command import main_async

    monkeypatch.setenv("HARBOR_SESSION_CAPACITY_PER_NODE", "1")
    monkeypatch.setenv("HARBOR_SESSION_POOL_SCOPE", "wrapper-run")
    monkeypatch.setenv("HARBOR_SIF_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("RELAX_SESSION_ID", "wrapped")
    monkeypatch.setenv("RELAX_SESSION_IO_DIR", str(tmp_path))
    for key in ("RELAX_REQUIRE_RESOURCE_RELEASE", "RELAX_RESOURCE_RELEASE_PATH", "RELAX_RESOURCE_RELEASE_NONCE"):
        monkeypatch.delenv(key, raising=False)

    startup_marker = tmp_path / "startup-ready.json"
    monkeypatch.setenv("RELAX_AGENT_STARTUP_READY_PATH", str(startup_marker))
    monkeypatch.setenv("RELAX_AGENT_STARTUP_NONCE", "this-execution")
    called = []

    async def external_agent() -> None:
        marker = json.loads(startup_marker.read_text())
        assert marker["session_id"] == "wrapped"
        assert marker["nonce"] == "this-execution"
        assert marker["phase"] == "acquired"
        assert marker["at_monotonic"] > 0
        assert os.environ["RELAX_REQUIRE_RESOURCE_RELEASE"] == "1"
        called.append(os.environ["RELAX_SESSION_ID"])
        ResourceReleaseGuard().finish()

    monkeypatch.setitem(sys.modules, "examples.claude_code_harbor.agent", SimpleNamespace(main_async=external_agent))
    asyncio.run(main_async())
    assert called == ["wrapped"]
    assert "RELAX_REQUIRE_RESOURCE_RELEASE" not in os.environ
    assert "RELAX_RESOURCE_RELEASE_PATH" not in os.environ

    async def reuse() -> None:
        pool = SessionPool.from_environment()
        assert pool is not None
        async with pool.acquire("next", tmp_path, asyncio.Event()):
            pass

    asyncio.run(reuse())


def test_wrapper_disabled_preserves_original_agent_path(monkeypatch):
    from examples.claude_code_harbor.session_command import main_async

    monkeypatch.setenv("HARBOR_SESSION_CAPACITY_PER_NODE", "0")
    monkeypatch.delenv("HARBOR_SIF_CACHE_ROOT", raising=False)
    called = []

    async def external_agent() -> None:
        called.append(True)

    monkeypatch.setitem(sys.modules, "examples.claude_code_harbor.agent", SimpleNamespace(main_async=external_agent))
    asyncio.run(main_async())
    assert called == [True]


def test_wrapper_releases_slot_when_agent_admission_rejects_before_environment(tmp_path, monkeypatch):
    from examples.claude_code_harbor import agent
    from examples.claude_code_harbor.node_admission import NodeAdmissionRejectedError
    from examples.claude_code_harbor.session_command import main_async

    input_path = tmp_path / "input.json"
    input_path.write_text('{"metadata":{"harbor":{"task":"rejected-task"}}}')
    environment = {
        "HARBOR_SESSION_CAPACITY_PER_NODE": "1",
        "HARBOR_SESSION_POOL_SCOPE": "rejected-start",
        "HARBOR_SIF_CACHE_ROOT": str(tmp_path / "cache"),
        "HARBOR_TASK_ROOT": str(tmp_path),
        "RELAX_SESSION_ID": "rejected",
        "RELAX_SESSION_IO_DIR": str(tmp_path),
        "RELAX_INPUT_JSON": str(input_path),
        "RELAX_OUTPUT_JSON": str(tmp_path / "output.json"),
        "RELAX_ROLLOUT_MODE": "train",
        "RELAX_REQUIRE_RESOURCE_RELEASE": "1",
        "RELAX_RESOURCE_RELEASE_PATH": str(tmp_path / "resource.json"),
        "RELAX_RESOURCE_RELEASE_NONCE": "rejected-start-nonce",
    }
    for key, value in environment.items():
        monkeypatch.setenv(key, value)

    def reject(**_kwargs):
        raise NodeAdmissionRejectedError("controlled admission rejection")

    monkeypatch.setattr(agent, "check_node_admission", reject)

    async def execute():
        with pytest.raises(NodeAdmissionRejectedError, match="controlled admission rejection"):
            await main_async()
        pool = SessionPool.from_environment()
        async with asyncio.timeout(1):
            async with pool.acquire("replacement", tmp_path, asyncio.Event()):
                pass

    asyncio.run(execute())


def _wrapper_waiter(cache: str, session_root: str, session_id: str, capacity: int, connection, proof: str) -> None:
    from examples.claude_code_harbor.session_command import main_async

    os.environ.update(
        HARBOR_SESSION_CAPACITY_PER_NODE=str(capacity),
        HARBOR_SESSION_POOL_SCOPE="controlled-run",
        HARBOR_SIF_CACHE_ROOT=cache,
        RELAX_SESSION_ID=session_id,
        RELAX_SESSION_IO_DIR=session_root,
    )
    for key in ("RELAX_REQUIRE_RESOURCE_RELEASE", "RELAX_RESOURCE_RELEASE_PATH", "RELAX_RESOURCE_RELEASE_NONCE"):
        os.environ.pop(key, None)

    async def run() -> None:
        asyncio.get_running_loop().call_soon(connection.send, ("ready", session_id))
        try:
            await main_async()
        except asyncio.CancelledError:
            connection.send(("cancelled", session_id))
        connection.send(("done", session_id))

    asyncio.run(run())


def test_fifo_does_not_let_later_session_overtake(workers):
    active = workers("active")
    _until(active[1], "acquired")
    first = workers("first")
    _until(first[1], "ready")
    second = workers("second")
    _until(second[1], "ready")
    _release(active)
    _until(first[1], "acquired")
    assert not second[1].poll(0.6), "a later Session bypassed the live FIFO head"
    _release(first)
    _until(second[1], "acquired")
    _release(second)


def test_wrapper_sigterm_while_queued_cancels_without_starting_trial(workers):
    active = workers("active")
    _until(active[1], "acquired")
    queued = workers("queued-wrapper", wrapper=True)
    _until(queued[1], "ready")
    os.kill(queued[0].pid, signal.SIGTERM)
    _until(queued[1], "cancelled")
    _until(queued[1], "done")
    queued[0].join(timeout=5)
    assert queued[0].exitcode == 0
    _release(active)
    replacement = workers("replacement")
    _until(replacement[1], "acquired")
    _release(replacement)


def test_environment_and_entrypoint_finish_publish_once(tmp_path, monkeypatch):
    from examples.claude_code_harbor.resource_release import session_resource_release

    path = tmp_path / "receipt.json"
    monkeypatch.setenv("RELAX_REQUIRE_RESOURCE_RELEASE", "1")
    monkeypatch.setenv("RELAX_RESOURCE_RELEASE_PATH", str(path))
    monkeypatch.setenv("RELAX_RESOURCE_RELEASE_NONCE", "owned")
    monkeypatch.setenv("RELAX_SESSION_ID", "owned")
    with session_resource_release():
        guard = ResourceReleaseGuard.for_environment()
        guard.finish()
        receipt = path.read_bytes()

        def fail_republication(_status):
            raise OSError("a second publication must not invalidate valid output")

        monkeypatch.setattr(guard, "_publish", fail_republication)
    assert path.read_bytes() == receipt
    assert json.loads(receipt)["status"] == "released"
