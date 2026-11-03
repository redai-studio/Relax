# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU checks for SQLite thread ownership and cancellation durability."""

import asyncio
import json
import sqlite3
import threading

import pytest

from examples.specforge.common.corpus import normalize_row
from examples.specforge.regen.async_state import AsyncRunState
from examples.specforge.regen.config import GenerationConfig
from examples.specforge.regen.state import RunState


@pytest.fixture
def ledger_input(tmp_path):
    config = GenerationConfig("qwen-dflash", "target-snapshot", "checkpoint-1", max_new_tokens=128, max_length=4096)
    row = normalize_row(
        {
            "id": "one",
            "messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": "old answer"}],
        },
        "openai-chat",
    )
    path = tmp_path / "input.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return path, config, {"generation": config.identity()}


async def wait_started(event):
    async def wait():
        while not event.is_set():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout=5)


async def test_ledger_owns_sqlite_on_one_non_event_loop_thread(ledger_input, tmp_path, monkeypatch):
    path, config, manifest = ledger_input
    owner_threads = []
    loop_thread = threading.get_ident()

    def trace(name):
        original = getattr(RunState, name)

        def invoke(self, *args, **kwargs):
            owner_threads.append(threading.get_ident())
            return original(self, *args, **kwargs)

        monkeypatch.setattr(RunState, name, invoke)

    for name in ("__init__", "import_sources", "claim", "attempted", "finish", "retry_errors", "export", "close"):
        trace(name)
    async with AsyncRunState(tmp_path / "run", manifest, resume=False) as state:
        await state.import_sources(path, config)
        assert await state.has_pending()
        event_id, _ = await state.claim()
        await state.attempted(event_id)
        await state.finish(event_id, "error", error="temporary failure")
        assert await state.counts() == {"error": 1}
        await state.retry_errors()
        assert (await state.claim())[0] == event_id
        await state.attempted(event_id)
        await state.finish(event_id, "success", result={"canonical": {"id": event_id}, "rendered": {"id": event_id}})
        assert not await state.has_pending()
        assert await state.claim() is None
        assert (await state.export())["success"] == 1
        assert (state.output_dir / "report.json").is_file()
        await state.invalidate_report()
        assert not (state.output_dir / "report.json").exists()
    assert len(set(owner_threads)) == 1
    assert owner_threads[0] != loop_thread
    with sqlite3.connect(tmp_path / "run" / "regen_state" / "state.sqlite3") as db:
        assert db.execute("SELECT status, attempts, error FROM events").fetchone() == ("success", 2, None)


async def test_slow_commit_keeps_loop_live_and_cancelled_close_drains_writes(ledger_input, tmp_path, monkeypatch):
    path, config, manifest = ledger_input
    started, release = threading.Event(), threading.Event()
    original = RunState.finish

    def slow_finish(self, *args, **kwargs):
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release ledger write")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RunState, "finish", slow_finish)
    state = await AsyncRunState(tmp_path / "run", manifest, resume=False).open()
    await state.import_sources(path, config)
    event_id, _ = await state.claim()
    result = {"canonical": {"id": event_id}, "rendered": {"id": event_id}}
    write = asyncio.create_task(state.finish(event_id, "success", result=result))
    close = None
    try:
        await wait_started(started)
        # Reaching these checkpoints while the write is blocked verifies that
        # FULL SQLite commits no longer stop HTTP/event-loop progress.
        for _ in range(3):
            await asyncio.sleep(0)
        assert not write.done()
        write.cancel()
        close = asyncio.create_task(state.close())
        await asyncio.sleep(0)
        close.cancel()
        await asyncio.sleep(0)
        close.cancel()
        await asyncio.sleep(0)
        assert not close.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await write
        with pytest.raises(asyncio.CancelledError):
            await close
    finally:
        release.set()
        await asyncio.gather(write, *([close] if close else []), return_exceptions=True)
        await state.close()
    resumed = RunState(tmp_path / "run", manifest, resume=True)
    try:
        assert resumed.db.execute("SELECT status, result FROM events").fetchone() == (
            "success",
            json.dumps(result, sort_keys=True, separators=(",", ":")),
        )
    finally:
        resumed.close()


async def test_cancelled_open_releases_locks_after_constructor_finishes(ledger_input, tmp_path, monkeypatch):
    _, _, manifest = ledger_input
    started, release = threading.Event(), threading.Event()
    original = RunState.__init__

    def slow_open(self, *args, **kwargs):
        original(self, *args, **kwargs)
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("test did not release ledger constructor")

    monkeypatch.setattr(RunState, "__init__", slow_open)
    state = AsyncRunState(tmp_path / "run", manifest, resume=False)
    opening = asyncio.create_task(state.open())
    try:
        await wait_started(started)
        opening.cancel()
        await asyncio.sleep(0)
        opening.cancel()
        await asyncio.sleep(0)
        assert not opening.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await opening
    finally:
        release.set()
        await asyncio.gather(opening, return_exceptions=True)
        await state.close()
    resumed = RunState(tmp_path / "run", manifest, resume=True)
    resumed.close()


async def test_failed_open_leaves_ledger_available_for_valid_resume(ledger_input, tmp_path):
    _, _, manifest = ledger_input
    async with AsyncRunState(tmp_path / "run", manifest, resume=False):
        pass
    rejected = AsyncRunState(tmp_path / "run", {"different": "manifest"}, resume=True)
    with pytest.raises(ValueError, match="differs"):
        await rejected.open()
    await rejected.close()
    async with AsyncRunState(tmp_path / "run", manifest, resume=True) as resumed:
        assert await resumed.counts() == {}
