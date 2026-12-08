# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
from importlib.util import find_spec
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(find_spec("torch_npu") is not None, reason="NPU images use native SGLang polling")
async def test_sglang_weight_update_control_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sglang")
    # Importing the HTTP server normally installs uvloop for the whole process.
    with monkeypatch.context() as imports:
        imports.setattr(asyncio, "set_event_loop_policy", lambda _: None)
        from sglang.srt.entrypoints import http_server

    from sglang.srt.managers import tokenizer_manager
    from sglang.srt.managers.io_struct import PauseGenerationReqInput
    from sglang.srt.utils.aio_rwlock import RWLock

    elapsed_ms = 0
    abort_times: list[int] = []
    lock = RWLock()

    def now() -> float:
        return elapsed_ms / 1000

    async def sleep(delay: float) -> None:
        nonlocal elapsed_ms
        assert delay == 0.01, "SGLang control polling must use a 10 ms interval"
        elapsed_ms += 10
        if elapsed_ms == 1050:
            await lock.release_reader()
        await asyncio.sleep(0)

    def abort_request(*, abort_all: bool) -> None:
        assert abort_all
        abort_times.append(elapsed_ms)

    clock = SimpleNamespace(time=now, monotonic=now)
    timers = SimpleNamespace(sleep=sleep, create_task=asyncio.create_task)
    for module in (tokenizer_manager, http_server):
        monkeypatch.setattr(module, "time", clock)
        monkeypatch.setattr(module, "asyncio", timers)

    manager = object.__new__(tokenizer_manager.TokenizerManager)
    manager.tokenizer_ipc_name = None
    manager.is_pause_cond = asyncio.Condition()
    manager.model_update_lock = lock
    manager.abort_request = abort_request
    await lock.acquire_reader()
    await manager.pause_generation(PauseGenerationReqInput(mode="abort"))
    assert manager.is_pause and not await lock.is_locked()
    assert elapsed_ms == 1050
    assert abort_times == [0, 1000]

    async def generate_request(_request, _http_request):
        manager.last_receive_tstamp = now()
        yield {}

    manager.generate_request = generate_request
    manager.gracefully_exit = False
    manager.server_status = http_server.ServerStatus.Up
    manager.is_generation = False
    manager.last_receive_tstamp = 0
    manager.rid_to_state = {}
    monkeypatch.delenv("SGLANG_DIAG_BYPASS_HEALTH_GENERATE", raising=False)
    monkeypatch.setattr(http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager))
    request = http_server.Request({"type": "http", "path": "/health_generate", "headers": []})
    response = await http_server.health_generate(request)
    assert response.status_code == 200
    assert elapsed_ms == 1060
