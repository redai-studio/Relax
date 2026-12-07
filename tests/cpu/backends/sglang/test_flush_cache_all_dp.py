# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Import whole pinned modules; exercise real communicator registration and
replies."""

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def control(monkeypatch):
    source = os.environ.get("SGLANG_SOURCE_DIR")
    if not source:
        pytest.skip("Set SGLANG_SOURCE_DIR to the patched image checkout")
    root = Path(source) / "python/sglang/srt/managers"
    modules = []
    for name, filename in (
        ("sglang.srt.managers.communicator", "communicator.py"),
        ("_relax_pinned_tokenizer_control", "tokenizer_control_mixin.py"),
    ):
        spec = importlib.util.spec_from_file_location(name, root / filename)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    module = modules[-1]
    monkeypatch.setattr(module, "get_parallel", lambda: SimpleNamespace(dp_size=2))
    return module


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [(True, True), (True, False), (False, True), (False, False), (True,), (False,)])
async def test_flush_requires_every_attention_dp_ack(control, replies, monkeypatch):
    module = control
    monkeypatch.setattr(module, "get_parallel", lambda: SimpleNamespace(dp_size=len(replies)))
    manager = module.TokenizerControlMixin()
    request_ready, requests = asyncio.Event(), []

    def send(request):
        requests.append(request)
        request_ready.set()

    manager._dispatch_to_scheduler = send
    manager._result_dispatcher = module.TypeBasedDispatcher([])
    manager.auto_create_handle_loop = Mock()
    manager.mm_processor = SimpleNamespace(clear_preprocess_cache=Mock())
    manager.init_communicators()
    lookup_attempt = "lookup" if len(replies) == 1 else None
    members = [{"uuid": "lookup-gpu"}] if lookup_attempt else None
    task = asyncio.create_task(manager.flush_cache(timeout_s=0.5, lookup_attempt=lookup_attempt))
    try:
        await asyncio.wait_for(request_ready.wait(), 1)
        assert len(requests) == 1 and requests[0].timeout_s == 0.5
        assert requests[0].lookup_attempt == lookup_attempt
        manager._result_dispatcher(
            module.FlushCacheReqOutput(success=replies[0], message="rank0", lookup_members=members)
        )
        if len(replies) == 2:
            await asyncio.sleep(0)
            assert not task.done(), "flush returned before the second DP reply"
            manager._result_dispatcher(module.FlushCacheReqOutput(success=replies[1], message="rank1"))
        result = await asyncio.wait_for(task, 1)
        assert result.success is all(replies)
        assert result.lookup_members == (members if all(replies) else None)
        assert manager.mm_processor.clear_preprocess_cache.call_count == int(all(replies))
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
