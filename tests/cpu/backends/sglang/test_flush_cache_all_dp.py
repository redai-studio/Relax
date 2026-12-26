# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Import whole pinned modules; exercise real communicator registration and
replies."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sglang.srt.managers import communicator, tokenizer_control_mixin


@pytest.mark.asyncio
@pytest.mark.parametrize("replies", [(True, True), (True, False), (False, True), (False, False)])
async def test_flush_requires_every_attention_dp_ack(monkeypatch, replies):
    monkeypatch.setattr(
        tokenizer_control_mixin,
        "get_parallel",
        lambda: SimpleNamespace(dp_size=2, num_dp_ranks=2),
    )
    manager = tokenizer_control_mixin.TokenizerControlMixin()
    request_ready, requests = asyncio.Event(), []

    def send(request):
        requests.append(request)
        request_ready.set()

    manager._dispatch_to_scheduler = send
    manager._result_dispatcher = tokenizer_control_mixin.TypeBasedDispatcher([])
    manager.auto_create_handle_loop = Mock()
    manager.mm_processor = SimpleNamespace(clear_preprocess_cache=Mock())
    manager.init_communicators()

    assert isinstance(manager.flush_cache_communicator, communicator.FanOutCommunicator)

    task = asyncio.create_task(manager.flush_cache(timeout_s=0.5))
    try:
        await asyncio.wait_for(request_ready.wait(), 1)
        assert len(requests) == 1 and requests[0].timeout_s == 0.5
        manager._result_dispatcher(tokenizer_control_mixin.FlushCacheReqOutput(success=replies[0], message="rank0"))
        await asyncio.sleep(0)
        assert not task.done(), "flush returned before the second DP reply"
        manager._result_dispatcher(tokenizer_control_mixin.FlushCacheReqOutput(success=replies[1], message="rank1"))
        result = await asyncio.wait_for(task, 1)
        assert result.success is all(replies)
        assert manager.mm_processor.clear_preprocess_cache.call_count == int(all(replies))
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
