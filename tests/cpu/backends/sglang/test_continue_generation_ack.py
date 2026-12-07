# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Resume HTTP success requires actual scheduler preparation and its ACK."""

import asyncio
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
import torch
from fastapi import FastAPI


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lookup,fail,multi_worker",
    [(True, False, False), (True, True, False), (False, True, False), (True, False, True), (True, True, True)],
)
async def test_continue_generation_waits_for_scheduler_ack(monkeypatch, lookup, fail, multi_worker):
    with monkeypatch.context() as imports:
        imports.setattr(asyncio, "set_event_loop_policy", lambda _: None)
        http_server = pytest.importorskip("sglang.srt.entrypoints.http_server")
    from sglang.srt.managers import tokenizer_control_mixin
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.utils import TypeBasedDispatcher

    from relax.backends.sglang.native_delta_layout import FrozenLookupResidency

    model = torch.nn.Linear(1, 1)
    state = model._relax_lookup_residency = FrozenLookupResidency()
    state.flush("seed", {})
    state.installed_weights("seed", ["lookup"])
    prepared = []

    def finalize():
        prepared.append(True)
        if fail:
            raise RuntimeError("injected scheduler prepare failure")

    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model)),
        tp_group=SimpleNamespace(world_size=1),
        weight_updater=SimpleNamespace(finalize_pending_bf16_weights=finalize, _relax_lookup_residency=state),
        disaggregation_mode=None,
        _engine_paused=True,
    )
    scheduler._prepare_resume_generation = partial(Scheduler._prepare_resume_generation, scheduler)
    from sglang.srt.managers import multi_tokenizer_mixin
    from sglang.srt.managers.io_struct import PauseContinueBroadcastReq

    manager = object.__new__(multi_tokenizer_mixin.TokenizerWorker if multi_worker else TokenizerManager)
    manager.is_pause_cond = asyncio.Condition()
    manager.is_pause = True
    manager.auto_create_handle_loop = lambda: None
    manager._result_dispatcher = TypeBasedDispatcher([])
    request_ready, requests = asyncio.Event(), []

    def dispatch(request):
        requests.append(request)
        request_ready.set()

    manager._dispatch_to_scheduler = dispatch

    async def async_dispatch(request):
        dispatch(request)

    manager._async_dispatch_to_scheduler = async_dispatch
    monkeypatch.setattr(tokenizer_control_mixin, "get_parallel", lambda: SimpleNamespace(dp_size=1))
    manager.init_communicators()
    router_task = None
    peer = None
    if multi_worker:
        queue = asyncio.Queue()
        manager._pause_continue_future = None
        manager._result_dispatcher += TypeBasedDispatcher(
            [(PauseContinueBroadcastReq, manager._handle_pause_continue_broadcast)]
        )
        manager._dispatch_to_scheduler = queue.put_nowait
        router = object.__new__(multi_tokenizer_mixin.MultiTokenizerRouter)
        router.receive_from_worker = router.send_to_scheduler = None
        peer = object.__new__(multi_tokenizer_mixin.TokenizerWorker)
        peer.is_pause_cond = asyncio.Condition()
        peer.is_pause = True
        peer._pause_continue_future = None
        workers = {"origin": manager, "peer": peer}
        router.all_worker_ipcs = set(workers)
        router.socket_mapping = SimpleNamespace(
            send_output=lambda ipc, obj: workers[ipc]._handle_pause_continue_broadcast(obj)
        )
        monkeypatch.setattr(multi_tokenizer_mixin, "async_sock_recv", lambda _: queue.get())
        monkeypatch.setattr(multi_tokenizer_mixin, "async_sock_send", lambda _, obj: async_dispatch(obj))
        router_task = asyncio.create_task(router.router_worker_obj())
    monkeypatch.setattr(http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager))
    app = FastAPI()
    app.post("/continue_generation")(http_server.continue_generation)
    body = dict(torch_empty_cache=False)
    if lookup:
        body["lookup_publication"] = dict(attempt="seed", seed="seed", base=None, lookups=["lookup"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as client:
        task = asyncio.create_task(client.post("/continue_generation", json=body))
        try:
            await asyncio.wait_for(request_ready.wait(), 5)
            assert not task.done() and manager.is_pause and not prepared
            if peer is not None:
                assert peer.is_pause
            result = Scheduler.continue_generation(scheduler, requests[0])
            assert result.success is not fail
            assert scheduler._engine_paused is fail
            # Scheduler completion alone is insufficient until its reply reaches the tokenizer.
            assert not task.done() and manager.is_pause
            manager._result_dispatcher(result)
            response = await asyncio.wait_for(task, 5)
            assert response.status_code == (400 if fail else 200)
            assert manager.is_pause is fail
            if peer is not None:
                assert peer.is_pause is fail
            assert prepared == [True]
            assert state.resumed == (None if fail else "seed")
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if router_task is not None:
                router_task.cancel()
                await asyncio.gather(router_task, return_exceptions=True)
