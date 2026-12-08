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
    "lookup,fail,multi_worker,followup",
    [
        (True, False, False, None),
        (True, True, False, None),
        (False, True, False, None),
        (True, False, True, None),
        (True, True, True, None),
        (True, False, True, "pause"),
        (True, False, True, "duplicate_pending"),
        (True, False, True, "duplicate_after_success"),
        (True, False, False, "duplicate_after_success"),
    ],
)
async def test_continue_generation_waits_for_scheduler_ack(monkeypatch, lookup, fail, multi_worker, followup):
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
        _pp_resumes=None,
        weight_updater=SimpleNamespace(finalize_pending_bf16_weights=finalize, _relax_lookup_residency=state),
        disaggregation_mode=None,
        _engine_paused=True,
    )
    scheduler._prepare_resume_generation = partial(Scheduler._prepare_resume_generation, scheduler)
    from sglang.srt.managers import multi_tokenizer_mixin
    from sglang.srt.managers.io_struct import (
        ContinueGenerationReqInput,
        PauseContinueBroadcastReq,
        PauseGenerationReqInput,
    )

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
    router_task = None
    peer = None
    if multi_worker:
        queue = asyncio.Queue()
        manager._pause_continue_waiters = {}
        manager._result_dispatcher += TypeBasedDispatcher(
            [(PauseContinueBroadcastReq, manager._handle_pause_continue_broadcast)]
        )

        def send_from(worker_name, obj):
            obj.http_worker_ipc = worker_name
            queue.put_nowait(obj)

        manager._dispatch_to_scheduler = partial(send_from, "origin")
        router = object.__new__(multi_tokenizer_mixin.MultiTokenizerRouter)
        router.receive_from_worker = router.send_to_scheduler = None
        peer = object.__new__(multi_tokenizer_mixin.TokenizerWorker)
        peer.is_pause_cond = asyncio.Condition()
        peer.is_pause = True
        peer.auto_create_handle_loop = lambda: None
        peer._result_dispatcher = TypeBasedDispatcher([])
        peer._pause_continue_waiters = {}
        peer._dispatch_to_scheduler = partial(send_from, "peer")
        peer.init_communicators()
        workers = {"origin": manager, "peer": peer}
        router.all_worker_ipcs = set(workers)
        router.socket_mapping = SimpleNamespace(
            send_output=lambda ipc, obj: workers[ipc]._handle_pause_continue_broadcast(obj)
        )
        monkeypatch.setattr(multi_tokenizer_mixin, "async_sock_recv", lambda _: queue.get())
        monkeypatch.setattr(multi_tokenizer_mixin, "async_sock_send", lambda _, obj: async_dispatch(obj))
        router_task = asyncio.create_task(router.router_worker_obj())
    manager.init_communicators()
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
            if followup == "pause":
                # The router accepts a later pause while A's successful scheduler ACK is in flight.
                request_ready.clear()
                pause = asyncio.create_task(peer.pause_generation(PauseGenerationReqInput(mode="in_place")))
                await asyncio.wait_for(request_ready.wait(), 5)
                Scheduler.pause_generation(scheduler, requests[-1])
                await asyncio.wait_for(pause, 5)
                assert scheduler._engine_paused and manager.is_pause and peer.is_pause
            if followup == "duplicate_after_success":
                manager._result_dispatcher(result)
                assert (await asyncio.wait_for(task, 5)).status_code == 200
                assert not manager.is_pause
                if peer is not None:
                    assert not peer.is_pause
            if followup in ("duplicate_pending", "duplicate_after_success"):
                from fastapi import HTTPException

                receiver = peer if peer is not None else manager
                request_ready.clear()
                retry = asyncio.create_task(receiver.continue_generation(ContinueGenerationReqInput(**body)))
                await asyncio.wait_for(request_ready.wait(), 5)
                # Real lookup state consumed this seed on the first resume.
                duplicate = Scheduler.continue_generation(scheduler, requests[-1])
                assert not duplicate.success and scheduler._engine_paused
                receiver._result_dispatcher(duplicate)
                with pytest.raises(HTTPException) as error:
                    await asyncio.wait_for(retry, 5)
                assert error.value.status_code == 400
            if followup != "duplicate_after_success":
                manager._result_dispatcher(result)
                response = await asyncio.wait_for(task, 5)
                assert response.status_code == (409 if followup else 400 if fail else 200)
            assert manager.is_pause == (fail or followup is not None)
            if peer is not None:
                assert peer.is_pause == manager.is_pause
            assert prepared == [True]
            assert state.resumed == ("seed" if lookup and not fail and followup in (None, "pause") else None)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if router_task is not None:
                router_task.cancel()
                await asyncio.gather(router_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_superseded_resume_only_completes_its_origin_waiter(monkeypatch):
    with monkeypatch.context() as imports:
        imports.setattr(asyncio, "set_event_loop_policy", lambda _: None)
        multi = pytest.importorskip("sglang.srt.managers.multi_tokenizer_mixin")
    from fastapi import HTTPException
    from sglang.srt.managers.io_struct import PauseContinueBroadcastReq

    worker = object.__new__(multi.TokenizerWorker)
    worker.is_pause_cond = asyncio.Condition()
    worker.is_pause = True
    worker._pause_continue_waiters = {}
    sent = asyncio.Queue()
    worker._dispatch_to_scheduler = sent.put_nowait

    def request(rid):
        return PauseContinueBroadcastReq(is_pause=False, rid=rid)

    older = asyncio.create_task(worker._await_admission_broadcast(request("older")))
    newer = asyncio.create_task(worker._await_admission_broadcast(request("newer")))
    await asyncio.wait_for(sent.get(), 5)
    await asyncio.wait_for(sent.get(), 5)
    await worker._apply_pause_continue_broadcast(PauseContinueBroadcastReq(is_pause=True))
    assert not older.done() and not newer.done() and worker.is_pause
    await worker._apply_pause_continue_broadcast(request("newer"))
    await asyncio.wait_for(newer, 5)
    assert not older.done() and not worker.is_pause
    await worker._apply_pause_continue_broadcast(
        PauseContinueBroadcastReq(is_pause=False, rid="older", superseded=True)
    )
    with pytest.raises(HTTPException) as error:
        await asyncio.wait_for(older, 5)
    assert error.value.status_code == 409 and not worker.is_pause


@pytest.mark.parametrize("failure", ["repack", "rebootstrap", "empty_cache"])
def test_resume_retry_after_preparation_failure(monkeypatch, failure):
    from unittest.mock import Mock

    with monkeypatch.context() as imports:
        imports.setattr(asyncio, "set_event_loop_policy", lambda _: None)
        native = pytest.importorskip("sglang.srt.managers.scheduler")
    scheduler = object.__new__(native.Scheduler)
    scheduler.tp_group = SimpleNamespace(world_size=1)
    scheduler._engine_paused = True
    scheduler.disaggregation_mode = native.DisaggregationMode.DECODE
    failing = Mock(side_effect=[RuntimeError("injected preparation failure"), None])
    repack = failing if failure == "repack" else Mock()
    rebootstrap = failing if failure == "rebootstrap" else Mock()
    scheduler.weight_updater = SimpleNamespace(finalize_pending_bf16_weights=repack)
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(enqueue_held_rebootstrap=rebootstrap)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", failing if failure == "empty_cache" else Mock())
    req = SimpleNamespace(lookup_publication=None, torch_empty_cache=True)

    assert not scheduler.continue_generation(req).success
    assert scheduler._engine_paused
    retryable = failure == "empty_cache"
    assert scheduler.continue_generation(req).success is retryable
    assert scheduler._engine_paused is not retryable
    assert failing.call_count == (2 if retryable else 1)
    assert repack.call_count == (2 if retryable else 1)


def _pipeline_resume_rank(rank, rendezvous):
    import time
    from collections import deque
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist
    from sglang.srt.managers import scheduler as native
    from sglang.srt.managers.io_struct import ContinueGenerationReqInput, PauseGenerationReqInput
    from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper

    dist.init_process_group("gloo", init_method=rendezvous, world_size=4, rank=rank, timeout=timedelta(seconds=10))
    try:
        scheduler = object.__new__(native.Scheduler)
        scheduler.pp_group = SimpleNamespace(world_size=2)
        scheduler.world_group = SimpleNamespace(cpu_group=dist.group.WORLD)
        scheduler._pp_resumes = deque()
        scheduler._pp_pause_epoch = 0
        scheduler._engine_paused = True
        scheduler.session_controller = SimpleNamespace(maybe_reap=lambda _: None)
        scheduler.flush_wrapper = SimpleNamespace(check_pending=lambda: None)
        scheduler.external_corpus_manager = None
        scheduler.scheduler_stage_metrics = None
        paused = PauseGenerationReqInput(mode="in_place")

        for case in ("failure", "retry", "pause", "queued"):
            replies = []
            first = ContinueGenerationReqInput(torch_empty_cache=False, http_worker_ipc="first")
            second = ContinueGenerationReqInput(torch_empty_cache=False, http_worker_ipc="second")
            scheduler.rust_server = None
            if case == "queued" and rank == 0:
                scheduler.rust_server = SimpleNamespace(
                    push_control_output=lambda req, out: replies.append((out.success, req.http_worker_ipc))
                )
            scheduler.ipc_channels = SimpleNamespace(send_to_tokenizer=SenderWrapper(replies if rank == 0 else None))

            def prepare(_):
                if case == "failure" and rank == 3:
                    raise RuntimeError("injected non-leading TP/PP failure")

            scheduler._prepare_resume_generation = prepare
            scheduler._request_dispatcher = lambda req: (
                scheduler.pause_generation(req)
                if isinstance(req, PauseGenerationReqInput)
                else scheduler.continue_generation(req)
            )
            with (
                patch.object(native, "get_mm", return_value=SimpleNamespace(mm_feature_transport=None)),
                patch.object(native, "get_disagg", return_value=SimpleNamespace(enable_pd_role_switch=False)),
                patch(
                    "sglang.srt.managers.scheduler_components.output_sender.sock_send",
                    lambda sock, obj: sock.append((obj.success, obj.http_worker_ipc)),
                ),
            ):
                if rank >= 2:
                    # PP1 cannot see the request until PP0 returns from dispatch.
                    token = torch.zeros(1, dtype=torch.int32)
                    dist.recv(token, src=rank - 2)
                scheduler.process_input_requests([first])
                if rank < 2:
                    assert scheduler._engine_paused and not replies
                    token = torch.ones(1, dtype=torch.int32)
                    send = dist.isend(token, dst=rank + 2)
                if case == "pause":
                    scheduler.process_input_requests([paused])
                if case == "queued":
                    scheduler.process_input_requests([second])
                deadline = time.monotonic() + 10
                while scheduler._pp_resumes:
                    assert time.monotonic() < deadline
                    scheduler.process_input_requests([])
                    time.sleep(0.001)
                if rank < 2:
                    send.wait()
            success = case in ("retry", "queued")
            assert scheduler._engine_paused is not success
            if rank == 0:
                expected = [(success, "first")]
                if case == "queued":
                    expected.append((True, "second"))
                assert replies == expected
            else:
                assert not replies
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_pipeline_resume_waits_for_all_stage_preparations(monkeypatch, tmp_path):
    with monkeypatch.context() as imports:
        imports.setattr(asyncio, "set_event_loop_policy", lambda _: None)
        pytest.importorskip("sglang.srt.managers.scheduler")
    torch.multiprocessing.start_processes(
        _pipeline_resume_rank,
        args=((tmp_path / "resume-rendezvous").as_uri(),),
        nprocs=4,
        join=True,
        start_method="fork",
    )


def test_pipeline_resume_completion_timeout_keeps_scheduler_paused(monkeypatch):
    with monkeypatch.context() as imports:
        imports.setattr(asyncio, "set_event_loop_policy", lambda _: None)
        native = pytest.importorskip("sglang.srt.managers.scheduler")
    scheduler = object.__new__(native.Scheduler)
    scheduler._pp_pause_epoch = 1
    scheduler._engine_paused = True
    scheduler.world_group = SimpleNamespace(cpu_group=object())
    scheduler._prepare_resume_generation = lambda req: None
    replies = []
    scheduler._send_control_output = lambda out, req: replies.append(out)

    def timeout():
        assert not scheduler._engine_paused  # The first vote succeeded and the completion fence was posted.
        raise TimeoutError("injected completion timeout")

    work = iter(
        (
            SimpleNamespace(is_completed=lambda: True, wait=lambda: None),
            SimpleNamespace(is_completed=lambda: True, wait=timeout),
        )
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: next(work))
    pending = scheduler._resume_pipeline(SimpleNamespace(lookup_publication=None), scheduler._pp_pause_epoch)
    with pytest.raises(TimeoutError, match="injected completion timeout"):
        next(pending)
    assert scheduler._engine_paused and not replies
