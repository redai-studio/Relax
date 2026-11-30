# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from relax.agentic.pipeline import runtime


WIRE_RID = "relax-agentic-r3-mm-exact-wire-id"


def adapter(client: httpx.AsyncClient, *, lifecycle: bool = False, target: str | None = None):
    backend = object.__new__(runtime.SGLangBackendAdapter)
    backend._args = SimpleNamespace(
        sglang_router_ip="router",
        sglang_router_port=80,
        use_rollout_routing_replay=False,
        sglang_router_policy="cache_aware",
    )
    attempt = runtime._BackendAttempt(WIRE_RID, {target} if target else set())
    attempt.send_done.set()  # The generate response was lost before cleanup began.
    backend._requests = {"request": attempt}
    backend.rollout_manager = None
    backend._session_endpoints = {}
    backend._session_lifecycle = lifecycle

    backend._managed_http = client

    return backend


@pytest.mark.asyncio
async def test_abort_includes_unhealthy_worker_and_preserves_failed_target_for_retry():
    calls = []
    discovered = 0
    failed = False

    def handle(request):
        nonlocal discovered, failed
        if request.url.path == "/workers":
            discovered += 1
            # A failing worker disappears from discovery before the retry.
            workers = [{"url": "http://healthy", "is_healthy": True}]
            if discovered == 1:
                workers.append({"url": "http://unhealthy", "is_healthy": False})
            return httpx.Response(200, json={"workers": workers})
        calls.append((request.url.host, request.content))
        if request.url.host == "unhealthy" and not failed:
            failed = True
            return httpx.Response(400, json={"error": "abort rejected"})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        with pytest.raises(httpx.HTTPStatusError):
            await backend.abort_request("request")
        assert backend._requests["request"].wire_id == "relax-agentic-r3-mm-exact-wire-id"
        await backend.abort_request("request")
        assert not backend._requests
    assert [host for host, _ in calls] == ["healthy", "unhealthy", "unhealthy"]
    assert all(json.loads(body) == {"rid": "relax-agentic-r3-mm-exact-wire-id"} for _, body in calls)


@pytest.mark.asyncio
async def test_abort_empty_worker_discovery_keeps_request_owner():
    calls = []

    def handle(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"workers": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        with pytest.raises(RuntimeError, match="without any worker targets"):
            await backend.abort_request("request")
        assert backend._requests["request"].wire_id == "relax-agentic-r3-mm-exact-wire-id"
    assert calls == ["/workers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("external", [False, True])
async def test_abort_retries_transient_http_error(external):
    calls = []

    def handle(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://live:8000"}]})
        calls.append(json.loads(request.content)["rid"])
        return httpx.Response(503 if len(calls) == 1 else 200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        backend._args.rollout_external = external
        await asyncio.wait_for(backend.abort_request("request"), timeout=2)

    assert calls == ["relax-agentic-r3-mm-exact-wire-id"] * 2


@pytest.mark.asyncio
async def test_live_worker_retried_while_exit_probe_is_unavailable():
    probed = asyncio.Event()
    attempts = []

    async def slow_probe(*_args):
        probed.set()
        await asyncio.Future()

    def handle(request):
        attempts.append(probed.is_set())
        if len(attempts) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        backend._requests["request"].targets.add("http://worker")
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=slow_probe))
        await asyncio.wait_for(backend.abort_request("request"), timeout=2)
    assert attempts == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("exited", [False, True])
async def test_abort_retires_only_confirmed_exited_worker(exited):

    calls = []
    retirements = []

    async def retire(router_url, worker_url):
        retirements.append((router_url, worker_url))
        return {"actor": exited}

    def handle(request):
        if request.url.path == "/workers":
            return httpx.Response(
                200,
                json={
                    "workers": [
                        {"url": "http://live:8000@0"},
                        {"url": "http://stopped:8000@1", "metadata": {"relax_actor_id": "actor"}},
                    ]
                },
            )
        calls.append(request.url.host)
        if request.url.host == "stopped":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=retire))
        if exited:
            await asyncio.wait_for(backend.abort_request("request"), timeout=0.5)
            await backend.abort_request("request")
        else:
            # The worker remains unreachable and the owner cannot confirm its
            # exit. Let each caller time out before the next HTTP retry.
            for _ in range(2):
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(backend.abort_request("request"), timeout=0.5)
    assert calls == (["live", "stopped"] if exited else ["live", "stopped", "stopped"])
    assert retirements == [("http://router:80", "http://stopped:8000")] * (1 if exited else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True], ids=["only-worker-retired", "same-url-replacement"])
async def test_abort_retains_retired_target_until_final_abort(replacement):
    retired = False
    posts = []

    async def retire(_router_url, url):
        nonlocal retired
        assert url == "http://stopped:8000"
        retired = True
        return {"actor": True}

    def handle(request):
        if request.url.path == "/workers":
            workers = [{"url": "http://live:8000"}] if replacement else []
            if not retired:
                workers.append({"url": "http://stopped:8000", "metadata": {"relax_actor_id": "actor"}})
            return httpx.Response(200, json={"workers": workers})
        posts.append((request.url.host, json.loads(request.content)["rid"]))
        if request.url.host == "stopped" and not (retired and replacement):
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=retire))
        await backend.abort_request("request", retain_request=True)
        assert retired
        posts.clear()

        await backend.abort_request("request")
        await backend.abort_request("request")

    hosts = ["live", "stopped"] if replacement else ["stopped"]
    assert posts == [(host, "relax-agentic-r3-mm-exact-wire-id") for host in hosts]


@pytest.mark.asyncio
@pytest.mark.parametrize("successor", ["B", None], ids=["labelled", "unlabelled"])
async def test_removed_router_replacement_needs_its_own_abort_or_exit(successor):
    url = "http://worker:8000"
    rows = [{"url": url, "metadata": {"relax_actor_id": "A"}}]
    saw_successor, saw_removal = asyncio.Event(), asyncio.Event()
    completion = []

    async def probe(*_args):
        if successor and saw_removal.is_set():
            completion.append("exit")
            return {successor: True}
        return {"A": True}

    def handle(request):
        if request.url.path == "/workers":
            if not rows:
                saw_removal.set()
            elif rows[0]["metadata"].get("relax_actor_id") != "A":
                saw_successor.set()
            return httpx.Response(200, json={"workers": rows})
        if successor is None and saw_removal.is_set():
            completion.append("ack")
            return httpx.Response(200, json={})
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=probe))
        await backend.abort_request("request", retain_request=True)
        rows[0]["metadata"] = {"relax_actor_id": successor} if successor else {}
        final = asyncio.create_task(backend.abort_request("request"))
        try:
            await asyncio.wait_for(saw_successor.wait(), 3)
            rows.clear()
            await asyncio.wait_for(final, 5)
            assert completion == (["exit"] if successor else ["ack"])
            assert "request" not in backend._requests
        finally:
            final.cancel()
            await asyncio.gather(final, return_exceptions=True)


@pytest.mark.asyncio
async def test_overlapping_pause_invalidates_stale_final_exit():
    url = "http://worker:8000"
    stale_read, release_stale = asyncio.Event(), asyncio.Event()
    saw_successor, final_retried = asyncio.Event(), asyncio.Event()
    actor = "A"

    async def probe(*_args):
        return {"A": True}

    async def handle(request):
        if request.url.path == "/workers":
            snapshot = [{"url": url, "metadata": {"relax_actor_id": actor}}]
            if actor == "B":
                saw_successor.set()
            elif final_started and not stale_read.is_set():
                stale_read.set()
                await release_stale.wait()
            return httpx.Response(200, json={"workers": snapshot})
        if release_stale.is_set():
            final_retried.set()
            return httpx.Response(200, json={})
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=probe))
        final_started = False
        await backend.abort_request("request", retain_request=True)
        final_started = True
        final = asyncio.create_task(backend.abort_request("request"))
        pause = None
        try:
            await asyncio.wait_for(stale_read.wait(), 3)
            actor = "B"
            pause = asyncio.create_task(backend.abort_request("request", retain_request=True))
            await asyncio.wait_for(saw_successor.wait(), 3)
            pause.cancel()
            await asyncio.gather(pause, return_exceptions=True)
            release_stale.set()
            await asyncio.wait_for(final, 3)
            assert final_retried.is_set() and "request" not in backend._requests
        finally:
            release_stale.set()
            tasks = [final] if pause is None else [final, pause]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("responder", "exit_first"), [("A", False), ("B", False), (None, False), ("B", True)])
async def test_delayed_pause_ack_uses_responding_worker(responder, exit_first):
    url = "http://worker:8000"
    pause_sent, release_pause = asyncio.Event(), asyncio.Event()
    final_read, release_final = asyncio.Event(), asyncio.Event()
    retry_started = asyncio.Event()
    posts = []

    async def probe(*_args):
        return {"A": True}

    async def handle(request):
        if request.url.path == "/workers":
            final_read.set()
            await release_final.wait()
            return httpx.Response(200, json={"workers": [{"url": url, "metadata": {"relax_actor_id": "A"}}]})
        posts.append(json.loads(request.content)["rid"])
        if len(posts) == 1:
            pause_sent.set()
            await release_pause.wait()
            headers = {"X-Relax-Actor-Id": responder} if responder else {}
            return httpx.Response(200, headers=headers)
        if len(posts) == 3:
            retry_started.set()
            await release_pause.wait()
            return httpx.Response(200)  # The final retry can now reach the endpoint.
        raise httpx.ConnectError("A has exited", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client, target=url)
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=probe))
        pause = asyncio.create_task(backend.abort_request("request", retain_request=True))
        await asyncio.wait_for(pause_sent.wait(), 3)
        final = asyncio.create_task(backend.abort_request("request"))
        try:
            await asyncio.wait_for(final_read.wait(), 3)
            if exit_first:
                release_final.set()
                await asyncio.wait_for(retry_started.wait(), 3)
            release_pause.set()
            await asyncio.wait_for(pause, 3)
            release_final.set()
            await asyncio.wait_for(final, 3)
        finally:
            release_pause.set()
            release_final.set()
            final.cancel()
            await asyncio.gather(pause, final, return_exceptions=True)
        await backend.abort_request("request")
        assert posts == [WIRE_RID] * (2 if responder == "A" else 3)


@pytest.mark.asyncio
async def test_pause_retry_sent_after_exit_needs_final_ack():
    url = "http://worker:8000"
    posts = []

    async def probe(*_args):
        return {"A": True}

    def handle(request):
        if request.url.path == "/workers":
            if len(posts) == 1:
                return httpx.Response(503)  # A exited, but the Router lookup failed before the pause retry.
            return httpx.Response(200, json={"workers": []})
        posts.append(json.loads(request.content)["rid"])
        if len(posts) in (2, 4):
            return httpx.Response(200, json={})
        raise httpx.ConnectError("refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client, target=url)
        backend.rollout_manager = SimpleNamespace(agentic_worker_exit_status=SimpleNamespace(remote=probe))
        await asyncio.wait_for(backend.abort_request("request", retain_request=True), 3)
        await asyncio.wait_for(backend.abort_request("request"), 3)
        await backend.abort_request("request")
        assert posts == [WIRE_RID] * 4


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", [False, True])
async def test_session_close_retains_managed_endpoint_until_abort_ack(lifecycle):
    calls = []

    def handle(request):
        calls.append((request.url.host, request.url.path))
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client, lifecycle=lifecycle)
        backend._requests["request"].targets.add("http://original-engine")
        backend._session_endpoints["session"] = {"http://original-engine"}
        assert await backend.close_session("session", timeout_s=1)
        assert backend._requests["request"].targets == {"http://original-engine"}
        await backend.abort_request("request")
        assert not backend._requests and not backend._session_endpoints
    assert ("original-engine", "/abort_request") in calls
    assert all(host == "original-engine" for host, _ in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("context_error", [False, True])
async def test_rejected_generate_400_releases_wire_owner(monkeypatch, context_error):
    from relax.utils import http_utils

    def handle(request):
        detail = "maximum context length" if context_error else "invalid sampling parameter"
        return httpx.Response(400, json={"error": detail})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(client)
        monkeypatch.setattr(http_utils, "_http_client", client)
        monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
        error_type = runtime.BackendContextLengthExceededError if context_error else httpx.HTTPStatusError
        with pytest.raises(error_type):
            await backend.generate(
                input_ids=[1], sampling_params={"max_new_tokens": 1}, session_id="session", request_id="request"
            )
        assert not backend._requests


@pytest.mark.asyncio
async def test_terminal_abort_reaches_worker_while_generate_holds_only_connection(monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from relax.utils import http_utils

    started, aborted = asyncio.Event(), asyncio.Event()
    wire_ids = []

    async def generate(request):
        wire_ids.append((await request.json())["rid"])
        started.set()
        await aborted.wait()
        return web.json_response({"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}})

    async def workers(request):
        return web.json_response({"workers": [{"url": f"http://{request.host}"}]})

    async def abort(request):
        wire_ids.append((await request.json())["rid"])
        aborted.set()
        return web.json_response({})

    app = web.Application()
    app.add_routes([web.post("/generate", generate), web.get("/workers", workers), web.post("/abort_request", abort)])
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setattr(http_utils, "_http_client", None)
    monkeypatch.setattr(http_utils, "_distributed_post_enabled", False)
    monkeypatch.setattr(http_utils, "_client_concurrency", 0)
    monkeypatch.setattr(runtime, "load_agentic_compiler_resources", lambda _: Mock(processor=None))
    async with TestServer(app) as server:
        args = SimpleNamespace(
            sglang_router_ip=server.host,
            sglang_router_port=server.port,
            sglang_server_concurrency=1,
            rollout_num_gpus=1,
            rollout_num_gpus_per_engine=1,
            use_distributed_post=False,
            agentic_session_lifecycle=False,
            apply_chat_template_kwargs={},
            use_audio_in_video=False,
        )
        backend = runtime.SGLangBackendAdapter(args)
        task = asyncio.create_task(
            backend.generate(input_ids=[1], sampling_params={}, session_id=None, request_id="r")
        )
        try:
            await asyncio.wait_for(started.wait(), 3)
            await asyncio.wait_for(backend.abort_request("r"), 2)
            assert (await asyncio.wait_for(task, 2)).finish_type == "abort"
            assert len(wire_ids) >= 2 and set(wire_ids) == {"r"}
        finally:
            aborted.set()
            await asyncio.gather(task, return_exceptions=True)
            await backend.shutdown()
            await http_utils._http_client.aclose()
