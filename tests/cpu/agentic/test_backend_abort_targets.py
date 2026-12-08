# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from relax.agentic.pipeline import runtime


def adapter(monkeypatch, client: httpx.AsyncClient, *, lifecycle: bool = False):
    backend = object.__new__(runtime.SGLangBackendAdapter)
    backend._args = SimpleNamespace(
        sglang_router_ip="router",
        sglang_router_port=80,
        use_rollout_routing_replay=False,
        sglang_router_policy="cache_aware",
        advantage_estimator="grpo",
        prefill_num_servers=None,
    )
    attempt = runtime._BackendAttempt("relax-agentic-r3-mm-exact-wire-id", set())
    attempt.send_done.set()  # The generate response was lost before cleanup began.
    backend._requests = {"request": attempt}
    backend._session_endpoints = {}
    backend._session_route_seals = set()
    backend._session_lifecycle = lifecycle

    backend._managed_http = client

    async def get(url, **_kwargs):
        response = await client.get(url)
        response.raise_for_status()
        return response.json()

    async def post(url, payload, **_kwargs):
        response = await client.post(url, json=payload)
        response.raise_for_status()
        return response.json()

    monkeypatch.setattr(runtime, "get", get)
    monkeypatch.setattr(runtime, "post", post)
    return backend


@pytest.mark.asyncio
async def test_abort_includes_unhealthy_worker_and_preserves_failed_target_for_retry(monkeypatch):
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
            return httpx.Response(503, json={"error": "temporarily unreachable"})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client)
        with pytest.raises(httpx.HTTPStatusError):
            await backend.abort_request("request")
        assert backend._requests["request"].wire_id == "relax-agentic-r3-mm-exact-wire-id"
        await backend.abort_request("request")
        assert not backend._requests
    assert [host for host, _ in calls] == ["healthy", "unhealthy", "unhealthy"]
    assert all(json.loads(body) == {"rid": "relax-agentic-r3-mm-exact-wire-id"} for _, body in calls)


@pytest.mark.asyncio
async def test_abort_empty_worker_discovery_keeps_request_owner(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request.url.path)
        return httpx.Response(200, json={"workers": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client)
        with pytest.raises(RuntimeError, match="without any worker targets"):
            await backend.abort_request("request")
        assert backend._requests["request"].wire_id == "relax-agentic-r3-mm-exact-wire-id"
    assert calls == ["/workers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lifecycle", [False, True])
async def test_session_close_retains_managed_endpoint_until_abort_ack(monkeypatch, lifecycle):
    calls = []

    def handle(request):
        calls.append((request.url.host, request.url.path))
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client, lifecycle=lifecycle)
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
    def handle(request):
        detail = "maximum context length" if context_error else "invalid sampling parameter"
        return httpx.Response(400, json={"error": detail})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client)
        error_type = runtime.BackendContextLengthExceededError if context_error else httpx.HTTPStatusError
        with pytest.raises(error_type):
            await backend.generate(
                input_ids=[1], sampling_params={"max_new_tokens": 1}, session_id="session", request_id="request"
            )
        assert not backend._requests


@pytest.mark.asyncio
async def test_default_weight_version_probes_one_worker_once(monkeypatch):
    """The ordinary-path completion snapshot reads the engine default version.

    Discovery finds two workers; the probe must query exactly one of them —
    this is a bypass observation, not a consistency read, so no fan-out. A
    missing version key must surface as unknown (None), never a guess.
    """

    calls = []

    def handle(request):
        calls.append(request.url.host)
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://first"}, {"url": "http://second"}]})
        if request.url.host == "first" and request.url.path == "/get_weight_version":
            return httpx.Response(200, json={"weight_version": 5})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client)
        assert await backend.get_default_weight_version() == "5"
    assert calls == ["router", "first"]


@pytest.mark.asyncio
@pytest.mark.parametrize("workers_payload", [{"workers": []}, {"workers": [{"url": "http://first"}]}])
async def test_default_weight_version_missing_or_failing_is_unknown(monkeypatch, workers_payload):
    """Empty discovery and an unreported version both yield None.

    The finalize path treats these as an unknown completion boundary rather
    than failing the export; the caller's warning covers them.
    """

    def handle(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json=workers_payload)
        # The worker answers but does not report a version (pre-stamping runs
        # keep the field at its initial value; a missing key is the same story).
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client)
        assert await backend.get_default_weight_version() is None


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
            agentic_native_replay_dir=None,
            rollout_num_gpus=1,
            rollout_num_gpus_per_engine=1,
            use_distributed_post=False,
            agentic_session_lifecycle=False,
            apply_chat_template_kwargs={},
            use_audio_in_video=False,
            advantage_estimator="grpo",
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code", "headers", "expected"),
    [
        (424, "pd_cancellation_unconfirmed", {}, ("unconfirmed", "pd_cancellation_unconfirmed")),
        (502, "pd_cancellation_unconfirmed", {}, ("unknown", "unknown")),
        (424, "unrecognized_code", {}, ("unknown", "unknown")),
        (424, "unrecognized_code", {"x-sglang-pd-cleanup": "unconfirmed"}, ("unconfirmed", "unknown")),
    ],
)
async def test_pd_cancel_diagnostics_preserve_error_and_wire_owner(
    monkeypatch, caplog, status, code, headers, expected
):
    message = "UNTRUSTED_RESPONSE_MESSAGE_MUST_NOT_BE_LOGGED"
    body = {"error": {"code": code, "message": message}}

    def handle(request):
        return httpx.Response(status, json=body, headers=headers)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        backend = adapter(monkeypatch, client)
        with pytest.raises(httpx.HTTPStatusError) as caught:
            await backend.generate(
                input_ids=[1], sampling_params={"max_new_tokens": 1}, session_id="session", request_id="request"
            )
        assert caught.value.response.status_code == status
        assert caught.value.response.json() == body
        assert runtime._http_failure_metadata(caught.value) == expected
        attempt = backend._requests["request"]
        assert attempt.wire_id == "request"
        assert attempt.send_done.is_set()
    diagnostics = [
        record.getMessage() for record in caplog.records if "Agentic HTTP generation failed" in record.getMessage()
    ]
    assert len(diagnostics) == 1
    assert f"backend_code={expected[1]} pd_cleanup={expected[0]}" in diagnostics[0]
    assert message not in caplog.text
