# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Sticky routing receipts are independent of engine Session KV management."""

import asyncio
import json
from argparse import Namespace

import httpx
import pytest

from relax.agentic.pipeline.runtime import SGLangBackendAdapter


def backend(client, policy="session_least_load"):
    adapter = object.__new__(SGLangBackendAdapter)
    adapter._args = Namespace(sglang_router_ip="router", sglang_router_port=80, router_decode_policy=policy)
    adapter._managed_http = client
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["session_least_load", "power_of_two"])
async def test_routing_release_only_calls_binding_owner(policy):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(202, json={"sealed": True, "physical_cleanup_confirmed": False})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        await backend(client, policy).release_routing_key("session", timeout_s=1)
    if policy == "session_least_load":
        (request,) = calls
        assert request.method == "POST" and str(request.url) == "http://router/session_routes/close"
        assert json.loads(request.content) == {"session_id": "session"}
    else:
        assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_ack", "http_error", "read_error"])
async def test_routing_release_requires_seal_ack_and_can_retry(failure):
    recovered = False

    def handle(request):
        assert request.url.path == "/session_routes/close"
        if not recovered:
            if failure == "read_error":
                raise httpx.ReadError("lost reply", request=request)
            return httpx.Response(503 if failure == "http_error" else 200, json={"sealed": False})
        return httpx.Response(202, json={"sealed": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        adapter = backend(client)
        with pytest.raises((RuntimeError, httpx.HTTPStatusError, httpx.ReadError)):
            await adapter.release_routing_key("session", timeout_s=1)
        recovered = True
        await adapter.release_routing_key("session", timeout_s=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_routing_release_timeout_or_cancellation_drains_transport(cancel):
    entered, finished = asyncio.Event(), asyncio.Event()

    async def handle(request):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        task = asyncio.create_task(backend(client).release_routing_key("session", timeout_s=1 if cancel else 0.02))
        await asyncio.wait_for(entered.wait(), 1)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task
        assert finished.is_set()
