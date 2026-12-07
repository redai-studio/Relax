# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import itertools
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from starlette.requests import Request

from relax.components.inference_gateway import InferenceGateway
from relax.engine.inference.executor import AdmittedRequest
from relax.engine.inference.types import Role


class _Owner:
    def __init__(self) -> None:
        self.inflight: set[str] = set()
        permits = itertools.count()

        async def admit_request(model, route_key, replica_cursor=None, target=None):
            permit = f"permit-{next(permits)}"
            self.inflight.add(permit)
            return "http://router", "model-a", True, permit

        async def complete_request(permit):
            self.inflight.discard(permit)

        self.dispatch = SimpleNamespace(remote=lambda role, key, method, *args: getattr(self, method).remote(*args))
        self.admit_request = SimpleNamespace(remote=admit_request)
        self.complete_request = SimpleNamespace(remote=complete_request)


async def _use_upstream(gateway: InferenceGateway, upstream) -> None:
    await gateway._client.aclose()
    gateway._client = gateway._executors["default"].client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))


@pytest.mark.asyncio
async def test_gateway_refused_admission_returns_retryable_503_without_forwarding() -> None:
    owner = _Owner()

    async def reject(*_args):
        raise RuntimeError("model offloaded")

    owner.admit_request.remote = reject
    gateway = InferenceGateway(Role.ROLLOUT, managers={"default": owner})

    def upstream(_request):
        pytest.fail("rejected requests must not reach the offloaded engine")

    await _use_upstream(gateway, upstream)
    try:
        response = await gateway.proxy(_request({"model": "model-a", "input_ids": [1]}), "generate")
        assert response.status_code == 503
        assert response.headers["retry-after"] == "1"
        assert json.loads(response.body)["error"]["code"] == "unavailable"
        assert not owner.inflight
    finally:
        await gateway.close()


def _request(payload: dict, headers: tuple[tuple[bytes, bytes], ...] = ()) -> Request:
    body = json.dumps(payload).encode()

    async def receive():
        return {"type": "http.request", "body": body}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/generate",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *headers,
            ],
        },
        receive,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_error", [False, True])
async def test_gateway_stream_disconnect_aborts_backend_request(stream_error) -> None:
    owner = _Owner()
    owner.inflight.add("disconnected")
    finished = asyncio.Event()
    sent = asyncio.Event()

    owner.end_error_stream = SimpleNamespace(remote=AsyncMock())
    retain = AsyncMock()
    owner.retain_unfinished_request = SimpleNamespace(remote=retain)

    gateway = InferenceGateway(Role.ROLLOUT, managers={"default": owner})

    def transport(request):
        if request.url.path == "/workers":
            return httpx.Response(200, json={"workers": [{"url": "http://engine"}]})
        assert str(request.url) == "http://engine/abort_request"
        assert json.loads(request.content) == {"rid": "engine-rid"}
        assert owner.inflight == {"disconnected"}
        finished.set()
        return httpx.Response(200)

    await _use_upstream(gateway, transport)

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"data: first\n\n"
            await finished.wait()
            if stream_error:
                yield b'data: {"error": "invalid second prompt"}\n\n'
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            await asyncio.sleep(0)

    upstream = httpx.Response(200, stream=Stream())
    admitted = AdmittedRequest("model-a", "http://router", True, "disconnected", "engine-rid", dispatched=True)
    response = gateway._stream_response(upstream, admitted, gateway._executors["default"])

    async def send(message):
        await asyncio.sleep(0)
        if message["type"] == "http.response.body":
            sent.set()

    async def receive():
        await sent.wait()
        return {"type": "http.disconnect"}

    try:
        await response({"type": "http", "asgi": {"spec_version": "2.0"}}, receive, send)
        await asyncio.wait_for(finished.wait(), timeout=1)
        retain.assert_awaited_once_with("disconnected", "model-a", ("engine-rid",))
        assert owner.inflight == ({"disconnected"} if stream_error else set())
        assert owner.end_error_stream.remote.await_count == int(stream_error)
        assert upstream.is_closed
    finally:
        await gateway.close()
