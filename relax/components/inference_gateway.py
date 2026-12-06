# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU HTTP gateway for managed rollout."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from relax.engine.inference.executor import (
    AdmittedRequest,
    InferenceRequestExecutor,
    StreamOutcome,
    assign_backend_rids,
)
from relax.engine.inference.routing import RoutingError
from relax.engine.inference.types import Role
from relax.utils.logging_utils import get_logger


_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
GATEWAY_REQUEST_HEADER = "x-relax-inference-gateway"


class _GatewayStreamingResponse(StreamingResponse):
    def __init__(self, content: Any, *, cleanup: Callable[[], Awaitable[None]], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._cleanup = cleanup

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Disconnect can happen before the body iterator is even entered.
            await self._cleanup()


def _json_error(status_code: int, message: str, *, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
        headers={"Retry-After": "1"} if status_code == 503 else None,
    )


def _routing_error(exc: RoutingError) -> JSONResponse:
    return _json_error(exc.status_code, str(exc), code="unavailable" if exc.status_code == 503 else "routing_error")


def _forward_headers(request: Request) -> dict[str, str]:
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS and key.lower() not in {"host", "content-length"}
    }
    headers[GATEWAY_REQUEST_HEADER] = "1"
    return headers


def _response_headers(response: httpx.Response, *, body: bool = True) -> dict[str, str]:
    """Upstream headers to relay; ``body=False`` drops those describing a body
    the Gateway rewrites."""
    dropped = _HOP_BY_HOP_HEADERS if body else _HOP_BY_HOP_HEADERS | {"content-length", "content-encoding"}
    return {key: value for key, value in response.headers.items() if key.lower() not in dropped}


class InferenceGateway:
    """HTTP ingress which admits requests through the Manager.

    The gateway owns no GPU resources and keeps no availability state of its
    own. The task inference owner behind ``manager_handle`` is the only state
    source. Admitted requests run through the shared
    :class:`~relax.engine.inference.executor.InferenceRequestExecutor`.
    """

    def __init__(
        self,
        role: str | Role,
        *,
        manager_handle: Any,
        timeout: float | None = None,
    ) -> None:
        self._executor = InferenceRequestExecutor(
            role, manager_handle, httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=2048))
        )
        self._logger = get_logger(__name__)
        self._request_cleanups: set[asyncio.Task] = set()

    @property
    def _client(self) -> httpx.AsyncClient:
        return self._executor.client

    async def engines(self) -> dict[str, Any]:
        return (await self._executor.snapshot()).to_dict()

    async def proxy(self, request: Request, path: str) -> Response:
        body = await request.body()
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError as exc:
            return _json_error(400, f"Invalid JSON request body: {exc}", code="invalid_request")
        if not isinstance(payload, dict):
            return _json_error(400, "Request body must be a JSON object", code="invalid_request")
        model, route_key = payload.get("model"), payload.get("route_key")
        if (model is not None and not isinstance(model, str)) or (
            route_key is not None and not isinstance(route_key, str)
        ):
            return _json_error(400, "model and route_key must be strings", code="invalid_request")

        # The caller's ID only traces the request; the Manager's permit holds
        # its admission.
        trace_id = request.headers.get("x-relax-request-id") or uuid4().hex
        try:
            admitted = await self._executor.admit(trace_id, model=model, route_key=route_key)
        except RoutingError as exc:
            return _routing_error(exc)
        response: Response | None = None
        try:
            payload.pop("route_key", None)
            if path == "generate":
                payload.pop("model", None)
            # Engines run this execution's own IDs, which abort names. A caller's
            # rid is only traced: equal or prefix rids of concurrent requests
            # would collide in SGLang's abort match.
            caller_rid = payload.get("rid")
            assign_backend_rids(admitted, payload)
            if caller_rid is not None:
                self._logger.info(
                    "Inference request %s (caller rid %s) runs as %s", admitted.trace_id, caller_rid, admitted.rid
                )
            response = await self._forward_admitted(request, path, admitted, json.dumps(payload).encode())
            return response
        finally:
            # A stream releases its own request when it ends.
            if not isinstance(response, StreamingResponse):
                await self._run_request_cleanup(self._executor.release(admitted))

    async def _run_request_cleanup(self, cleanup: Awaitable[None]) -> None:
        task = asyncio.ensure_future(cleanup)
        self._request_cleanups.add(task)
        task.add_done_callback(self._request_cleanups.discard)
        await asyncio.shield(task)

    async def _forward_admitted(self, request: Request, path: str, admitted: AdmittedRequest, body: bytes) -> Response:
        headers = _forward_headers(request)
        try:
            upstream = await self._executor.send(
                admitted, lambda target: self._build_upstream(request, path, target, body, headers)
            )
        except RoutingError as exc:
            return _routing_error(exc)
        except httpx.RequestError as exc:
            return _json_error(502, f"Failed to connect to inference router: {exc}", code="upstream_unavailable")
        if upstream.headers.get("content-type", "").startswith("text/event-stream"):
            return self._stream_response(upstream, admitted)
        try:
            content = await self._executor.read(admitted, upstream)
        except httpx.RequestError as exc:
            return _json_error(502, f"Failed to read inference response: {exc}", code="upstream_unavailable")
        return Response(
            content=content,
            status_code=upstream.status_code,
            headers=_response_headers(upstream, body=False),
            media_type=None,
        )

    def _build_upstream(
        self, request: Request, path: str, target: str, body: bytes, headers: dict[str, str]
    ) -> httpx.Request:
        upstream_url = f"{target}/{path.lstrip('/')}"
        if request.url.query:
            upstream_url = f"{upstream_url}?{request.url.query}"
        return self._client.build_request(request.method, upstream_url, content=body, headers=headers)

    def _stream_response(self, response: httpx.Response, admitted: AdmittedRequest) -> StreamingResponse:
        chunks = response.aiter_bytes()
        pending = None
        outcome = StreamOutcome()

        async def read_chunk():
            nonlocal pending
            if pending is None:
                pending = asyncio.create_task(anext(chunks, None))
            chunk = await asyncio.shield(pending)
            pending = None
            if chunk:
                outcome.observe(chunk)
            return chunk

        async def finish() -> None:
            try:
                await self._executor.release(admitted)
                if admitted.dispatched and not admitted.finished and response.status_code < 500:
                    # An abort ACK only confirms delivery. Keep reading the original
                    # request until SGLang reports its terminal SSE event.
                    try:
                        while not outcome.done and await read_chunk() is not None:
                            pass
                    except httpx.RequestError:
                        pass
                    if outcome.finished:
                        await self._executor.manager_call("complete_request", admitted.permit)
                    elif outcome.done and outcome.error:
                        await self._executor.manager_call("end_error_stream", admitted.permit, admitted.model_id)
            finally:
                if pending is not None:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                await response.aclose()

        async def body():
            while (chunk := await read_chunk()) is not None:
                yield chunk
            admitted.finished = outcome.finished and response.status_code < 500

        async def cleanup() -> None:
            # ASGI disconnect cancels awaits in the response's scope.
            await self._run_request_cleanup(finish())

        headers = _response_headers(response, body=False)
        return _GatewayStreamingResponse(
            body(), cleanup=cleanup, status_code=response.status_code, headers=headers, media_type="text/event-stream"
        )

    async def close(self) -> None:
        try:
            if self._request_cleanups:
                pending = tuple(self._request_cleanups)
                _, stalled = await asyncio.wait(pending, timeout=10)
                for task in stalled:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            await self._client.aclose()
