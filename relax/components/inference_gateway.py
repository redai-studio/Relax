# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU HTTP gateway for managed rollout."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from ray import serve
from starlette.types import ASGIApp, Receive, Scope, Send

from relax.components.rollout_api import CancelAllScaleOutRequestsRequest, ScaleInAPIRequest, ScaleOutAPIRequest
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


app = FastAPI()


class InferenceGateway:
    """HTTP ingress which admits requests through the Manager.

    The gateway owns no GPU resources and keeps no availability state of its
    own. The task inference owner for each model is the only state
    source. Admitted requests run through the shared
    :class:`~relax.engine.inference.executor.InferenceRequestExecutor`.
    """

    def __init__(
        self,
        role: str | Role,
        *,
        managers: dict[str, Any] | None = None,
        config: Any = None,
        healthy: Any = None,
        pg: Any = None,
        runtime_env: Any = None,
        data_source: Any = None,
        timeout: float | None = None,
    ) -> None:
        self.role = Role(role)
        self.config = config
        self._workload = None
        self._healthy = True
        self.step = 0
        self._tokenizers: dict[str, Any] = {}
        if managers is None and self.role is Role.ROLLOUT:
            from relax.components.rollout import RolloutWorkload

            self._workload = RolloutWorkload(healthy, pg, config, data_source, runtime_env, managed_gateway=True)
            managers = {"default": self._workload.rollout_manager}
        elif self.role is Role.GENRM:
            from relax.utils.data.processing_utils import load_tokenizer

            self._tokenizers = {
                key: load_tokenizer(spec["model_path"], trust_remote_code=True)
                for key, spec in config._genrm_instances_resolved.items()
            }
            managers = config._genrm_managers
        elif self.role is Role.TEACHER:
            managers = config._teacher_inference_managers
        self._client = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=2048))
        self._executors = {
            key: InferenceRequestExecutor(self.role, manager, self._client, model_id=key)
            for key, manager in managers.items()
        }
        self._default_key = (
            next(iter(managers)) if len(managers) == 1 else ("__default__" if self.role is Role.GENRM else "default")
        )
        self._delta_teacher = self.role is Role.TEACHER and getattr(config, "_opd_delta_pool_id", None) is not None
        if self._delta_teacher:
            self._default_key = config._opd_delta_pool_id
            self._executors = dict.fromkeys(config.opd_teacher_routes_map, self._executors[self._default_key])
        self._logger = get_logger(__name__)
        self._request_cleanups: set[asyncio.Task] = set()

    async def snapshot(self):
        if self.role is Role.ROLLOUT:
            return await self._executors["default"].snapshot()
        return await self.config._rollout_engine_manager.role_snapshot.remote(self.role)

    async def engines(self) -> dict[str, Any]:
        return (await self.snapshot()).to_dict()

    async def health(self) -> JSONResponse:
        """Report gateway liveness separately from model readiness."""
        try:
            snapshot = await self.snapshot()
        except Exception as exc:
            self._logger.warning("Inference discovery unavailable: %s", exc)
            return JSONResponse(
                {"status": "unavailable", "service": self.role.value, "model_status": "unknown"}, status_code=503
            )
        ready = any(model.admission and model.state and model.state.value == "ready" for model in snapshot.models)
        return JSONResponse(
            {
                "status": "healthy",
                "service": self.role.value,
                "model_status": "ready" if ready else "unavailable",
                "manager_epoch": snapshot.manager_epoch,
            }
        )

    async def models(self) -> dict[str, Any]:
        names = self._executors if self._delta_teacher else [m.model_id for m in (await self.snapshot()).models]
        return {
            "object": "list",
            "data": [{"id": name, "object": "model", "created": 0, "owned_by": "relax"} for name in names],
        }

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

        messages_request = self.role == Role.GENRM and path == "generate" and "messages" in payload
        if messages_request and ("input_ids" in payload or "text" in payload):
            return _json_error(400, "messages cannot be combined with input_ids or text", code="invalid_request")
        if messages_request and (
            not isinstance(payload["messages"], list)
            or (payload.get("sampling_params") is not None and not isinstance(payload["sampling_params"], dict))
        ):
            return _json_error(400, "Invalid messages or sampling_params", code="invalid_request")

        # The caller's ID only traces the request; the Manager's permit holds
        # its admission.
        trace_id = request.headers.get("x-relax-request-id") or uuid4().hex
        try:
            key = self._default_key
            if self.role is not Role.ROLLOUT:
                key = model or route_key or key
            executor = self._executors.get(key)
            if executor is None:
                return _json_error(400, f"Unknown {self.role.value} model or route", code="unknown_model")
            admitted = await executor.admit(trace_id, model=key if self._delta_teacher else model, route_key=route_key)
        except RoutingError as exc:
            return _routing_error(exc)
        response: Response | None = None
        try:
            payload.pop("route_key", None)
            if messages_request:
                payload = await self.prepare_generate_payload(
                    admitted.model_id, payload["messages"], payload.get("sampling_params")
                )
            if path == "generate":
                payload.pop("model", None)
            elif self._delta_teacher:
                payload["model"] = admitted.model_id
            # Engines run this execution's own IDs, which abort names. A caller's
            # rid is only traced: equal or prefix rids of concurrent requests
            # would collide in SGLang's abort match.
            caller_rid = payload.get("rid")
            assign_backend_rids(admitted, payload)
            if caller_rid is not None:
                self._logger.info(
                    "Inference request %s (caller rid %s) runs as %s", admitted.trace_id, caller_rid, admitted.rid
                )
            response = await self._forward_admitted(
                request, path, admitted, json.dumps(payload).encode(), executor, messages_request
            )
            return response
        finally:
            # A stream releases its own request when it ends.
            if not isinstance(response, StreamingResponse):
                await self._run_request_cleanup(executor.release(admitted))

    async def _run_request_cleanup(self, cleanup: Awaitable[None]) -> None:
        task = asyncio.ensure_future(cleanup)
        self._request_cleanups.add(task)
        task.add_done_callback(self._request_cleanups.discard)
        await asyncio.shield(task)

    async def _forward_admitted(
        self,
        request: Request,
        path: str,
        admitted: AdmittedRequest,
        body: bytes,
        executor: InferenceRequestExecutor,
        wrap_response: bool,
    ) -> Response:
        headers = _forward_headers(request)
        try:
            upstream = await executor.send(
                admitted, lambda target: self._build_upstream(request, path, target, body, headers)
            )
        except RoutingError as exc:
            return _routing_error(exc)
        except httpx.RequestError as exc:
            return _json_error(502, f"Failed to connect to inference router: {exc}", code="upstream_unavailable")
        if upstream.headers.get("content-type", "").startswith("text/event-stream"):
            return self._stream_response(upstream, admitted, executor)
        try:
            content = await executor.read(admitted, upstream)
        except httpx.RequestError as exc:
            return _json_error(502, f"Failed to read inference response: {exc}", code="upstream_unavailable")
        if wrap_response and upstream.is_success:
            data = {"response": json.loads(content).get("text", "").strip()}
            return JSONResponse(
                data, status_code=upstream.status_code, headers=_response_headers(upstream, body=False)
            )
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

    def _stream_response(
        self, response: httpx.Response, admitted: AdmittedRequest, executor: InferenceRequestExecutor
    ) -> StreamingResponse:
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
                await executor.release(admitted)
                if admitted.dispatched and not admitted.finished and response.status_code < 500:
                    # An abort ACK only confirms delivery. Keep reading the original
                    # request until SGLang reports its terminal SSE event.
                    try:
                        while not outcome.done and await read_chunk() is not None:
                            pass
                    except httpx.RequestError:
                        pass
                    if outcome.finished:
                        await executor.manager_call("complete_request", admitted.permit)
                    elif outcome.done and outcome.error:
                        await executor.manager_call("end_error_stream", admitted.permit, admitted.model_id)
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
        await self.stop()
        try:
            if self._request_cleanups:
                pending = tuple(self._request_cleanups)
                _, stalled = await asyncio.wait(pending, timeout=10)
                for task in stalled:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
        finally:
            await self._client.aclose()

    def get_genrm_manager(self, route_key: str | None = None) -> Any:
        managers = self.config._genrm_managers
        if route_key is None and len(managers) == 1:
            return next(iter(managers.values()))
        return managers[route_key or "__default__"]

    async def onload(self) -> None:
        await asyncio.gather(*(executor.manager_call("onload") for executor in self._executors.values()))

    async def offload(self) -> None:
        await asyncio.gather(*(executor.manager_call("offload") for executor in self._executors.values()))

    def set_barriers(self, *args: Any, **kwargs: Any) -> Any:
        return self._workload.set_barriers(*args, **kwargs)

    @app.get("/evaluate")
    async def evaluate(self, train_step: int) -> Any:
        return await self._workload.evaluate(train_step)

    @app.get("/predict")
    async def predict(self, train_step: int) -> Any:
        return await self._workload.predict(train_step)

    @app.get("/can_do_update_weight_for_async")
    async def can_do_update_weight_for_async(self) -> Any:
        return await self._workload.can_do_update_weight_for_async()

    @app.get("/end_update_weight")
    async def end_update_weight(self) -> Any:
        return await self._workload.end_update_weight()

    @app.get("/is_eval_done")
    async def is_eval_done(self) -> Any:
        return await self._workload.is_eval_done()

    async def prepare_generate_payload(self, model: str, messages: list, sampling: dict | None) -> dict:
        from relax.utils.genrm_client import prepare_genrm_payload

        return await prepare_genrm_payload(
            self._tokenizers[model], self.config._genrm_instances_resolved[model], messages, sampling
        )

    async def run(self) -> Any:
        if self._workload is not None:
            return await self._workload.run()
        return None

    async def stop(self) -> None:
        if self._workload is not None:
            await self._workload.stop()

    def get_step(self) -> int:
        return self.step if self._workload is None else self._workload.get_step()

    def set_step(self, step: int) -> None:
        self.step = step
        if self._workload is not None:
            self._workload.set_step(step)

    def is_healthy(self) -> bool:
        return self._healthy if self._workload is None else self._workload._healthy

    def get_rollout_manager(self) -> Any:
        if self._workload is None:
            raise RuntimeError("Only Rollout owns a workload")
        return self._workload.get_rollout_manager()

    @app.get("/get_step")
    def http_get_step(self) -> dict:
        return {"step": self.get_step()}

    @app.post("/set_step")
    def http_set_step(self, step: int) -> dict:
        self.set_step(step)
        return {"status": "ok"}

    @app.post("/stop_service")
    async def http_stop(self) -> dict:
        await self.stop()
        return {"status": "ok"}

    @app.post("/scale_out")
    async def scale_out(self, request: ScaleOutAPIRequest) -> Any:
        return await self._workload.scale_out(request)

    @app.post("/scale_in")
    async def scale_in(self, request: ScaleInAPIRequest) -> Any:
        return await self._workload.scale_in(request)

    @app.get("/scale_out/{request_id}")
    async def scale_out_status(self, request_id: str) -> Any:
        return await self._workload.get_scale_out_status(request_id)

    @app.get("/scale_in/{request_id}")
    async def scale_in_status(self, request_id: str) -> Any:
        return await self._workload.get_scale_in_status(request_id)

    @app.get("/scale_out")
    async def list_scale_out_requests(self, model_name: str | None = None, status: str | None = None) -> Any:
        return await self._workload.list_scale_out_requests(model_name, status)

    @app.get("/scale_in")
    async def list_scale_in_requests(self, model_name: str | None = None, status: str | None = None) -> Any:
        return await self._workload.list_scale_in_requests(model_name, status)

    @app.post("/scale_out/{request_id}/cancel")
    async def cancel_scale_out(self, request_id: str) -> Any:
        return await self._workload.cancel_scale_out(request_id)

    @app.post("/scale_out_cancel")
    async def cancel_all_scale_out_requests(self, request: CancelAllScaleOutRequestsRequest) -> Any:
        return await self._workload.cancel_all_scale_out_requests(request)

    @app.get("/recover_rollout_engines")
    async def recover_rollout_engines(self) -> Any:
        return await self._workload.recover_rollout_engines()

    @app.get("/engines")
    async def get_engines(
        self, schema_version: int = 2, status_filter: str | None = None, model_name: str | None = None
    ) -> Any:
        if schema_version == 2 and model_name is None and status_filter is None:
            return await self.engines()
        if schema_version == 1 and self.role is Role.ROLLOUT:
            return await self._workload.rollout_manager.pool_call.remote("get_engines_info", model_name)
        if schema_version not in (1, 2):
            raise HTTPException(status_code=400, detail="Unsupported discovery schema_version")
        snapshot = await self.snapshot()
        if model_name is not None:
            snapshot = replace(
                snapshot, models=tuple(model for model in snapshot.models if model.model_id == model_name)
            )
        try:
            if schema_version == 1:
                return snapshot.to_legacy_dict(status_filter)
            return snapshot.to_dict(status_filter)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/health")
    async def get_health(self) -> JSONResponse:
        return await self.health()

    @app.get("/metrics")
    async def metrics(self) -> dict[str, Any]:
        snapshot = await self.snapshot()
        return {
            "role": self.role.value,
            "manager_epoch": snapshot.manager_epoch,
            "topology_revision": snapshot.topology_revision,
            "models": {
                model.model_id: {
                    "num_engines": len(model.replicas),
                    "admission": model.admission,
                    "state": model.state.value if model.state else "unknown",
                }
                for model in snapshot.models
            },
        }

    @app.get("/v1/models")
    async def get_models(self) -> dict:
        return await self.models()

    @app.post("/generate")
    async def generate(self, request: Request) -> Response:
        return await self.proxy(request, "generate")

    @app.post("/chat/completions")
    @app.post("/v1/chat/completions")
    async def chat_completions(self, request: Request) -> Response:
        return await self.proxy(request, "v1/chat/completions")


_ROLLOUT_ROUTES = frozenset(
    {
        "/evaluate",
        "/predict",
        "/can_do_update_weight_for_async",
        "/end_update_weight",
        "/is_eval_done",
        "/recover_rollout_engines",
        "/scale_out",
        "/scale_in",
        "/scale_out/{request_id}",
        "/scale_in/{request_id}",
        "/scale_out/{request_id}/cancel",
        "/scale_out_cancel",
    }
)


def gateway_app(role: str | Role, service: InferenceGateway | None = None) -> FastAPI:
    """Build the routes supported by this role, for Serve and OpenAPI alike."""
    from fastapi.routing import APIRoute

    result = FastAPI()
    for route in app.routes:
        if isinstance(route, APIRoute) and (Role(role) is Role.ROLLOUT or route.path not in _ROLLOUT_ROUTES):
            endpoint = route.endpoint if service is None else getattr(service, route.endpoint.__name__)
            result.add_api_route(route.path, endpoint, methods=route.methods, name=route.name)
    return result


def gateway_limits() -> dict[str, int]:
    from relax.utils.env import Envs

    return {
        "rollout": Envs.ROLLOUT_SERVE_MAX_ONGOING_REQUESTS,
        "genrm": Envs.GENRM_SERVE_MAX_ONGOING_REQUESTS,
        "teacher": Envs.TEACHER_GATEWAY_MAX_ONGOING_REQUESTS,
    }


def _limit_role_requests(app: FastAPI, limit: int) -> ASGIApp:
    slots = asyncio.Semaphore(limit)

    async def serve_request(scope: Scope, receive: Receive, send: Send) -> None:
        async with slots:
            await app(scope, receive, send)

    return serve_request


@serve.deployment(name="InferenceGateway")
@serve.ingress()
class InferenceGatewayService:
    def __init__(self, roles: tuple[str, ...], **kwargs: Any) -> None:
        self.services = {role: InferenceGateway(role, **kwargs) for role in roles}

    def __serve_build_asgi_app__(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_: FastAPI) -> AsyncIterator[None]:
            try:
                yield
            finally:
                await asyncio.gather(*(service.close() for service in self.services.values()))

        root = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
        limits = gateway_limits()
        for role, service in self.services.items():
            root.mount(f"/{role}", _limit_role_requests(gateway_app(role, service), limits[role]))
        return root

    async def run(self, role: str) -> Any:
        return await self.services[role].run()

    def get_step(self, role: str) -> int:
        return self.services[role].get_step()

    def set_step(self, step: int, role: str) -> None:
        self.services[role].set_step(step)

    def get_rollout_worker(self) -> Any:
        return self.services["rollout"]._workload.get_rollout_worker()

    async def dispose_rollout(self) -> None:
        await self.services["rollout"]._workload.dispose_rollout()

    def get_rollout_manager(self) -> Any:
        return self.services["rollout"].get_rollout_manager()

    async def drain_eval_judges(self, *, recovering: bool = False) -> None:
        await self.services["rollout"]._workload.drain_eval_judges(recovering=recovering)

    async def discard_recovery_window(self) -> None:
        await self.services["rollout"]._workload.discard_recovery_window()

    async def stop_for_recovery(self) -> list:
        return await self.services["rollout"]._workload.stop_for_recovery()

    def resume_data_source(self) -> None:
        self.services["rollout"]._workload.resume_data_source()

    def set_barriers(self, **kwargs: Any) -> Any:
        return self.services["rollout"].set_barriers(**kwargs)

    def get_genrm_manager(self, route_key: str | None = None) -> Any:
        return self.services["genrm"].get_genrm_manager(route_key)

    async def onload(self) -> None:
        await self.services["genrm"].onload()

    async def offload(self) -> None:
        await self.services["genrm"].offload()
