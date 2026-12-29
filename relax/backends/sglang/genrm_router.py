# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""DP-aware SGLang routing for managed and standalone GenRM engines.

Run one relay next to each engine and one gateway with the native SGLang
router. Only the native router assigns workers and data-parallel ranks.
"""

import argparse
import asyncio
import hashlib
import hmac
import json
import math
import multiprocessing
import os
import secrets
import socket
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from inspect import signature
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx
from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, TCPConnector, web

from relax.utils.async_utils import run
from relax.utils.http_utils import (
    _wrap_ipv6,
    aiohttp_json_post_kwargs,
    get_host_info,
    is_port_available,
    run_router,
    terminate_process,
)
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from multiprocessing.synchronize import Event

    from sglang_router.launch_router import RouterArgs


logger = get_logger(__name__)
_CHAT = "/v1/chat/completions"
_INACTIVE = "X-Relax-GenRM-Inactive"
_CLIENT = web.AppKey("client", ClientSession)
_DISCOVERY_FIELDS = {
    "dp_size",
    "attn_dp_size",
    "tp_size",
    "pp_size",
    "model_type",
    "model_path",
    "served_model_name",
    "is_generation",
    "context_length",
}


def _base_url(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or not parsed.port
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Expected a worker base URL with scheme, host and port")
    return url.rstrip("/")


def router_args(
    worker_urls: list[str], *, api_key: str, port: int, prometheus_port: int, timeout: int
) -> "RouterArgs":
    """Configure a native router for a fixed GenRM pool or standalone gateway."""
    from sglang_router.launch_router import RouterArgs

    missing = {"assignment_mode", "max_idle_secs"} - signature(RouterArgs).parameters.keys()
    if missing:
        raise RuntimeError(
            f"GenRM routing requires sglang-router>=0.3.2. RouterArgs lacks {', '.join(sorted(missing))}."
        )

    return RouterArgs(
        host="127.0.0.1",
        port=port,
        prometheus_host="127.0.0.1",
        prometheus_port=prometheus_port,
        worker_urls=worker_urls,
        dp_aware=True,
        policy="manual",
        assignment_mode="min_load",
        max_idle_secs=600,
        api_key=api_key,
        disable_retries=True,
        # Router 0.3.2 counts invalid client prompts (4xx) as worker failures.
        # Keep periodic health checks enabled to remove unhealthy engines.
        disable_circuit_breaker=True,
        history_backend="none",
        log_level="warn",
        worker_startup_check_interval=3,
        health_check_timeout_secs=20,
        request_timeout_secs=timeout,
        shutdown_grace_period_secs=5,
    )


@dataclass(frozen=True)
class GenRMRoute:
    """One instance's generation endpoint and physical heads for aborts."""

    url: str
    model: str
    engine_urls: tuple[str, ...]
    api_key: str = field(repr=False)

    def headers(self, routing_key: str | None = None) -> dict[str, str]:
        # Manual policy picks a random replica when the key is missing.
        return {"Authorization": f"Bearer {self.api_key}", "X-SMG-Routing-Key": routing_key or uuid.uuid4().hex}

    @staticmethod
    def inactive(response: httpx.Response) -> bool:
        return response.status_code == 503 and response.headers.get(_INACTIVE) == "1"


def _registered(workers: list[dict], expected: set[str], model: str) -> bool:
    healthy = {w["url"] for w in workers if w["is_healthy"] and w["model_id"] == model}
    return len(workers) == len(expected) and healthy == expected


class ManagedGenRMRouter:
    """Keep the cached HTTP endpoint bound for the manager's lifetime."""

    def __init__(self) -> None:
        self._client_key = secrets.token_urlsafe(32)
        self._gateway: web.AppRunner | None = None
        self._url: str
        self._backend: ClientSession | None = None
        self._process: multiprocessing.Process | None = None
        self.route: GenRMRoute | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.is_alive()

    async def _forward(self, request: web.Request) -> web.Response:
        # Never forward a slow upload into a different generation of workers.
        backend = self._backend
        if backend is None or not self.running:
            raise web.HTTPServiceUnavailable(headers={_INACTIVE: "1"})
        body = await request.read()
        if backend is not self._backend or not self.running:
            raise web.HTTPServiceUnavailable(headers={_INACTIVE: "1"})
        headers = {"Content-Type": "application/json"}
        for name in ("X-SMG-Routing-Key", "X-Relax-GenRM-Rid"):
            if name in request.headers:
                headers[name] = request.headers[name]
        async with backend.post(request.path, data=body, headers=headers, allow_redirects=False) as response:
            return web.Response(status=response.status, body=await response.read(), content_type="application/json")

    async def _activate(self, url: str, worker_key: str) -> str:
        if self._gateway is None:
            app = _protected_app(self._client_key)
            app.router.add_post("/generate", self._forward)
            app.router.add_post(_CHAT, self._forward)
            self._gateway, self._url = await _listen(app, get_host_info()[1])
        self._backend = _session(worker_key, timeout=1830, base_url=url)
        return self._url

    async def _deactivate(self) -> None:
        backend, self._backend = self._backend, None
        if backend is not None:
            await backend.close()

    def pause(self) -> None:
        """Fence the native router without releasing the address cached by callers."""
        self.route = None
        if self._backend is not None:
            run(self._deactivate())
        if self._process is not None:
            terminate_process(self._process, timeout=6)
            self._process = None

    def stop(self) -> None:
        self.pause()
        if self._gateway is not None:
            run(self._gateway.cleanup())
            self._gateway = None

    def start(
        self,
        workers: list[str],
        *,
        worker_key: str,
        model: str,
        dp_size: int,
        engine_urls: tuple[str, ...],
        timeout: float,
    ) -> GenRMRoute:
        """Publish the route only after every head and attention rank is healthy."""
        if not workers or len(set(workers)) != len(workers) or len(workers) != len(engine_urls):
            raise RuntimeError("Expected one distinct relay per live GenRM engine")
        self.pause()
        expected = {f"{worker}@{rank}" for worker in workers for rank in range(dp_size)}
        deadline = time.monotonic() + timeout
        context = multiprocessing.get_context("spawn")
        try:
            for _ in range(3):
                # Native SGLang takes a port number, not an inherited socket.
                with (
                    socket.create_server(("127.0.0.1", 0)) as listener,
                    socket.create_server(("127.0.0.1", 0)) as metrics,
                ):
                    port, metrics_port = listener.getsockname()[1], metrics.getsockname()[1]
                config = router_args(
                    workers, api_key=worker_key, port=port, prometheus_port=metrics_port, timeout=1800
                )
                started = context.Event()
                process = context.Process(target=_run_managed_router, args=(config, started), daemon=True)
                process.start()
                self._process = process
                url = f"http://127.0.0.1:{port}"
                if _wait_for_workers(process, started, config, expected, model, deadline):
                    endpoint = run(self._activate(url, worker_key))
                    self.route = GenRMRoute(endpoint, model, engine_urls, self._client_key)
                    return self.route
                self.pause()
                logger.warning("GenRM router exited before registration on port %d", port)
            raise RuntimeError("GenRM router failed to start on three candidate ports")
        except BaseException:
            self.pause()
            raise


def _run_managed_router(config: "RouterArgs", started: "Event") -> None:
    # Before exec, even a spawn child can briefly inherit the parent's listeners.
    started.set()
    run_router(config)


def _wait_for_workers(
    process: multiprocessing.Process,
    started: "Event",
    config: "RouterArgs",
    expected: set[str],
    model: str,
    deadline: float,
) -> bool:
    """A competing listener must never receive an authenticated readiness probe."""
    import psutil

    with httpx.Client(trust_env=False, timeout=3, headers={"Authorization": f"Bearer {config.api_key}"}) as client:
        while process.is_alive():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"GenRM router did not register {len(expected)} ranks")
            if not started.wait(timeout=0.2):
                continue
            try:
                listeners = psutil.Process(process.pid).net_connections(kind="tcp")
                if any(c.status == psutil.CONN_LISTEN and c.laddr == (config.host, config.port) for c in listeners):
                    response = client.get(f"http://{config.host}:{config.port}/workers")
                    if response.status_code == 200 and _registered(response.json()["workers"], expected, model):
                        return True
            except psutil.NoSuchProcess:
                return False
            except httpx.TransportError:
                pass
            time.sleep(0.2)
    return False


def _routing_key(payload: dict[str, Any], prefix_chars: int, prefix_limit: int | None) -> str:
    # A fresh key gets a least-loaded assignment. Prefix affinity is opt-in.
    if prefix_chars and (prefix_limit is None or payload.get("max_completion_tokens") == prefix_limit):
        text = "".join(m["content"] for m in payload["messages"] if isinstance(m.get("content"), str))
        if len(text) >= prefix_chars:
            return hashlib.sha256(text[:prefix_chars].encode("utf-8", "surrogatepass")).hexdigest()
    return uuid.uuid4().hex


def _protected_app(api_key: str) -> web.Application:
    if not api_key or not api_key.strip():
        raise ValueError("GenRM requires a non-empty API key")

    @web.middleware
    async def protect(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        if request.path != "/health":
            auth = request.headers.get("Authorization", "")
            supplied = auth[7:] if auth.startswith("Bearer ") else request.headers.get("api-key", "")
            if not hmac.compare_digest(supplied.encode(), api_key.encode()):
                raise web.HTTPForbidden
        try:
            return await handler(request)
        except asyncio.TimeoutError:
            raise web.HTTPGatewayTimeout from None
        except ClientError:
            raise web.HTTPBadGateway from None

    return web.Application(client_max_size=64 * 1024 * 1024, middlewares=[protect])


def _session(upstream_key: str | None, timeout: int, *, base_url: str | None = None) -> ClientSession:
    return ClientSession(
        base_url=base_url,
        trust_env=False,
        headers={"Authorization": f"Bearer {upstream_key}"} if upstream_key else {},
        connector=TCPConnector(limit=0),
        timeout=ClientTimeout(total=timeout),
        cookie_jar=DummyCookieJar(),
    )


def _proxy(api_key: str, upstream_key: str | None, timeout: int) -> web.Application:
    async def lifetime(app: web.Application) -> AsyncIterator[None]:
        async with _session(upstream_key, timeout) as client:
            app[_CLIENT] = client
            yield

    app = _protected_app(api_key)
    app.cleanup_ctx.append(lifetime)
    return app


def prepare_chat_request(data: dict[str, Any], model: str) -> dict[str, Any]:
    """Validate client data before it reaches the native router's typed chat schema."""
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("messages"), list)
        or not all(isinstance(message, dict) for message in data["messages"])
    ):
        raise ValueError("Expected chat messages")
    if data.get("stream"):
        raise ValueError("GenRM requires non-streaming completions")
    if data.get("model", model) != model or data.get("lora_path"):
        raise ValueError("Expected the configured GenRM model")
    if "data_parallel_rank" in data or "routed_dp_rank" in data:
        raise ValueError("Only the router can assign DP ranks")
    payload = {**data, "model": model}
    # Router 0.3.2 accepts string effort only. The relay restores numeric values.
    effort = data.get("reasoning_effort")
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        payload["reasoning_effort"] = str(effort)
    return payload


async def _payload(request: web.Request, *, chat: bool = True) -> dict[str, Any]:
    try:
        data = await request.json()
    except ValueError:
        raise web.HTTPBadRequest(text="Invalid JSON") from None
    if not isinstance(data, dict) or data.get("stream") or (chat and not data.get("model")):
        raise web.HTTPBadRequest(text="Invalid non-streaming GenRM request")
    return data


async def _forward(request: web.Request, url: str, payload: dict[str, Any], headers: dict[str, str]) -> web.Response:
    kwargs = aiohttp_json_post_kwargs(payload)
    kwargs["headers"].update(headers)
    async with request.app[_CLIENT].post(url + _CHAT, **kwargs, allow_redirects=False) as response:
        raw = await response.read()
        if response.status == 200:
            try:
                result = json.loads(raw)
            except ValueError:
                raise web.HTTPBadGateway(text="Invalid completion") from None
            if not isinstance(result, dict) or result.get("model") != payload.get("model"):
                raise web.HTTPBadGateway(text="Unexpected GenRM model")
        return web.Response(status=response.status, body=raw, content_type="application/json")


def create_relay(
    engine_url: str,
    *,
    dp_size: int,
    api_key: str,
    engine_key: str | None = None,
    timeout: int = 3600,
    managed_model: str | None = None,
) -> web.Application:
    """Translate native router DP assignments to the SGLang chat API."""
    engine_url = _base_url(engine_url)
    if dp_size <= 0:
        raise ValueError("DP size must be positive")
    app = _proxy(api_key, engine_key, timeout)

    async def metadata(request: web.Request, path: str) -> dict[str, Any]:
        async with request.app[_CLIENT].get(engine_url + path, timeout=20, allow_redirects=False) as response:
            if response.status != 200:
                raise web.HTTPServiceUnavailable(text="GenRM metadata unavailable")
            try:
                data = await response.json()
            except ValueError:
                raise web.HTTPBadGateway from None
        if not isinstance(data, dict):
            raise web.HTTPBadGateway
        return data

    async def info(request: web.Request) -> web.Response:
        if request.path == "/health":
            async with request.app[_CLIENT].get(
                engine_url + request.path, timeout=20, allow_redirects=False
            ) as response:
                return web.Response(status=response.status)
        data = await metadata(request, request.path)
        if request.path == "/server_info":
            # Match discover_dp.rs for both legacy DP and split attention DP.
            replicas, attention = data.get("dp_size"), data.get("attn_dp_size", 1)
            if (
                type(replicas) is not int
                or type(attention) is not int
                or (replicas, attention) not in ((1, dp_size), (dp_size, 1))
            ):
                raise web.HTTPServiceUnavailable(text="Inconsistent GenRM DP width")
            # Stock 0.3.2 discovers ranks from dp_size alone. The Relax build
            # also accepts this layout, with no second factor of attention DP.
            data.update(dp_size=dp_size, attn_dp_size=1)
        # Never register engine credentials or its full launch configuration.
        return web.json_response({k: data[k] for k in _DISCOVERY_FIELDS if k in data})

    async def check_model(request: web.Request, expected: str) -> None:
        # SGLang echoes the client's model in chat responses. /model_info reads
        # the live identity, including weight swaps, without polling schedulers.
        current = await metadata(request, "/model_info")
        actual = current.get("served_model_name") or current.get("model_path")
        if (
            not isinstance(actual, str)
            or not actual
            or actual != expected
            or (managed_model and actual != managed_model)
        ):
            raise web.HTTPServiceUnavailable(text="Unexpected GenRM engine model")

    def pop_rank(data: dict[str, Any]) -> int:
        ranks = [data.pop(k) for k in ("routed_dp_rank", "data_parallel_rank") if k in data]
        if not ranks or any(type(r) is not int or not 0 <= r < dp_size or r != ranks[0] for r in ranks):
            raise web.HTTPBadRequest(text="Missing or invalid DP rank")
        return ranks[0]

    async def chat(request: web.Request) -> web.Response:
        data = await _payload(request)
        rank = pop_rank(data)
        effort = data.get("reasoning_effort")
        if isinstance(effort, str):
            try:
                numeric = float(effort)
            except ValueError:
                pass  # Named effort tiers are strings.
            else:
                if not math.isfinite(numeric):
                    raise web.HTTPBadRequest(text="Invalid reasoning effort")
                data["reasoning_effort"] = numeric
        await check_model(request, data["model"])
        return await _forward(request, engine_url, data, {"X-Data-Parallel-Rank": str(rank)})

    if managed_model:

        async def generate(request: web.Request) -> web.Response:
            data = await _payload(request, chat=False)
            # The native router emits the old key. Turbo accepts only the canonical one.
            data["routed_dp_rank"] = pop_rank(data)
            await check_model(request, managed_model)
            async with request.app[_CLIENT].post(
                engine_url + "/generate", **aiohttp_json_post_kwargs(data), allow_redirects=False
            ) as response:
                return web.Response(
                    status=response.status, body=await response.read(), content_type="application/json"
                )

        app.router.add_post("/generate", generate)
    for path in ("/health", "/model_info", "/server_info"):
        app.router.add_get(path, info)
    app.router.add_post(_CHAT, chat)
    return app


async def start_managed_relay(
    host: str,
    engine_url: str,
    *,
    dp_size: int,
    api_key: str,
    engine_key: str | None,
    model: str,
) -> tuple[web.AppRunner, str]:
    """Run one adapter on the existing engine actor's background loop."""
    app = create_relay(engine_url, dp_size=dp_size, api_key=api_key, engine_key=engine_key, managed_model=model)
    return await _listen(app, host)


async def _listen(app: web.Application, host: str) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True, shutdown_timeout=2)
    await runner.setup()
    try:
        await web.TCPSite(runner, host.strip("[]"), 0).start()
        return runner, f"http://{_wrap_ipv6(host)}:{runner.addresses[0][1]}"
    except BaseException:
        await runner.cleanup()
        raise


def create_gateway(
    router_url: str,
    *,
    worker_urls: list[str],
    dp_size: int,
    model: str,
    api_key: str,
    router_key: str,
    prefix_chars: int = 0,
    prefix_limit: int | None = None,
    timeout: int = 3600,
) -> web.Application:
    """Expose one model through a loopback native router and its worker relays."""
    router_url = _base_url(router_url)
    workers = [_base_url(url) for url in worker_urls]
    if not workers or len(set(workers)) != len(workers) or dp_size <= 0:
        raise ValueError("Use distinct worker URLs and a positive DP size")
    if not model or not router_key or prefix_chars < 0 or (prefix_limit is not None and not prefix_chars):
        raise ValueError("Expected a model, router key and valid prefix settings")
    app = _proxy(api_key, router_key, timeout)
    expected = {f"{url}@{rank}" for url in workers for rank in range(dp_size)}

    async def health(request: web.Request) -> web.Response:
        try:
            async with request.app[_CLIENT].get(
                router_url + "/workers", timeout=10, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise web.HTTPServiceUnavailable
                registered = (await response.json())["workers"]
            ready = _registered(registered, expected, model)
        except (ClientError, asyncio.TimeoutError, KeyError, TypeError, ValueError):
            raise web.HTTPServiceUnavailable from None
        if not ready:
            raise web.HTTPServiceUnavailable
        return web.Response()

    async def chat(request: web.Request) -> web.Response:
        try:
            data = prepare_chat_request(await _payload(request), model)
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        key = request.headers.get("X-SMG-Routing-Key") or _routing_key(data, prefix_chars, prefix_limit)
        return await _forward(request, router_url, data, {"X-SMG-Routing-Key": key})

    app.router.add_get("/health", health)
    app.router.add_post(_CHAT, chat)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    relay = roles.add_parser("relay", help="Run next to an engine")
    relay.add_argument("--engine-url", required=True)
    serve = roles.add_parser("serve", help="Run the gateway and native SGLang router")
    serve.add_argument("--worker-urls", nargs="+", required=True, help="Relay base URLs")
    serve.add_argument("--model", required=True, help="Served model name shared by all workers")
    serve.add_argument("--router-port", type=int, default=31101)
    serve.add_argument("--prometheus-port", type=int, default=31111)
    serve.add_argument("--prefix-chars", type=int, default=0, help="Group requests by this many text characters")
    serve.add_argument("--prefix-limit", type=int, help="Restrict prefix grouping to this max_completion_tokens value")
    for role, port in ((relay, 31020), (serve, 31100)):
        role.add_argument("--host", default="127.0.0.1")
        role.add_argument("--port", type=int, default=port)
        role.add_argument("--dp-size", type=int, required=True, help="Number of routable ranks per engine")
        role.add_argument("--timeout", type=int, default=3600, help="Request timeout in seconds")
    args = parser.parse_args()
    key = os.getenv("GENRM_ROUTER_API_KEY")
    if not key or args.dp_size < 1 or args.timeout < 1:
        parser.error("Set GENRM_ROUTER_API_KEY and provide a positive DP size and timeout")
    if args.role == "relay":
        app = create_relay(
            args.engine_url,
            dp_size=args.dp_size,
            api_key=key,
            engine_key=os.getenv("GENRM_ENGINE_API_KEY"),
            timeout=args.timeout,
        )
        web.run_app(app, host=args.host, port=args.port, access_log=None, handler_cancellation=True)
        return

    workers = [_base_url(url) for url in args.worker_urls]
    ports = {args.port, args.router_port, args.prometheus_port}
    if len(ports) != 3 or not all(0 < p < 65536 and is_port_available(p) for p in ports):
        parser.error("Gateway, router and metrics ports must be distinct and available")
    config = router_args(
        workers, api_key=key, port=args.router_port, prometheus_port=args.prometheus_port, timeout=args.timeout
    )
    app = create_gateway(
        f"http://127.0.0.1:{args.router_port}",
        worker_urls=workers,
        dp_size=args.dp_size,
        model=args.model,
        api_key=os.getenv("GENRM_CLIENT_API_KEY") or key,
        router_key=key,
        prefix_chars=args.prefix_chars,
        prefix_limit=args.prefix_limit,
        timeout=args.timeout + 30,
    )
    process = multiprocessing.get_context("spawn").Process(target=run_router, args=(config,))

    async def monitor(_app: web.Application) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()

        def on_exit() -> None:
            loop.remove_reader(process.sentinel)
            logger.error("Native GenRM router exited unexpectedly")
            raise web.GracefulExit

        loop.add_reader(process.sentinel, on_exit)
        try:
            yield
        finally:
            loop.remove_reader(process.sentinel)

    app.cleanup_ctx.append(monitor)
    process.start()
    try:
        logger.info("Starting GenRM gateway for %d engines with %d ranks each", len(workers), args.dp_size)
        web.run_app(app, host=args.host, port=args.port, access_log=None, handler_cancellation=True)
        if not process.is_alive():
            raise SystemExit(1)
    finally:
        terminate_process(process, timeout=6)


if __name__ == "__main__":
    main()
