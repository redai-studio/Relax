# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import asyncio
import ipaddress
import json
import multiprocessing
import os
import random
import re
import socket
import threading
import time
from argparse import Namespace
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


try:
    import orjson

    def _dumps_to_bytes(payload: dict) -> bytes:
        return orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)
except ImportError:  # pragma: no cover - orjson is normally available via sglang

    def _dumps_to_bytes(payload: dict) -> bytes:
        return json.dumps(payload).encode("utf-8")


logger = get_logger(__name__)

MAX_RETRIES = 6
# HTTPX raises these failures before sending any request bytes.
REQUEST_NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
_POSTER_STOP_TIMEOUT_S = 20
_MAX_PENDING_POSTER_CANCELLATIONS = 4096


class DistributedPostUnconfirmed(RuntimeError):
    """A distributed poster may still dispatch an admitted request."""

    def __init__(self, message: str, poster: object | None = None) -> None:
        super().__init__(message)
        self.poster = poster


@dataclass
class PostObservation:
    """Per-call retry visibility; never changes request/retry behavior."""

    token_count_complete: bool = True


post_observation: ContextVar[PostObservation | None] = ContextVar("post_observation", default=None)


def aiohttp_json_post_kwargs(payload: dict) -> dict:
    """Send pre-encoded JSON bytes with aiohttp."""
    return {
        "data": _dumps_to_bytes(payload),
        "headers": {"Content-Type": "application/json"},
    }


def router_routing_policies(args: Namespace) -> tuple[str | None, ...]:
    """Return the policies used by the primary model's router."""
    policy = getattr(args, "sglang_router_policy", None) or getattr(args, "router_policy", None)
    has_pd = getattr(args, "_sglang_router_pd_disaggregation", args.prefill_num_servers is not None)
    if has_pd:
        return (
            getattr(args, "router_prefill_policy", None) or policy,
            getattr(args, "router_decode_policy", None) or policy,
        )
    return (policy,)


def is_expected_sglang_499(error: httpx.HTTPStatusError) -> bool:
    """Return whether an HTTP error is SGLang's pre-dispatch abort.

    In SGLang v0.5.17 a ``/generate`` request that is aborted before it reaches
    the scheduler raises ``RequestAbortedError`` with status ``499`` and body
    ``{"error": {"message": "Request <rid> was aborted"}}``. Match the full
    response shape so unrelated gateway/client 499 responses remain visible.
    """
    response = error.response
    if response.status_code != 499:
        return False
    try:
        body = response.json()
    except Exception:
        # A non-JSON 499 body (e.g. an nginx "client closed request" page) is not
        # the SGLang abort contract — keep it visible.
        return False
    if not isinstance(body, dict):
        return False
    error = body.get("error")
    if not isinstance(error, dict):
        # A gateway 499 whose "error" is a string/list/number is not the SGLang
        # abort contract — keep it visible rather than crashing on ``.get``.
        return False
    message = error.get("message", "")
    # Anchored full match on SGLang's RequestAbortedError text; <rid> is a single
    # non-space token. Fail-safe: anything else surfaces as a real error.
    return isinstance(message, str) and re.fullmatch(r"Request \S+ was aborted", message) is not None


def is_router_no_available_workers(error: httpx.HTTPStatusError) -> bool:
    """Match the router response emitted before a request is dispatched."""
    if error.response.status_code != 503:
        return False
    try:
        body = error.response.json()
    except ValueError:
        return False
    return (
        isinstance(body, dict)
        and isinstance(body.get("error"), dict)
        and body["error"].get("code") == "no_available_workers"
    )


def find_available_port(base_port: int):
    port = base_port + random.randint(100, 1000)
    while True:
        if is_port_available(port):
            return port
        if port < 60000:
            port += 42
        else:
            port -= 43


def is_port_available(port):
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            s.listen(1)
            return True
        except OSError:
            return False
        except OverflowError:
            return False


def get_host_info():
    hostname = socket.gethostname()

    # if env_overwrite_local_ip := Envs.SLIME_HOST_IP:
    #     return hostname, env_overwrite_local_ip

    def _is_loopback(ip):
        return ip.startswith("127.") or ip == "::1"

    def _resolve_ip(family, test_target_ip):
        """Attempt to get the local LAN IP for the specific family (IPv4/IPv6).

        Strategy: UDP Probe (Preferred) -> Hostname Resolution (Fallback) -> None
        """

        # Strategy 1: UDP Connect Probe (Most accurate, relies on routing table)
        # Useful when the machine has a default gateway or internet access.
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as s:
                # The IP doesn't need to be reachable, but the routing table must exist.
                s.connect((test_target_ip, 80))
                ip = s.getsockname()[0]
                if not _is_loopback(ip):
                    return ip
        except Exception:
            pass  # Route unreachable or network error, move to next strategy.

        # Strategy 2: Hostname Resolution (Fallback for offline clusters)
        # Useful for offline environments where UDP connect fails but /etc/hosts is configured.
        try:
            # getaddrinfo allows specifying the family (AF_INET or AF_INET6)
            # Result format: [(family, type, proto, canonname, sockaddr), ...]
            infos = socket.getaddrinfo(hostname, None, family=family, type=socket.SOCK_STREAM)

            for info in infos:
                ip = info[4][0]  # The first element of sockaddr is the IP
                # Must filter out loopback addresses to avoid "127.0.0.1" issues
                if not _is_loopback(ip):
                    return ip
        except Exception:
            pass

        return None

    prefer_ipv6 = Envs.SLIME_PREFER_IPV6
    local_ip = None
    final_fallback = "127.0.0.1"

    if prefer_ipv6:
        # [Strict Mode] IPv6 Only
        # 1. Try UDP V6 Probe
        # 2. Try Hostname Resolution (V6)
        # If failed, fallback to V6 loopback. Never mix with V4.
        local_ip = _resolve_ip(socket.AF_INET6, "2001:4860:4860::8888")
        final_fallback = "::1"
    else:
        # [Strict Mode] IPv4 Only (Default)
        # 1. Try UDP V4 Probe
        # 2. Try Hostname Resolution (V4)
        # If failed, fallback to V4 loopback. Never mix with V6.
        local_ip = _resolve_ip(socket.AF_INET, "8.8.8.8")
        final_fallback = "127.0.0.1"

    return hostname, local_ip or final_fallback


def _wrap_ipv6(host):
    """Wrap IPv6 address in [] if needed."""
    try:
        ipaddress.IPv6Address(host.strip("[]"))
        return f"[{host.strip('[]')}]"
    except ipaddress.AddressValueError:
        return host


def router_worker_base_url(url: str) -> str:
    """Convert a router worker identity URL to its reachable base URL."""
    base_url, separator, dp_rank = url.rpartition("@")
    if not (separator and dp_rank.isascii() and dp_rank.isdigit()):
        return url

    try:
        parsed_base_url = urlsplit(base_url)
        has_explicit_port = parsed_base_url.port is not None
    except ValueError:
        return url

    if (
        parsed_base_url.scheme in {"http", "https"}
        and parsed_base_url.hostname
        and has_explicit_port
        and parsed_base_url.path in {"", "/"}
        and not parsed_base_url.query
        and not parsed_base_url.fragment
    ):
        return base_url
    return url


def router_worker_base_urls(urls: Iterable[str]) -> list[str]:
    """Convert worker identity URLs to stable, deduplicated base URLs."""
    return list(dict.fromkeys(router_worker_base_url(url) for url in urls))


async def get_router_worker_urls(router_base: str) -> list[str]:
    """Discover reachable, deduplicated worker URLs from the native router."""
    response = await get(f"{router_base}/workers")
    return router_worker_base_urls(worker["url"] for worker in response["workers"])


def run_router(args):
    try:
        from sglang_router.launch_router import launch_router

        router = launch_router(args)
        if router is None:
            return 1
        return 0
    except Exception as e:
        logger.info(e)
        return 1


def terminate_process(process: multiprocessing.Process, timeout: float = 1.0) -> None:
    """Terminate a process gracefully, with forced kill as fallback.

    Args:
        process: The process to terminate
        timeout: Seconds to wait for graceful termination before forcing kill
    """
    if not process.is_alive():
        return

    process.terminate()
    process.join(timeout=timeout)
    if process.is_alive():
        process.kill()
        process.join()


_http_client: httpx.AsyncClient | None = None
_client_concurrency: int = 0

# Optional Ray-based distributed POST dispatch
_distributed_post_enabled: bool = False
_post_actors: list[object] = []
_post_actor_idx: int = 0


@dataclass(frozen=True)
class _PosterProcess:
    node_id: str
    pid: int
    start_ticks: int
    pid_namespace: int


@dataclass(frozen=True)
class _PosterShutdownTarget:
    actor: object
    process: _PosterProcess


_poster_processes: dict[int, _PosterProcess | Awaitable[_PosterProcess | None] | None] = {}


@dataclass
class _PosterRequests:
    active: int = 0
    stop: asyncio.Task | None = None
    process: _PosterProcess | None = None


# The RolloutWorker dispatches on one event loop. Keep receipts until the
# last request dispatched to this actor has observed its outcome.
_poster_requests: dict[int, _PosterRequests] = {}


def _next_actor():
    global _post_actor_idx
    if not _post_actors:
        return None
    actor = _post_actors[_post_actor_idx % len(_post_actors)]
    _post_actor_idx = (_post_actor_idx + 1) % len(_post_actors)
    return actor


async def _post(client, url, payload, max_retries=MAX_RETRIES, headers=None, fail_fast_no_workers=False):
    retry_count = 0
    while retry_count < max_retries:
        response = None
        try:
            response = await client.post(url, json=payload or {}, headers=headers)
            response.raise_for_status()
            content = await response.aread()
            try:
                output = json.loads(content)
            except json.JSONDecodeError:
                output = content.decode() if isinstance(content, bytes) else content
        except Exception as e:
            observation = post_observation.get()
            if observation is not None:
                observation.token_count_complete = False
            retry_count += 1

            status_code = None
            if isinstance(e, httpx.HTTPStatusError):
                status_code = e.response.status_code
                if fail_fast_no_workers and is_router_no_available_workers(e):
                    raise
                is_retryable_http_error = status_code >= 500 or status_code in {408, 409, 425, 429}
                if not is_retryable_http_error:
                    logger.info(
                        "HTTP POST failed error_type=%s status_code=%s attempt=%s max_attempts=%s retryable=False",
                        type(e).__name__,
                        status_code,
                        retry_count,
                        max_retries,
                    )
                    raise

            logger.info(
                "HTTP POST failed error_type=%s status_code=%s attempt=%s max_attempts=%s",
                type(e).__name__,
                status_code,
                retry_count,
                max_retries,
            )
            if retry_count >= max_retries:
                logger.info("HTTP POST max attempts reached max_attempts=%s", max_retries)
                raise e
            await asyncio.sleep(1)
            continue
        finally:
            if response is not None:
                await response.aclose()
        break

    return output


async def _post_with_error_envelope(
    client, url, payload, max_retries=MAX_RETRIES, headers=None, fail_fast_no_workers=False
):
    """Carry HTTP errors across Ray without pickling httpx.HTTPStatusError."""
    try:
        return 0, await _post(client, url, payload, max_retries, headers, fail_fast_no_workers)
    except httpx.HTTPStatusError as error:
        return error.response.status_code, error.response.text


def init_http_client(args):
    """Initialize HTTP client and optionally enable distributed POST via
    Ray."""
    global _http_client, _client_concurrency, _distributed_post_enabled
    if not args.rollout_num_gpus:
        return

    _client_concurrency = args.sglang_server_concurrency * args.rollout_num_gpus // args.rollout_num_gpus_per_engine
    if _http_client is None:
        _http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=_client_concurrency),
            timeout=httpx.Timeout(None),
        )

    # Optionally initialize distributed POST via Ray without changing interfaces
    if args.use_distributed_post:
        _init_ray_distributed_post(args)
        _distributed_post_enabled = True


def _init_ray_distributed_post(args):
    """Initialize one or more Ray async actors per node for HTTP POST.

    Uses NodeAffinitySchedulingStrategy to place actors on alive Ray nodes.
    Creates ``args.num_gpus_per_node`` actors per node.
    """
    global _post_actors
    if _post_actors:
        return  # Already initialized

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    # Discover alive nodes
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    if not nodes:
        raise RuntimeError("No alive Ray nodes to place HTTP POST actors.")

    # Define the async actor
    @ray.remote(concurrency_groups={"control": 1})
    class _HttpPosterActor:
        def __init__(self, concurrency: int):
            # Lazy creation to this actor's event loop
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=max(1, concurrency)),
                timeout=httpx.Timeout(None),
            )
            self._requests_lock = threading.Lock()
            self._stopped = False
            self._active_requests: dict[str, asyncio.Task] = {}
            self._cancelled_requests: set[str] = set()

        async def do_post(self, url, payload, max_retries=MAX_RETRIES, headers=None, fail_fast_no_workers=False):
            return await _post_with_error_envelope(
                self._client, url, payload, max_retries, headers, fail_fast_no_workers
            )

        @ray.method(concurrency_group="control")
        async def process_info(self) -> _PosterProcess | None:
            pid = os.getpid()
            try:
                return _PosterProcess(
                    ray.get_runtime_context().get_node_id(),
                    pid,
                    _process_start_ticks(pid),
                    os.stat("/proc/self/ns/pid").st_ino,
                )
            except OSError:
                return None

        async def do_request(self, url, body, headers, request_id: str):
            task = asyncio.current_task()
            assert task is not None
            with self._requests_lock:
                if self._stopped or request_id in self._cancelled_requests:
                    self._cancelled_requests.discard(request_id)
                    return None, [], b"", ("PoolTimeout", "Distributed HTTP request did not dispatch")
                self._active_requests[request_id] = task
            try:
                return await _request_once(self._client, url, body, headers)
            finally:
                with self._requests_lock:
                    self._active_requests.pop(request_id)

        @ray.method(concurrency_group="control")
        async def cancel_request(self, request_id: str) -> bool:
            with self._requests_lock:
                if self._stopped:
                    return False
                active = self._active_requests.get(request_id)
                if active is None:
                    # The work RPC may still be queued or in transit. Retain
                    # its marker until it arrives, or retire at the cap.
                    if len(self._cancelled_requests) >= _MAX_PENDING_POSTER_CANCELLATIONS:
                        return False
                    self._cancelled_requests.add(request_id)
                    return True
            await self._cancel_active((active,))
            return True

        @ray.method(concurrency_group="control")
        async def stop_requests(self) -> None:
            # A control RPC must run even when all request slots are occupied.
            with self._requests_lock:
                self._stopped = True
                active = tuple(self._active_requests.values())
                self._cancelled_requests.clear()
            await self._cancel_active(active)

        async def _cancel_active(self, active: tuple[asyncio.Task, ...]) -> None:
            if active:

                async def cancel_active() -> None:
                    for task in active:
                        task.cancel()
                    await asyncio.gather(*active, return_exceptions=True)

                stopped = asyncio.run_coroutine_threadsafe(cancel_active(), active[0].get_loop())
                await asyncio.shield(asyncio.wrap_future(stopped))

    # Create actors per node
    created = []
    total_actors = max(1, len(nodes) * args.num_gpus_per_node)
    per_actor_conc = max(1, (_client_concurrency + total_actors - 1) // total_actors)

    for node in nodes:
        node_id = node["NodeID"]
        scheduling = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
        for _ in range(args.num_gpus_per_node):
            actor = _HttpPosterActor.options(
                scheduling_strategy=scheduling,
                max_concurrency=per_actor_conc,
                # Use tiny CPU to schedule
                num_cpus=0.001,
            ).remote(per_actor_conc)
            created.append(actor)
            _poster_processes[id(actor)] = actor.process_info.remote()

    _post_actors = created


async def _request_once(client, url, body, headers):
    """Serialize one admitted request without replaying an unknown outcome."""
    try:
        response = await client.post(url, content=body, headers=headers)
        try:
            content = await response.aread()
            # HTTPX has already decoded and buffered the body.
            headers = [
                (key, value)
                for key, value in response.headers.multi_items()
                if key not in {"content-encoding", "content-length", "transfer-encoding"}
            ]
            return response.status_code, headers, content, None
        finally:
            await response.aclose()
    except httpx.RequestError as error:
        return None, {}, b"", (type(error).__name__, str(error))


async def send_distributed_request(request: httpx.Request) -> httpx.Response:
    if not _post_actors:
        return await _http_client.send(request, stream=True)
    body = await request.aread()
    actor = _next_actor()
    if actor is None:
        return await _http_client.send(request, stream=True)
    import ray

    requests = _poster_requests.setdefault(id(actor), _PosterRequests())
    requests.active += 1
    try:
        process = _poster_processes.get(id(actor))
        if requests.process is None and process is not None:
            if not isinstance(process, _PosterProcess):
                # The cleanup owner needs a process receipt before the first POST.
                try:
                    process = await asyncio.wait_for(process, _POSTER_STOP_TIMEOUT_S)
                except (ray.exceptions.RayActorError, ray.exceptions.TaskCancelledError, TimeoutError) as exc:
                    if isinstance(exc, ray.exceptions.ActorDiedError):
                        if actor in _post_actors:
                            _post_actors.remove(actor)
                        _poster_processes.pop(id(actor), None)
                    raise httpx.ConnectError(
                        "Distributed HTTP poster was unavailable before dispatch", request=request
                    ) from exc
                if id(actor) in _poster_processes:
                    _poster_processes[id(actor)] = process
            requests.process = process
        request_id = uuid4().hex
        ref = actor.do_request.remote(str(request.url), body, request.headers.multi_items(), request_id)
        pending = asyncio.ensure_future(ref)
        try:
            status, headers, body, error = await asyncio.shield(pending)
        except asyncio.CancelledError:
            await _cancel_poster_request(actor, requests, request_id, pending)
            raise
    except (ray.exceptions.RayActorError, ray.exceptions.TaskCancelledError):
        await _confirm_poster_stopped(actor, requests)
        raise
    finally:
        requests.active -= 1
        if not requests.active:
            del _poster_requests[id(actor)]
    if error is not None:
        safe_errors = {cls.__name__: cls for cls in REQUEST_NOT_SENT_ERRORS}
        error_type = safe_errors.get(error[0], httpx.ReadError)
        raise error_type(error[1], request=request)
    return httpx.Response(status, headers=headers, content=body, request=request)


async def _cancel_poster_request(
    actor: object, requests: _PosterRequests, request_id: str, pending: asyncio.Future
) -> None:
    if pending.done() and not pending.cancelled() and pending.exception() is None:
        return
    try:
        # Ray can rewrite a connection error to TaskCancelledError without
        # the actor seeing the cancellation. Require an application ACK.
        if requests.stop is None:
            try:
                if await _poster_control_ack(lambda: actor.cancel_request.remote(request_id)) is True:
                    return
            except DistributedPostUnconfirmed:
                logger.warning("Could not confirm distributed POST cancellation; stopping the poster")
        await _confirm_poster_stopped(actor, requests)
    finally:
        if not pending.cancel() and not pending.cancelled():
            pending.exception()


async def _confirm_poster_stopped(actor: object, requests: _PosterRequests) -> None:
    """Retire a poster after an ambiguous actor error, holding the permit."""
    if requests.stop is None:
        if actor in _post_actors:
            _post_actors.remove(actor)
        _poster_processes.pop(id(actor), None)
        requests.stop = asyncio.create_task(stop_distributed_poster(actor))
    while not requests.stop.done():
        try:
            await asyncio.shield(requests.stop)
        except asyncio.CancelledError:
            continue
        except DistributedPostUnconfirmed:
            break
    target = _PosterShutdownTarget(actor, requests.process) if requests.process is not None else actor
    if requests.stop.cancelled():
        raise DistributedPostUnconfirmed("HTTP poster stop was cancelled", target)
    try:
        requests.stop.result()
    except DistributedPostUnconfirmed as exc:
        exc.poster = target
        raise


def _process_start_ticks(pid: int) -> int:
    # Field 22 in /proc/<pid>/stat is relative to boot, independent of wall time.
    stat = Path(f"/proc/{pid}/stat").read_bytes()
    return int(stat.rsplit(b")", 1)[1].split()[19])


def _poster_process_exited(receipt: _PosterProcess) -> bool:
    import psutil

    if os.stat("/proc/self/ns/pid").st_ino != receipt.pid_namespace:
        return False
    try:
        process = psutil.Process(receipt.pid)
        deadline = time.monotonic() + 2
        while _process_start_ticks(receipt.pid) == receipt.start_ticks and process.status() != psutil.STATUS_ZOMBIE:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        return True
    except (FileNotFoundError, psutil.NoSuchProcess):
        return True


async def _confirm_poster_process_exit(process: _PosterProcess) -> bool:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    try:
        probe = ray.remote(num_cpus=0)(_poster_process_exited).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=process.node_id, soft=False)
        )
        return await asyncio.wait_for(probe.remote(process), timeout=5)
    except Exception:
        logger.warning(
            "Could not verify exit of poster PID %s on node %s", process.pid, process.node_id, exc_info=True
        )
        return False


async def stop_distributed_poster(poster: object) -> None:
    """Wait for the poster's acknowledgement or independently verify process
    exit."""
    actor = poster.actor if isinstance(poster, _PosterShutdownTarget) else poster
    try:
        await _poster_control_ack(actor.stop_requests.remote)
    except DistributedPostUnconfirmed as exc:
        if isinstance(poster, _PosterShutdownTarget) and await _confirm_poster_process_exit(poster.process):
            return
        exc.poster = poster
        raise


async def _poster_control_ack(call: Callable[[], Awaitable]) -> object:
    import ray

    async def control():
        while True:
            try:
                return await call()
            except ray.exceptions.ActorUnavailableError:
                await asyncio.sleep(0.5)

    ack = asyncio.ensure_future(asyncio.wait_for(control(), _POSTER_STOP_TIMEOUT_S))
    while True:
        try:
            return await asyncio.shield(ack)
        except asyncio.CancelledError:
            if ack.cancelled():
                raise DistributedPostUnconfirmed("HTTP poster stop was cancelled") from None
        except Exception as exc:
            # Ray can mark a partitioned node dead while its process still runs.
            raise DistributedPostUnconfirmed("Could not confirm that the distributed HTTP poster stopped") from exc


async def post(url, payload, max_retries=MAX_RETRIES, headers=None, fail_fast_no_workers=False, *, client=None):
    if client is not None:
        return await _post(client, url, payload, max_retries, headers, fail_fast_no_workers)
    # If distributed mode is enabled and actors exist, dispatch via Ray.
    if _distributed_post_enabled and _post_actors:
        observation = post_observation.get()
        if observation is not None:
            # Retries happen in another process; their generated prefixes are
            # not returned by the existing distributed POST protocol.
            observation.token_count_complete = False
        try:
            actor = _next_actor()
            if actor is not None:
                # Await the Ray ObjectRef directly. The previous
                # `asyncio.to_thread(ray.get, obj_ref)` blocked an OS thread
                # from the default ThreadPoolExecutor (capped at
                # `min(32, cpu+4)`), which becomes a hard upper bound on the
                # number of in-flight POSTs that can be waited on in parallel
                # and produces large tail latencies under high concurrency.
                obj_ref = actor.do_post.remote(url, payload, max_retries, headers, fail_fast_no_workers)
                status_code, result = await obj_ref
                if status_code:
                    request = httpx.Request("POST", url)
                    response = httpx.Response(status_code, request=request, text=result)
                    response.raise_for_status()
                return result
        except Exception as e:
            # A reconstructed HTTPStatusError means SGLang (or a gateway) already
            # returned a real HTTP response for THIS request — it is not a
            # Ray-actor/transport fault. Do NOT fall back to a local re-send:
            # that would double the logical attempt and, for an SGLang
            # pre-dispatch 499, hide the real error the 499 mapping needs to
            # see. Only transport/actor failures fall back to the local client,
            # and an explicitly single-attempt call must never be resent.
            if isinstance(e, httpx.HTTPStatusError) or max_retries == 1:
                raise
            logger.info(f"[http_utils] Distributed POST failed, falling back to local: {e} (url={url})")
            # fall through to local

    return await _post(_http_client, url, payload, max_retries, headers, fail_fast_no_workers)


async def get(url, max_retries=MAX_RETRIES, *, client=None):
    if client is None:
        client = _http_client
    # Mirror `_post`'s retry policy: a bare GET without retries lets a transient
    # connection drop (e.g. httpx.RemoteProtocolError "Server disconnected") on a
    # control call such as the router's /workers propagate immediately. In the
    # rollout abort path that raise fails the whole rollout step and deadlocks the
    # colocate loop, so GET must be as resilient as POST.
    retry_count = 0
    while retry_count < max_retries:
        response = None
        try:
            response = await client.get(url)
            response.raise_for_status()
            content = await response.aread()
            try:
                output = json.loads(content)
            except json.JSONDecodeError:
                output = content.decode() if isinstance(content, bytes) else content
        except Exception as e:
            retry_count += 1

            if isinstance(e, httpx.HTTPStatusError):
                status_code = e.response.status_code
                is_retryable_http_error = status_code >= 500 or status_code in {408, 409, 425, 429}
                if not is_retryable_http_error:
                    logger.info(
                        f"Error: {e}, not retrying non-retryable HTTP status (url={url}, status_code={status_code})"
                    )
                    raise

            logger.info(f"Error: {e}, retrying... (attempt {retry_count}/{max_retries}, url={url})")
            if retry_count >= max_retries:
                logger.info(f"Max retries ({max_retries}) reached, failing... (url={url})")
                raise e
            await asyncio.sleep(1)
            continue
        finally:
            if response is not None:
                await response.aclose()
        break

    return output
