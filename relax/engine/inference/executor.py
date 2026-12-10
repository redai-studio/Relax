# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Execute admitted inference requests and release their permits."""

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from relax.engine.inference.routing import RoutingError
from relax.engine.inference.types import Role, RoleSnapshot
from relax.engine.rollout.request_permit import GenerationAborted
from relax.utils.http_utils import REQUEST_NOT_SENT_ERRORS, DistributedPostUnconfirmed
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_ABORT_TIMEOUT_S = 10.0


@dataclass
class AdmittedRequest:
    """One request holding a Manager permit.

    ``rid`` is the backend ID namespace of this one execution; see
    :func:`assign_backend_rids`. ``dispatched`` means an engine may have seen
    the request; ``finished`` means the upstream reported its outcome. A
    dispatched request that never finished is aborted on release, by
    ``engine_rids`` when set (its logical IDs), else by ``rid``.
    """

    model_id: str
    target: str
    via_router: bool
    permit: str
    rid: str
    engine_rids: tuple[str, ...] | None = None
    # The caller's ID for logs; never sent to an engine.
    trace_id: str | None = None
    dispatched: bool = False
    finished: bool = False
    release_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)
    released: bool = False
    unconfirmed_poster: Any = None


# SGLang's scheduler aborts every request whose rid starts with the aborted
# one, so each execution owns a namespace no other rid can share or prefix: a
# plain random rid cannot start with this marker.
_BACKEND_RID_PREFIX = "relax-inf-"


def new_backend_rid() -> str:
    return f"{_BACKEND_RID_PREFIX}{uuid.uuid4().hex}"


def _batch_size(payload: Mapping[str, Any]) -> int | None:
    """Prompts of a batched native or completions payload, else ``None``.

    Follows SGLang's ``GenerateReqInput``: the first input present decides, in
    the order text (``prompt`` for completions), ``input_ids``,
    ``input_embeds``.
    """
    for key in ("text", "prompt"):
        value = payload.get(key)
        if value is not None:
            return len(value) if isinstance(value, list) and value and not isinstance(value[0], int) else None
    input_ids = payload.get("input_ids")
    if input_ids is not None:
        return len(input_ids) if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list) else None
    embeds = payload.get("input_embeds")
    # One prompt is a list of vectors; a batch nests one more level. SGLang's
    # HTTP layer coerces integer entries to floats first, so only depth counts.
    if isinstance(embeds, list) and embeds and isinstance(embeds[0], list) and embeds[0]:
        return len(embeds) if isinstance(embeds[0][0], list) else None
    return None


def assign_backend_rids(request: AdmittedRequest, payload: dict[str, Any]) -> None:
    """Replace ``payload["rid"]`` with this execution's logical IDs.

    A batch gets an explicit list, which SGLang keeps as is instead of
    normalizing a string rid; a single prompt keeps the bare namespace. Abort
    names these logical IDs, which also covers ``n > 1``: the TokenizerManager
    aborts a logical ID's parallel-sampling children.
    """
    size = _batch_size(payload)
    rids = (request.rid,) if size is None else tuple(f"{request.rid}_{index}" for index in range(size))
    payload["rid"] = rids[0] if size is None else list(rids)
    request.engine_rids = rids


class StreamOutcome:
    """Track SGLang terminal events across HTTP chunk boundaries."""

    def __init__(self) -> None:
        self.tail = b""
        self.done = False
        self.error = False

    def observe(self, chunk: bytes) -> None:
        *lines, self.tail = (self.tail + chunk).split(b"\n")
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                self.done = True
            elif b'"error"' in data:
                try:
                    event = json.loads(data)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(event, dict) and ("error" in event or event.get("object") == "error"):
                    self.error = True

    @property
    def finished(self) -> bool:
        return self.done and not self.error


class InferenceRequestExecutor:
    """Send requests to the targets admitted by the Manager."""

    def __init__(
        self,
        role: str | Role,
        manager_handle: Any,
        client: httpx.AsyncClient,
        *,
        model_id: str = "default",
        send_request: Callable[[httpx.Request], Awaitable[httpx.Response]] | None = None,
    ) -> None:
        self.role = Role(role)
        self.manager_handle = manager_handle
        self.model_id = model_id
        self.client = client
        self._send_request = send_request
        self._response_watchers: set[asyncio.Task] = set()

    async def manager_call(self, method: str, *args: Any) -> Any:
        return await self.manager_handle.dispatch.remote(self.role, self.model_id, method, *args)

    async def snapshot(self) -> RoleSnapshot:
        return await self.manager_call("snapshot")

    async def admit(
        self,
        trace_id: str,
        *,
        model: str | None = None,
        route_key: str | None = None,
        replica_cursor: int | None = None,
        target: str | None = None,
    ) -> AdmittedRequest:
        """Resolve a target and take a permit for it.

        Raises :class:`RoutingError` when no target resolves or the Manager
        refuses the admission (503, e.g. the model is draining).
        """
        call = asyncio.ensure_future(self.manager_call("admit_request", model, route_key, replica_cursor, target))
        try:
            target, model_id, via_router, permit = await asyncio.shield(call)
        except asyncio.CancelledError:
            # The Manager may already hold the permit while its reply is in
            # flight; no caller cleanup sees it yet, so return it here.
            await self._return_unclaimed_permit(call, trace_id)
            raise
        except RoutingError:
            raise
        except Exception as exc:
            logger.warning("Inference request %s admission failed: %s", trace_id, exc)
            raise RoutingError(
                "unavailable", "Inference request is not admitted", status_code=503, model_id=model
            ) from exc
        return AdmittedRequest(
            model_id=model_id,
            target=target,
            via_router=via_router,
            permit=permit,
            rid=new_backend_rid(),
            trace_id=trace_id,
        )

    async def _return_unclaimed_permit(self, call: asyncio.Future, trace_id: str) -> None:
        """Wait for an admission its caller abandoned, then return its permit.

        Further cancellations are absorbed: the caller re-raises its own once
        the permit is back, so a drain never waits on a leaked admission.
        """
        while True:
            try:
                _, _, _, permit = await asyncio.shield(call)
                break
            except asyncio.CancelledError:
                if call.cancelled():
                    return  # Cancelled before the Manager was called.
            except Exception:
                return  # Refused: no permit was recorded.
        complete = asyncio.ensure_future(self.manager_call("complete_request", permit))
        while True:
            try:
                await asyncio.shield(complete)
                return
            except asyncio.CancelledError:
                if complete.cancelled():
                    return
            except Exception as exc:
                logger.warning("Failed to return abandoned permit %s of request %s: %s", permit, trace_id, exc)
                return

    async def send(
        self,
        request: AdmittedRequest,
        build: Callable[[str], httpx.Request],
        *,
        abort_event: asyncio.Event | None = None,
    ) -> httpx.Response:
        if abort_event is not None and abort_event.is_set():
            raise GenerationAborted()
        upstream = build(request.target)
        request.dispatched = True

        async def send_upstream() -> httpx.Response:
            try:
                if self._send_request is not None:
                    return await self._send_request(upstream)
                return await self.client.send(upstream, stream=True)
            except REQUEST_NOT_SENT_ERRORS:
                request.dispatched = False
                raise

        send = asyncio.create_task(send_upstream())
        try:
            return await asyncio.shield(send)
        except DistributedPostUnconfirmed as exc:
            request.unconfirmed_poster = exc.poster
            raise
        except asyncio.CancelledError:

            async def consume() -> None:
                try:
                    response = await send
                except DistributedPostUnconfirmed as exc:
                    # Caller cleanup may already have retained the permit.
                    await self._fail_transport(request, exc.poster)
                    return
                if response.headers.get("content-type", "").startswith("text/event-stream"):
                    outcome = StreamOutcome()
                    try:
                        async for chunk in response.aiter_bytes():
                            outcome.observe(chunk)
                    finally:
                        await response.aclose()
                    request.finished = outcome.finished and response.status_code < 500
                    if outcome.done and outcome.error and response.status_code < 500:
                        await self.manager_call("end_error_stream", request.permit, request.model_id)
                else:
                    await self._read_body(request, response)

            self._watch_response(request, consume())
            raise

    def _watch_response(self, request: AdmittedRequest, operation: Awaitable[Any]) -> None:
        async def watch() -> None:
            try:
                await operation
            except Exception as exc:
                logger.warning("Lost response for request %s: %s", request.rid, exc)
            if request.finished or not request.dispatched:
                await self.manager_call("complete_request", request.permit)

        watcher = asyncio.create_task(watch())
        self._response_watchers.add(watcher)
        watcher.add_done_callback(self._response_watchers.discard)

    async def read(self, request: AdmittedRequest, response: httpx.Response) -> bytes:
        """Read and close a non-streamed response.

        Only a reply below 500 reports the outcome; a 5xx may come from a
        Router or engine that still runs the request.
        """
        read = asyncio.create_task(self._read_body(request, response))
        try:
            return await asyncio.shield(read)
        except asyncio.CancelledError:
            self._watch_response(request, read)
            raise

    async def _read_body(self, request: AdmittedRequest, response: httpx.Response) -> bytes:
        try:
            content = await response.aread()
        finally:
            await response.aclose()
        request.finished = response.status_code < 500
        return content

    async def post(self, request: AdmittedRequest, path: str, payload: dict[str, Any]) -> httpx.Response:
        """Send one JSON POST and return its read response."""
        response = await self.send(
            request, lambda target: self.client.build_request("POST", f"{target}/{path.lstrip('/')}", json=payload)
        )
        await self.read(request, response)
        return response

    async def generate_json(
        self,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        *,
        replica_cursor: int | None = None,
        target: str | None = None,
        abort_event: asyncio.Event | None = None,
        replay_rid: str | None = None,
        dispatched: asyncio.Event | None = None,
    ) -> Any:
        """Execute internal rollout directly, without re-entering its Serve
        deployment."""
        trace_id = str(payload.get("rid") or uuid.uuid4().hex)
        while True:
            try:
                request = await self.admit(trace_id, replica_cursor=replica_cursor, target=target)
                break
            except RoutingError as exc:
                if exc.code != "unavailable" or target is not None:
                    raise
                # External HTTP remains fail-fast; internal fully-async work
                # must pause rather than fail during an ordinary weight update.
                await self.manager_call("wait_ready", exc.model_id)
        try:
            payload = dict(payload)
            if replay_rid is not None:
                request.rid = replay_rid
            assign_backend_rids(request, payload)
            if abort_event is not None and abort_event.is_set():
                raise GenerationAborted
            if dispatched is not None:
                dispatched.set()
            response = await self.send(
                request,
                lambda target: self.client.build_request("POST", f"{target}/generate", json=payload, headers=headers),
                abort_event=abort_event,
            )
            await self.read(request, response)
            response.raise_for_status()
            return response.json()
        finally:
            cleanup = asyncio.create_task(self.release(request))
            cancelled = False
            while True:
                try:
                    await asyncio.shield(cleanup)
                    break
                except asyncio.CancelledError:
                    if cleanup.cancelled():
                        raise
                    cancelled = True
            if cancelled and request.unconfirmed_poster is None:
                raise asyncio.CancelledError

    async def _fail_transport(self, request: AdmittedRequest, poster: Any) -> None:
        await self.manager_call(
            "fail_request_transport", request.permit, request.model_id, request.engine_rids or (request.rid,), poster
        )

    async def release(self, request: AdmittedRequest) -> None:
        """Return completed permits and retain requests with uncertain
        outcomes."""
        async with request.release_lock:
            if request.released:
                return
            if request.unconfirmed_poster is not None:
                await self._fail_transport(request, request.unconfirmed_poster)
            elif request.dispatched and not request.finished:
                # The abort endpoint acknowledges submission, not scheduler exit.
                await self.abort(request)
                await self.manager_call(
                    "retain_unfinished_request",
                    request.permit,
                    request.model_id,
                    request.engine_rids or (request.rid,),
                )
            else:
                await self.manager_call("complete_request", request.permit)
            request.released = True

    async def abort(self, request: AdmittedRequest) -> None:
        """Send an abort for the request to the engines that may run it.

        The router does not proxy aborts, so it is broadcast to its workers,
        the same way the rollout and Agentic paths do it; a direct replica is
        aborted itself. An ACK only proves the scheduler received it, never
        that the request left the running batch.
        """
        rids = (request.rid,) if request.engine_rids is None else request.engine_rids
        if request.via_router:
            try:
                urls = await self._worker_base_urls(request.target)
            except Exception as exc:
                logger.warning("Could not resolve engines behind %s to abort %s: %s", request.target, request.rid, exc)
                return
        else:
            urls = [request.target]
        # SGLang matches an abort against one exact rid.
        targets = [(url, rid) for url in urls for rid in rids]
        results = await asyncio.gather(
            *(
                self.client.post(f"{url}/abort_request", json={"rid": rid}, timeout=_ABORT_TIMEOUT_S)
                for url, rid in targets
            ),
            return_exceptions=True,
        )
        for (url, rid), result in zip(targets, results, strict=False):
            try:
                if isinstance(result, BaseException):
                    raise result
                result.raise_for_status()
            except Exception as exc:
                logger.warning("Abort of %s at %s failed: %s", rid, url, exc)

    async def _worker_base_urls(self, target: str) -> list[str]:
        from relax.utils.http_utils import router_worker_base_urls

        try:
            response = await self.client.get(f"{target}/workers", timeout=_ABORT_TIMEOUT_S)
            response.raise_for_status()
            urls = [worker["url"] for worker in response.json()["workers"] if worker.get("url")]
        except Exception:
            response = await self.client.get(f"{target}/list_workers", timeout=_ABORT_TIMEOUT_S)
            response.raise_for_status()
            urls = list(response.json()["urls"])
        return router_worker_base_urls(urls)


__all__ = ["AdmittedRequest", "InferenceRequestExecutor", "assign_backend_rids", "new_backend_rid"]
