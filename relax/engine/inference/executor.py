# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Request execution shared by every inference entry point.

One request runs as: resolve its route and take a Manager permit -> send -> release (abort what the engine may still run,
then return the permit exactly once). The Gateway and the GenRM backend
``/generate`` both run their requests through :class:`InferenceRequestExecutor`;
only their payload adaptation differs.

Retry contract: a send that fails before a connection carried the request
(connect error or timeout, pool timeout) re-resolves the target and is retried,
since no engine saw it. Once the request was sent and its outcome is unknown
(read error or timeout, reset, a 5xx reply) it is never replayed: engines have
no idempotent request protocol, so it is aborted and the failure reported.
"""

import asyncio
import inspect
import itertools
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, overload

import httpx
import ray

from relax.engine.inference.routing import (
    AdmissionRequest,
    RoutingError,
    resolve_model,
    select_target,
)
from relax.engine.inference.types import Role, RoleSnapshot
from relax.engine.rollout.request_permit import GenerationAborted, wait_for_generation_retry
from relax.utils.env import Envs
from relax.utils.http_utils import MAX_RETRIES, REQUEST_NOT_SENT_ERRORS, DistributedPostUnconfirmed
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_ABORT_TIMEOUT_S = 10.0
_RETRY_BACKOFF_S = 0.3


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
    released: bool = False
    transport_unconfirmed: bool = False
    unconfirmed_poster: Any = None
    replica_cursor: int | None = None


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


class InferenceRequestExecutor:
    """Runs admitted requests of one role against the Manager's targets.

    The Manager behind ``manager_handle`` is the only state source; the
    executor keeps a round-robin cursor.
    """

    def __init__(
        self,
        role: str | Role,
        manager_handle: Any,
        client: httpx.AsyncClient,
        *,
        send_request: Any = None,
    ) -> None:
        self.role = Role(role)
        self.manager_handle = manager_handle
        self.client = client
        self._send_request = send_request
        # Rotates across direct-eligible replicas; a Router target ignores it.
        self._cursor = itertools.count()

    async def manager_call(self, method: str, *args: Any) -> Any:
        value = getattr(self.manager_handle, method).remote(*args)
        if inspect.isawaitable(value):
            return await value
        return await asyncio.to_thread(ray.get, value)

    async def snapshot(self) -> RoleSnapshot:
        return await self.manager_call("snapshot", self.role)

    async def resolve(
        self,
        *,
        model: str | None = None,
        route_key: str | None = None,
        advance: bool = True,
        replica_cursor: int | None = None,
    ) -> tuple[str, str, bool]:
        """Return ``(target, model_id, via_router)``, or raise
        :class:`RoutingError`."""
        snapshot = await self.snapshot()
        selected = resolve_model(snapshot, model=model, route_key=route_key)
        target = select_target(
            selected, cursor=replica_cursor if replica_cursor is not None else (next(self._cursor) if advance else 0)
        ).base_url.rstrip("/")
        return target, selected.model_id, target == (selected.router_url or "").rstrip("/")

    @overload
    async def admit(self, trace_id: list[AdmissionRequest]) -> list[AdmittedRequest | Exception]: ...

    @overload
    async def admit(
        self,
        trace_id: str,
        *,
        model: str | None = None,
        route_key: str | None = None,
        replica_cursor: int | None = None,
        target: str | None = None,
    ) -> AdmittedRequest: ...

    async def admit(
        self,
        trace_id: str | list[AdmissionRequest],
        *,
        model: str | None = None,
        route_key: str | None = None,
        replica_cursor: int | None = None,
        target: str | None = None,
    ) -> AdmittedRequest | list[AdmittedRequest | Exception]:
        """Admit a single request or submit an explicit batch in one RPC.

        A single request raises :class:`RoutingError` on refusal. A batch
        returns one admission or error per request in input order.
        """
        if isinstance(trace_id, list):
            return await self._admit_batch(trace_id)
        cursor = self._admission_cursor(replica_cursor, target)
        (result,) = await self._admit_batch([(trace_id, model, route_key, cursor, target)])
        if isinstance(result, Exception):
            raise result
        # An implicit cursor advances again when retrying an unsent request.
        result.replica_cursor = replica_cursor
        return result

    def _admission_cursor(self, cursor: int | None, target: str | None) -> int:
        if cursor is not None:
            return cursor
        return next(self._cursor) if self.role is Role.ROLLOUT and target is None else 0

    async def _admit_batch(self, requests: list[AdmissionRequest]) -> list[AdmittedRequest | Exception]:
        if not requests:
            return []
        call = asyncio.create_task(self.manager_call("route_and_admit_batch", self.role, tuple(requests)))
        try:
            results = await asyncio.shield(call)
        except asyncio.CancelledError:
            await self._finish_cleanup(self._return_batch_permits(call))
            raise
        except Exception as exc:
            results = [exc] * len(requests)

        admitted: list[AdmittedRequest | Exception] = []
        for (trace_id, model, _, cursor, _), result in zip(requests, results, strict=True):
            if isinstance(result, RoutingError):
                admitted.append(result)
            elif isinstance(result, Exception):
                logger.warning("Inference request %s admission failed: %s", trace_id, result)
                error = RoutingError(
                    "unavailable", "Inference request is not admitted", status_code=503, model_id=model
                )
                error.__cause__ = result
                admitted.append(error)
            else:
                model_id, target, via_router, permit = result
                admitted.append(
                    AdmittedRequest(
                        model_id,
                        target,
                        via_router,
                        permit,
                        new_backend_rid(),
                        trace_id=trace_id,
                        replica_cursor=cursor,
                    )
                )
        return admitted

    async def _return_batch_permits(self, call: asyncio.Task) -> None:
        try:
            results = await call
        except Exception:
            return
        await asyncio.gather(
            *(
                self.manager_call("complete_request", result[3])
                for result in results
                if not isinstance(result, Exception)
            ),
            return_exceptions=True,
        )

    async def _finish_cleanup(self, cleanup: Any) -> bool:
        task = asyncio.create_task(cleanup)
        cancelled = False
        while True:
            try:
                await asyncio.shield(task)
                return cancelled
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                cancelled = True

    async def send(
        self,
        request: AdmittedRequest,
        build: Callable[[str], httpx.Request],
        *,
        fixed_target: bool = False,
        abort_event: asyncio.Event | None = None,
    ) -> httpx.Response:
        """Send ``build(target)`` and return the unread, streamed response.

        Retry only failures before dispatch. Explicit custom URLs keep their
        target, while routed requests resolve the model again between attempts.
        """
        attempts = MAX_RETRIES if fixed_target else max(1, self._connect_attempts())
        for attempt in range(1, attempts + 1):
            if abort_event is not None and abort_event.is_set():
                raise GenerationAborted()
            # Set first: a cancellation mid-send may already have reached an engine.
            request.dispatched = True
            try:
                upstream = build(request.target)
                if self._send_request is not None:
                    return await self._send_request(upstream)
                return await self.client.send(upstream, stream=True)
            except DistributedPostUnconfirmed as exc:
                request.transport_unconfirmed = True
                request.unconfirmed_poster = exc.poster
                raise
            except REQUEST_NOT_SENT_ERRORS as exc:
                request.dispatched = False
                if attempt >= attempts:
                    raise
                logger.warning(
                    "Inference request %s could not reach %s (attempt %d/%d): %s",
                    request.rid,
                    request.target,
                    attempt,
                    attempts,
                    exc,
                )
                delay = _RETRY_BACKOFF_S * attempt
                if abort_event is None:
                    await asyncio.sleep(delay)
                else:
                    await wait_for_generation_retry(delay, abort_event)
                # The endpoint may be gone and recovered elsewhere; a model that
                # stopped admitting meanwhile raises RoutingError here.
                if not fixed_target:
                    request.target, _, request.via_router = await self.resolve(
                        model=request.model_id, replica_cursor=request.replica_cursor
                    )
        raise AssertionError("unreachable")

    async def read(self, request: AdmittedRequest, response: httpx.Response) -> bytes:
        """Read and close a non-streamed response.

        Only a reply below 500 reports the outcome; a 5xx may come from a
        Router or engine that still runs the request.
        """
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

    @staticmethod
    def payload_trace_id(payload: Mapping[str, Any]) -> str:
        return str(payload.get("rid") or uuid.uuid4().hex)

    async def release_admitted_batch(self, batch: list[AdmittedRequest | Exception]) -> None:
        async def release() -> None:
            await asyncio.gather(*(self.release(request) for request in batch if isinstance(request, AdmittedRequest)))

        if await self._finish_cleanup(release()):
            raise asyncio.CancelledError

    async def generate_json_batch(
        self,
        payloads: list[dict[str, Any]],
        *,
        replica_cursors: list[int | None] | None = None,
        timeout: float | None = None,
        wait_for_ready: bool = True,
        fail_fast: bool = False,
        process_response: Callable[[int, Any], Any] | None = None,
    ) -> list[Any]:
        """Admit a caller-owned batch and send each generation
        independently."""
        cursors = [None] * len(payloads) if replica_cursors is None else replica_cursors
        requests = [
            (self.payload_trace_id(payload), None, None, self._admission_cursor(cursor, None), None)
            for payload, cursor in zip(payloads, cursors, strict=True)
        ]
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        try:
            admitted = await asyncio.wait_for(self.admit(requests), timeout)
        except asyncio.TimeoutError as exc:
            if fail_fast:
                raise
            return [exc] * len(requests)

        async def send(
            index: int, result: AdmittedRequest | Exception, payload: dict[str, Any], cursor: int | None
        ) -> Any:
            if wait_for_ready and isinstance(result, RoutingError) and result.code == "unavailable":
                await self.manager_call("wait_ready", self.role, result.model_id)
                output = await self.generate_json(payload, replica_cursor=cursor)
            elif isinstance(result, Exception):
                raise result
            else:
                result.replica_cursor = cursor
                output = await self.send_admitted_json(result, payload)
            return output if process_response is None else process_response(index, output)

        remaining = None if deadline is None else max(0, deadline - loop.time())
        tasks = [
            asyncio.create_task(asyncio.wait_for(send(index, result, payload, cursor), remaining))
            for index, (result, payload, cursor) in enumerate(zip(admitted, payloads, cursors, strict=True))
        ]
        completed = False
        try:
            outcomes = await asyncio.gather(*tasks, return_exceptions=not fail_fast)
            completed = True
            return outcomes
        finally:

            async def cleanup() -> None:
                for task in tasks:
                    task.cancel()
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                await self.release_admitted_batch(admitted)
                for outcome in outcomes:
                    if not completed and isinstance(outcome, DistributedPostUnconfirmed):
                        raise outcome

            cancelled = await self._finish_cleanup(cleanup())
            if cancelled:
                raise asyncio.CancelledError

    async def generate_json(
        self,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        *,
        replica_cursor: int | None = None,
        url: str | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> Any:
        """Execute internal rollout directly, without re-entering its Serve
        deployment."""
        trace_id = self.payload_trace_id(payload)
        target = None
        if url is not None:
            upstream = httpx.URL(url)
            base_path = upstream.path.rpartition("/")[0]
            target = str(upstream.copy_with(path=base_path, query=None, fragment=None)).rstrip("/")
        while True:
            try:
                request = await self.admit(trace_id, replica_cursor=replica_cursor, target=target)
                break
            except RoutingError as exc:
                if exc.code != "unavailable":
                    raise
                # External HTTP remains fail-fast; internal fully-async work
                # must pause rather than fail during an ordinary weight update.
                await self.manager_call("wait_ready", self.role, exc.model_id)
        return await self.send_admitted_json(request, payload, headers, url=url, abort_event=abort_event)

    async def send_admitted_json(
        self,
        request: AdmittedRequest,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        *,
        url: str | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> Any:
        try:
            payload = dict(payload)
            assign_backend_rids(request, payload)
            response = await self.send(
                request,
                lambda target: self.client.build_request(
                    "POST", url if url is not None else f"{target}/generate", json=payload, headers=headers
                ),
                fixed_target=url is not None,
                abort_event=abort_event,
            )
            await self.read(request, response)
            response.raise_for_status()
            return response.json()
        finally:
            cancelled = await self._finish_cleanup(self.release(request))
            if cancelled and not request.transport_unconfirmed:
                raise asyncio.CancelledError

    async def release(self, request: AdmittedRequest) -> None:
        """Abort what may still run, then return the permit, exactly once."""
        if request.released:
            return
        request.released = True
        if request.transport_unconfirmed:
            try:
                await self.manager_call("fail_request_transport", request.permit, request.unconfirmed_poster)
            except Exception:
                logger.exception("Could not notify the Manager about unconfirmed dispatch for %s", request.rid)
            # A late POST can still reach the engine. Keep the permit in the
            # ledger so weight sync and memory handoff cannot pass the drain.
            return
        try:
            if request.dispatched and not request.finished:
                await self.abort(request)
        finally:
            try:
                await self.manager_call("complete_request", request.permit)
            except Exception as exc:
                logger.warning(
                    "Failed to complete inference request %s (permit %s): %s", request.rid, request.permit, exc
                )

    async def abort(self, request: AdmittedRequest) -> None:
        """Send an abort for the request to the engines that may run it.

        The router does not proxy aborts, so it is broadcast to its workers,
        the same way the rollout and Agentic paths do it; a direct replica is
        aborted itself. An ACK only proves the scheduler received it, never
        that the request left the running batch.
        """
        rids = (request.rid,) if request.engine_rids is None else request.engine_rids
        if not rids:
            return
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
            if isinstance(result, BaseException):
                logger.warning("Abort of %s at %s failed: %s", rid, url, result)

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

    def _connect_attempts(self) -> int:
        return Envs.GENRM_ENGINE_RETRY_ATTEMPTS if self.role == Role.GENRM else 1


__all__ = ["AdmittedRequest", "InferenceRequestExecutor", "assign_backend_rids", "new_backend_rid"]
