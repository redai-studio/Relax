# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM Client for accessing GenRM service.

This module provides an async client to communicate with the GenRM service for
generative reward model evaluations.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import httpx

from relax.utils.genrm_metrics import observe_genrm_invocation
from relax.utils.http_utils import _wrap_ipv6
from relax.utils.logging_utils import get_logger


# Retry policy for transient network failures against the GenRM service.
# Judge calls are cheap (short generations) so a bounded retry with modest
# backoff is safe. 5xx and transport-level errors are retried; 4xx is a
# client bug and re-raised immediately.
_GENRM_MAX_ATTEMPTS = 3
_GENRM_INITIAL_BACKOFF_SEC = 0.5


logger = get_logger(__name__)

# Module-level singleton to avoid creating a new client per request
_genrm_client: "GenRMClient | None" = None


# Expire idle judge connections before SGLang's default five-second timeout.
GENRM_KEEPALIVE_EXPIRY = 2.0


def genrm_manager_names(args) -> dict[str, str]:
    instances = getattr(args, "_genrm_instances_resolved", None) or {"__default__": {}}
    if list(instances) == ["__default__"]:
        return {"__default__": "relax_genrm_manager"}
    return {key: f"relax_genrm_manager_{key}" for key in instances}


async def trace_genrm_request(request: httpx.Request) -> None:
    """Log only transport metadata on failure, never the judge input or
    headers."""
    rid = request.headers.get("x-relax-genrm-rid")
    if not rid:
        return
    reused = True

    async def trace(event: str, info: dict) -> None:
        nonlocal reused
        if event == "connection.connect_tcp.started":
            reused = False
        if event.endswith(".failed"):
            logger.warning(
                "GenRM transport rid=%s host=%s port=%s phase=%s reused=%s error=%s",
                rid,
                request.url.host,
                request.url.port,
                event,
                reused,
                type(info.get("exception")).__name__,
            )

    request.extensions["trace"] = trace


class GenRMUnavailable(RuntimeError):
    """The model is temporarily unable to complete a request."""


class GenRMInterrupted(GenRMUnavailable):
    """Forced replica retirement interrupted an admitted request."""


@dataclass
class GenRMLease:
    host: str
    port: int
    request_id: str
    dispatched: bool = False
    terminal: bool = False
    interrupted: bool = False
    rank: int | None = None

    @property
    def url(self) -> str:
        return f"http://{_wrap_ipv6(self.host)}:{self.port}"

    def observe_response(self, output: dict) -> str | None:
        reason = ((output.get("meta_info") or {}).get("finish_reason") or {}).get("type")
        if reason is None and output.get("choices"):
            # Multimodal requests use the OpenAI chat response format.
            reason = output["choices"][0].get("finish_reason")
        self.terminal = reason in {"stop", "length", "abort"}
        return reason

    def observe_error(self, error: httpx.HTTPStatusError) -> bool:
        from relax.utils.http_utils import is_expected_sglang_499

        aborted = is_expected_sglang_499(error, openai_format=error.request.url.path == "/v1/chat/completions")
        self.terminal = aborted or error.response.status_code in {400, 404, 422}
        return aborted


@asynccontextmanager
async def genrm_request_lease(manager: Any, *, with_rank: bool = False) -> AsyncIterator[GenRMLease]:
    """Hold the selected replica until this request's HTTP operation ends."""
    request_id = uuid4().hex
    admit = manager.admit_genrm_request.remote
    admission = asyncio.ensure_future(admit(request_id, with_rank=True) if with_rank else admit(request_id))
    lease = None

    async def release() -> None:
        if await admission is not None:
            uncertain = lease is not None and lease.dispatched and not lease.terminal
            if uncertain:
                logger.warning("GenRM unknown outcome rid=%s endpoint=%s", request_id, lease.url)
            interrupted = await manager.finish_genrm_request.remote(request_id, uncertain)
            if lease is not None:
                lease.interrupted = bool(interrupted)

    try:
        try:
            endpoint = await asyncio.shield(admission)
            if endpoint is None:
                raise GenRMUnavailable("GenRM has no ready replica")
            lease = GenRMLease(*endpoint[:2], request_id, rank=endpoint[2] if len(endpoint) == 3 else None)
            try:
                yield lease
            except (httpx.PoolTimeout, httpx.ConnectTimeout, httpx.ConnectError):
                # HTTPX failed before it could send the POST. No drain is needed.
                lease.dispatched = False
                raise
        finally:
            # Even cancellation before the actor's response must undo a late admission.
            await asyncio.shield(release())
    except httpx.HTTPError as error:
        if lease is not None and lease.interrupted and not lease.terminal:
            raise GenRMInterrupted("GenRM replica was forcibly removed") from error
        raise
    if lease.interrupted and not lease.terminal:
        raise GenRMInterrupted("GenRM replica was forcibly removed")


class GenRMClient:
    """Async client for GenRM service.

    Provides async methods to interact with the GenRM service for
    reward/preference evaluations. Uses httpx.AsyncClient to avoid blocking the
    event loop in async rollout contexts.
    """

    def __init__(self, service_url: str | None = None, timeout: float = 1800.0):
        """Initialize GenRM client.

        Args:
            service_url: URL of the GenRM service. If None, will use get_serve_url("genrm")
            timeout: Request timeout in seconds
        """
        if service_url is None:
            from relax.utils.utils import get_serve_url

            service_url = get_serve_url("genrm")

        self.service_url = service_url.rstrip("/")
        self.timeout = timeout
        # Raise pool limits above httpx's default 100 — a reward step can fire
        # thousands of concurrent judge calls and a small pool serializes them.
        self._async_client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=2048, max_keepalive_connections=2048, keepalive_expiry=GENRM_KEEPALIVE_EXPIRY
            ),
        )
        # Keep a sync client for health checks during init and non-async contexts
        self._sync_client = httpx.Client(timeout=timeout)

        logger.info(f"GenRMClient initialized with service URL: {self.service_url}")

    async def generate(
        self,
        messages: list[dict],
        sampling_params: dict | None = None,
        route_key: str | None = None,
    ) -> str:
        """Async generate response for given chat messages.

        Takes OpenAI-style messages as input, sends to GenRM service,
        and returns the raw model response. The caller is responsible
        for formatting the messages and parsing the response.

        Args:
            messages: List of messages with role and content
                (e.g., [{"role": "user", "content": "..."}])
            sampling_params: Optional sampling parameters to override defaults.
                Supported keys: temperature, top_p, top_k, max_new_tokens.
                Example: {"temperature": 0.3, "top_p": 0.9}
            route_key: Selects which genRM instance to use, when the service
                hosts more than one (see --genrm-instances). Typically the
                name of the reward/scoring task making the call. Omit to use
                the service's sole instance.

        Returns:
            Raw response string from the GenRM model
        """
        payload: dict = {
            "messages": messages,
        }
        if sampling_params is not None:
            payload["sampling_params"] = sampling_params
        if route_key is not None:
            payload["route_key"] = route_key

        result = await self._post_json("generate", payload)
        return result.get("response", "")

    async def chat_completions(self, payload: dict) -> dict:
        """Send non-streaming OpenAI chat to a model or rollout judge."""
        return await self._post_json("v1/chat/completions", payload)

    async def _post_json(self, endpoint: str, payload: dict) -> dict:
        url = f"{self.service_url}/{endpoint}"
        with observe_genrm_invocation() as invocation:
            backoff = _GENRM_INITIAL_BACKOFF_SEC
            for attempt in range(1, _GENRM_MAX_ATTEMPTS + 1):
                try:
                    if invocation is not None:
                        invocation.attempts += 1
                    resp = await self._async_client.post(url, json=payload)
                    resp.raise_for_status()
                    result = resp.json()
                    if not isinstance(result, dict):
                        raise ValueError("GenRM response must be a JSON object")
                    return result
                except httpx.HTTPStatusError as e:
                    # 4xx is a client bug — don't retry.
                    if e.response.status_code < 500:
                        logger.error(f"GenRM {endpoint} 4xx (not retrying): {e}")
                        raise
                    if attempt >= _GENRM_MAX_ATTEMPTS:
                        logger.error(f"GenRM {endpoint} 5xx after {attempt} attempts: {e}")
                        raise
                    logger.warning(
                        f"GenRM {endpoint} 5xx attempt {attempt}/{_GENRM_MAX_ATTEMPTS}, retrying in {backoff:.2f}s: {e}"
                    )
                except httpx.HTTPError as e:
                    # Transport-level errors (ReadError, ConnectError, timeouts, ...).
                    if attempt >= _GENRM_MAX_ATTEMPTS:
                        logger.error(
                            f"GenRM {endpoint} transport error after {attempt} attempts ({type(e).__name__}): {e}"
                        )
                        raise
                    logger.warning(
                        f"GenRM {endpoint} transport error attempt {attempt}/{_GENRM_MAX_ATTEMPTS} "
                        f"({type(e).__name__}), retrying in {backoff:.2f}s: {e}"
                    )
                except Exception as e:
                    logger.error(f"Unexpected error in GenRM {endpoint}: {e}")
                    raise

                await asyncio.sleep(backoff)
                backoff *= 2

    def health_check(self) -> dict:
        """Check health status of GenRM service (sync, safe to call at init).

        Returns:
            Dictionary with status information
        """
        url = f"{self.service_url}/health"
        try:
            resp = self._sync_client.get(url)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"GenRM health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
            }

    def get_metrics(self) -> dict:
        """Get metrics from GenRM service.

        Returns:
            Dictionary with service metrics
        """
        url = f"{self.service_url}/metrics"
        try:
            resp = self._sync_client.get(url)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"GenRM metrics request failed: {e}")
            return {}

    def close(self):
        """Close both HTTP clients."""
        self._sync_client.close()
        try:
            self._async_client.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_genrm_client(service_url: str | None = None, timeout: float = 1800.0) -> GenRMClient:
    """Get or create a singleton GenRM client.

    Uses module-level caching to avoid creating a new HTTP client and
    health-check round trip on every call.

    Args:
        service_url: URL of the GenRM service
        timeout: Request timeout in seconds

    Returns:
        GenRMClient instance (cached singleton)
    """
    global _genrm_client
    if _genrm_client is None:
        _genrm_client = GenRMClient(service_url=service_url, timeout=timeout)
    return _genrm_client
