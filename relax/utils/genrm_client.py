# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM Client for accessing GenRM service.

This module provides an async client to communicate with the GenRM service for
generative reward model evaluations.
"""

import asyncio
import math
from typing import TYPE_CHECKING, Dict, List, Optional

import httpx

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.utils import get_serve_url


if TYPE_CHECKING:
    from ray.serve.handle import DeploymentHandle


# Retry policy for transient network failures against the GenRM service.
# Judge calls are cheap (short generations) so a bounded retry with modest
# backoff is safe. 5xx and transport-level errors are retried; 4xx is a
# client bug and re-raised immediately.
_GENRM_MAX_ATTEMPTS = 3
_GENRM_INITIAL_BACKOFF_SEC = 0.5


logger = get_logger(__name__)

# Module-level singleton to avoid creating a new client per request
_genrm_client: Optional["GenRMClient"] = None


def _get_worker_proxy_url() -> str:
    """Choose a healthy worker proxy whose GenRM route responds."""
    import ray
    from ray import serve

    if not ray.is_initialized():
        raise RuntimeError("GENRM_USE_NODE_LOCAL_PROXY requires an initialized Ray cluster")

    proxies = serve.status().proxies
    local_ip = ray.util.get_node_ip_address()
    worker_ips = []
    head_found = False
    for node in ray.nodes():
        if not node["Alive"]:
            continue
        resources = node["Resources"]
        if "node:__internal_head__" in resources or resources.get("head"):
            head_found = True
        elif proxies.get(node["NodeID"]) == "HEALTHY":
            worker_ips.append(node["NodeManagerAddress"])
    if not head_found:
        raise RuntimeError("Cannot identify the Ray head node while selecting a GenRM worker proxy")

    # A proxy can be healthy while its application route stalls.
    with httpx.Client(timeout=2.0, trust_env=False) as client:
        for ip in sorted(worker_ips, key=lambda ip: (ip != local_ip, ip)):
            url = httpx.URL(scheme="http", host=ip, port=8000, path="/genrm")
            try:
                response = client.get(f"{url}/metrics")
                response.raise_for_status()
                metrics = response.json()
            except (httpx.HTTPError, ValueError):
                continue
            if isinstance(metrics, dict) and metrics.get("service") == "genrm":
                return str(url)
    raise RuntimeError("No healthy non-head Ray Serve proxy responded on /genrm/metrics")


class GenRMClient:
    """Async client for GenRM service.

    Provides async methods to interact with the GenRM service for
    reward/preference evaluations over HTTP or a Ray Serve deployment handle.
    """

    def __init__(self, service_url: Optional[str] = None, timeout: float = 1800.0) -> None:
        """Initialize GenRM client.

        Args:
            service_url: URL of the GenRM service. By default, use the head node's Serve proxy.
                Set GENRM_USE_NODE_LOCAL_PROXY to prefer the caller's node and allow another worker proxy.
                When no URL is supplied, GENRM_USE_RAY_HANDLE takes precedence over proxy routing.
            timeout: Request timeout in seconds
        """
        self._use_ray_handle = service_url is None and Envs.GENRM_USE_RAY_HANDLE
        self.timeout = timeout
        self._ray_handle: Optional["DeploymentHandle"] = None
        self.service_url: Optional[str] = None
        if self._use_ray_handle:
            concurrency = Envs.GENRM_RAY_MAX_CONCURRENCY
            self._ray_timeout = min(timeout, Envs.GENRM_RAY_REQUEST_TIMEOUT_S)
            if concurrency < 1 or not math.isfinite(self._ray_timeout) or self._ray_timeout <= 0:
                raise ValueError("GenRM Ray concurrency and request timeout must be positive and finite")
            self._ray_slots = asyncio.Semaphore(concurrency)
            logger.info("GenRMClient using a Ray Serve handle (max_concurrency=%s)", concurrency)
            return

        if service_url is None:
            if Envs.GENRM_USE_NODE_LOCAL_PROXY:
                service_url = _get_worker_proxy_url()
            else:
                service_url = get_serve_url("genrm")

        self.service_url = service_url.rstrip("/")
        # Raise pool limits above httpx's default 100 — a reward step can fire
        # thousands of concurrent judge calls and a small pool serializes them;
        # keepalive_expiry >> the default 5s so reused connections aren't reaped
        # mid-burst.
        self._async_client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_connections=2048, max_keepalive_connections=2048, keepalive_expiry=600),
        )
        # Keep a sync client for health checks during init and non-async contexts
        self._sync_client = httpx.Client(timeout=timeout)

        logger.info(f"GenRMClient initialized with service URL: {self.service_url}")

    def _get_ray_handle(self) -> "DeploymentHandle":
        if self._ray_handle is None:
            import ray
            from ray import serve

            if not ray.is_initialized():
                raise RuntimeError("GENRM_USE_RAY_HANDLE requires an initialized Ray cluster")
            self._ray_handle = serve.get_deployment_handle("GenRM", app_name="genrm").options(method_name="generate")
        return self._ray_handle

    async def _generate_via_ray(self, payload: dict) -> str:
        from ray.exceptions import RayError

        from relax.components.genrm import GenerateRequest

        try:
            request = GenerateRequest(**payload)
        except ValueError:
            # Pydantic validation errors can contain message content.
            raise ValueError("Invalid GenRM request") from None

        backoff = _GENRM_INITIAL_BACKOFF_SEC
        for attempt in range(1, _GENRM_MAX_ATTEMPTS + 1):
            try:
                # Waiting callers stay in this worker instead of entering a Serve router queue.
                async with self._ray_slots:
                    response = self._get_ray_handle().remote(request)
                    try:
                        result = await asyncio.wait_for(response, timeout=self._ray_timeout)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        response.cancel()
                        raise
                return result.response
            except (asyncio.TimeoutError, RayError) as error:
                error_type = type(error).__name__
                if attempt == _GENRM_MAX_ATTEMPTS:
                    raise RuntimeError(f"GenRM Ray request failed after {attempt} attempts ({error_type})") from None
                logger.warning("GenRM Ray request attempt %s/%s failed (%s)", attempt, _GENRM_MAX_ATTEMPTS, error_type)
            await asyncio.sleep(backoff)
            backoff *= 2

    def _get_ray_status(self, method_name: str) -> Dict:
        response = self._get_ray_handle().options(method_name=method_name).remote()
        try:
            return response.result(timeout_s=self._ray_timeout)
        except TimeoutError:
            response.cancel()
            raise

    async def generate(
        self,
        messages: List[dict],
        sampling_params: Optional[Dict] = None,
        route_key: Optional[str] = None,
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
        payload: Dict = {
            "messages": messages,
        }
        if sampling_params is not None:
            payload["sampling_params"] = sampling_params
        if route_key is not None:
            payload["route_key"] = route_key
        if self._use_ray_handle:
            return await self._generate_via_ray(payload)

        url = f"{self.service_url}/generate"
        backoff = _GENRM_INITIAL_BACKOFF_SEC
        for attempt in range(1, _GENRM_MAX_ATTEMPTS + 1):
            try:
                resp = await self._async_client.post(url, json=payload)
                resp.raise_for_status()
                result = resp.json()
                return result.get("response", "")
            except httpx.HTTPStatusError as e:
                # 4xx is a client bug — don't retry.
                if e.response.status_code < 500:
                    logger.error(f"GenRM generate 4xx (not retrying): {e}")
                    raise
                if attempt >= _GENRM_MAX_ATTEMPTS:
                    logger.error(f"GenRM generate 5xx after {attempt} attempts: {e}")
                    raise
                logger.warning(
                    f"GenRM generate 5xx attempt {attempt}/{_GENRM_MAX_ATTEMPTS}, retrying in {backoff:.2f}s: {e}"
                )
            except httpx.HTTPError as e:
                # Transport-level errors (ReadError, ConnectError, timeouts, ...).
                if attempt >= _GENRM_MAX_ATTEMPTS:
                    logger.error(f"GenRM generate transport error after {attempt} attempts ({type(e).__name__}): {e}")
                    raise
                logger.warning(
                    f"GenRM generate transport error attempt {attempt}/{_GENRM_MAX_ATTEMPTS} "
                    f"({type(e).__name__}), retrying in {backoff:.2f}s: {e}"
                )
            except Exception as e:
                logger.error(f"Unexpected error in GenRM generate: {e}")
                raise

            await asyncio.sleep(backoff)
            backoff *= 2

    def health_check(self) -> Dict:
        """Check health status of GenRM service (sync, safe to call at init).

        Returns:
            Dictionary with status information
        """
        if self._use_ray_handle:
            try:
                return self._get_ray_status("health")
            except Exception as error:
                error_type = type(error).__name__
                logger.error("GenRM Ray health check failed (%s)", error_type)
                return {"status": "unhealthy", "error": error_type}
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

    def get_metrics(self) -> Dict:
        """Get metrics from GenRM service.

        Returns:
            Dictionary with service metrics
        """
        if self._use_ray_handle:
            try:
                return self._get_ray_status("metrics")
            except Exception as error:
                logger.error("GenRM Ray metrics request failed (%s)", type(error).__name__)
                return {}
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
        if self._use_ray_handle:
            return
        self._sync_client.close()
        try:
            self._async_client.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def get_genrm_client(service_url: Optional[str] = None, timeout: float = 1800.0) -> GenRMClient:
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
