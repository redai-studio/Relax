# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GenRM Service Implementation.

This module provides a Ray Serve deployment for Generative Reward Model
(genRM), which evaluates responses using LLM-based preference prediction.

A single Serve deployment can host multiple genRM instances (distinct
models/configs), routed by a caller-supplied ``route_key`` -- typically the
name of the reward/scoring task invoking it. Requests that omit ``route_key``
fall back to the sole "__default__" instance (the legacy single-model config).
"""

import asyncio
import time
from argparse import Namespace
from itertools import cycle
from typing import Any

import httpx
import ray
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from ray import serve
from ray.serve.schema import LoggingConfig

from relax.components.base import Base
from relax.components.rollout_judge_backend import JudgeGenerationError, RolloutJudgeBackend
from relax.components.scale_api import (
    CancelAllScaleOutRequestsRequest,
    CancelAllScaleOutRequestsResponse,
    CancelResponse,
    ScaleInAPIRequest,
)
from relax.core.node_group_affinity import genrm_elastic_enabled
from relax.distributed.ray.placement_group import create_genrm_managers
from relax.distributed.ray.rollout_scale_types import ScaleInStatus, ScaleOutStatus, is_scale_request_terminal
from relax.utils.chat_template import encode_generation_ids
from relax.utils.data.processing_utils import load_tokenizer
from relax.utils.env import Envs
from relax.utils.genrm_client import GENRM_KEEPALIVE_EXPIRY, GenRMUnavailable, genrm_request_lease, trace_genrm_request
from relax.utils.logging_utils import get_logger


app = FastAPI()
logger = get_logger(__name__)

# Max concurrent in-flight requests per GenRM Serve replica. Ray Serve's default
# of 5 throttles judge dispatch and leaves the SGLang engines idle. The replica
# forwards asynchronously, but HTTP connection-pool assignment runs synchronously
# on its event loop. Keep admission bounded instead of queueing inside that pool.
GENRM_SERVE_MAX_ONGOING_REQUESTS = Envs.GENRM_SERVE_MAX_ONGOING_REQUESTS
_GENRM_HTTP_MAX_CONNECTIONS = 2048


async def _wait_for_scale_rpc(ref, timeout: float | None) -> dict | None:
    if timeout is None:
        return await ref
    # wait_for can return a value from an RPC that suppressed cancellation.
    # Decide the timeout before cancelling, even if the event loop timer fired early.
    task = asyncio.ensure_future(ref)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
        if not done:
            raise asyncio.TimeoutError
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()
        task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
        raise
    return task.result()


def _validate_genrm_concurrency(max_ongoing_requests: int) -> None:
    """Reject pool oversubscription before allocating GenRM engines."""
    if not 0 < max_ongoing_requests <= _GENRM_HTTP_MAX_CONNECTIONS:
        raise ValueError(
            f"GENRM_SERVE_MAX_ONGOING_REQUESTS={max_ongoing_requests} must be positive and must not exceed "
            f"the GenRM HTTP pool capacity ({_GENRM_HTTP_MAX_CONNECTIONS}). "
            "Oversubscription can stall the event loop in HTTP connection-pool assignment and leave GPUs idle. "
            "Set GENRM_SERVE_MAX_ONGOING_REQUESTS=256 to queue excess requests in Ray Serve."
        )
    if max_ongoing_requests > 256:
        logger.warning(
            "GENRM_SERVE_MAX_ONGOING_REQUESTS=%s exceeds the recommended default of 256. "
            "Fitting within the HTTP pool capacity (%s) does not guarantee good throughput: "
            "pool scans run on the event loop. Monitor GenRM latency and CPU utilization when tuning this limit.",
            max_ongoing_requests,
            _GENRM_HTTP_MAX_CONNECTIONS,
        )


# NOTE: GENRM_SERVE_MAX_ONGOING_REQUESTS above must stay module-level — it feeds
# the @serve.deployment decorator, which runs at import. The retry count has no
# such constraint, so it is read at the call site to stay lazy.

# Sentinel instance key for the legacy single-model config (--genrm-model-path)
# and for requests that don't pass a route_key.
_DEFAULT_INSTANCE_KEY = "__default__"


class Message(BaseModel):
    """Single chat message."""

    role: str
    content: str


class GenerateRequest(BaseModel):
    """Request model for genRM generation (OpenAI chat format).

    Image inputs use OpenAI `image_url` parts in message content. Image
    requests accept temperature, top_p, top_k, and max_new_tokens in
    sampling_params.
    """

    messages: list[Message] | list[dict]
    sampling_params: dict | None = None
    route_key: str | None = None


class GenerateResponse(BaseModel):
    """Response model for genRM generation.

    Returns the raw model response text.
    """

    response: str
    weight_version: str | None = None
    weight_epoch: int | None = None


class GenRMScaleRequest(BaseModel):
    model_name: str | None = None
    num_replicas: int = Field(ge=1, strict=True)
    timeout_secs: float = Field(default=300, gt=0, allow_inf_nan=False)
    wait: bool = True


class GenRMScaleInRequest(GenRMScaleRequest, ScaleInAPIRequest):
    """Scale in by target count or by elastic engine URL."""

    num_replicas: int = Field(default=0, ge=0, strict=True)

    @model_validator(mode="after")
    def require_target(self) -> "GenRMScaleInRequest":
        if not self.num_replicas and not self.engine_urls:
            raise ValueError("Specify a positive num_replicas or engine_urls")
        return self


class _EngineCacheState:
    """Per-instance round-robin cache over a GenRMManager's live engine list.

    Isolated per route_key so a dead/rebuilt engine on one instance never
    perturbs another instance's cycle.
    """

    def __init__(self) -> None:
        self.hosts_ports: list | None = None
        self.cycle: Any | None = None
        self.refreshed_at: float = 0.0

    def invalidate(self) -> None:
        now = time.monotonic()
        if now - self.refreshed_at < Envs.GENRM_ENGINE_CACHE_REFRESH_COOLDOWN_S:
            return
        self.hosts_ports = None

    def needs_refresh(self) -> bool:
        if self.hosts_ports is None:
            return True
        if self.hosts_ports:
            return False
        return time.monotonic() - self.refreshed_at >= Envs.GENRM_ENGINE_CACHE_REFRESH_COOLDOWN_S

    def refresh(self, hosts_ports: list) -> None:
        self.refreshed_at = time.monotonic()
        # Swap the list and its cycle together: the manager compacts the list
        # over dead engines, so a cycle built for the old length would hand
        # back an out-of-range index.
        self.cycle = cycle(range(len(hosts_ports)))
        self.hosts_ports = hosts_ports


@serve.deployment(
    max_ongoing_requests=GENRM_SERVE_MAX_ONGOING_REQUESTS,
    logging_config=LoggingConfig(
        log_level="WARNING",
        enable_access_log=False,  # 关闭 HTTP 访问日志
    ),
)
@serve.ingress(app)
class GenRM(Base):
    """GenRM Service for generative reward model evaluation.

    This service uses SGLang engines to perform preference evaluation by
    comparing model responses against ground truth or standards. It may host
    one or more genRM instances (models/configs), routed by ``route_key``.
    """

    rollout_backend: RolloutJudgeBackend | None = None
    _elastic = False

    def __init__(
        self,
        healthy: Any,
        pg: Any | None,
        num_gpus: int,
        config: Namespace,
        role: str,
        runtime_env: dict | None = None,
    ) -> None:
        """Initialize GenRM service.

        Args:
            healthy: Remote health manager actor handle.
            pg: Placement group for resource allocation.
            num_gpus: Number of GPUs allocated (used by Service framework).
            config: Runtime configuration namespace.
            role: Role name (should be "genrm").
            runtime_env: Optional Ray runtime environment dict.
        """
        super().__init__()
        _validate_genrm_concurrency(GENRM_SERVE_MAX_ONGOING_REQUESTS)
        self._logger.info(
            "GenRM concurrency limits: max_ongoing_requests=%s, http_max_connections=%s",
            GENRM_SERVE_MAX_ONGOING_REQUESTS,
            _GENRM_HTTP_MAX_CONNECTIONS,
        )
        self.config = config
        self._elastic = genrm_elastic_enabled(config)
        self.healthy = healthy
        self.role = role

        # Large idle pools can stall the Serve loop during HTTP/1.1 connection assignment.
        max_idle = Envs.GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS
        if not 0 <= max_idle <= _GENRM_HTTP_MAX_CONNECTIONS:
            raise ValueError(f"GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS must be in [0, {_GENRM_HTTP_MAX_CONNECTIONS}]")
        self._logger.info("GenRM HTTP max idle connections = %d", max_idle)

        # Shared HTTP client for engine calls (avoids per-request connection overhead).
        # Raise pool limits well above httpx's default 100 so one replica can fan out
        # many concurrent engine requests.
        self._http_client = httpx.AsyncClient(
            timeout=1800,
            event_hooks={"request": [trace_genrm_request]},
            trust_env=False,
            limits=httpx.Limits(
                max_connections=_GENRM_HTTP_MAX_CONNECTIONS,
                max_keepalive_connections=max_idle,
                keepalive_expiry=GENRM_KEEPALIVE_EXPIRY,
            ),
        )

        if getattr(config, "genrm_backend", "model") == "rollout":
            from relax.distributed.ray.judge_weight_state import get_judge_weight_state
            from relax.utils.utils import get_serve_url

            self.genrm_managers, self.instance_specs, self.tokenizers, self._engine_caches = {}, {}, {}, {}
            self.rollout_backend = RolloutJudgeBackend(
                self._http_client,
                get_judge_weight_state(config._genrm_rollout_state_name),
                get_serve_url("rollout"),
                getattr(config, "sglang_served_model_name", None) or config.hf_checkpoint,
                config.genrm_sampling_config or {},
                attempts=Envs.GENRM_ENGINE_RETRY_ATTEMPTS,
                timeout=config.rollout_http_timeout,
            )
            return

        # Legacy single-instance configurations resolve to the sole default manager.
        self.genrm_managers = create_genrm_managers(config, pg, runtime_env=runtime_env)
        self.instance_specs = config._genrm_instances_resolved
        self._engine_caches: dict[str, _EngineCacheState] = {key: _EngineCacheState() for key in self.genrm_managers}
        self._logger.info(f"GenRM service initialized successfully: instances={list(self.genrm_managers)}")

        # Load one tokenizer per instance -- distinct instances may be distinct
        # models with distinct tokenizers/chat templates.
        self.tokenizers = {
            key: load_tokenizer(spec["model_path"], trust_remote_code=True)
            for key, spec in self.instance_specs.items()
        }

    def run(self):
        """GenRM is a passive HTTP service, no background loop needed.

        Unlike Actor or Rollout, GenRM only responds to incoming requests and
        does not actively produce work. Return None so the Controller training
        loop does not block on it.
        """
        return None

    @app.post(
        "/generate",
        response_model_exclude_none=True,
        responses={503: {"description": "GenRM is temporarily unavailable. Retry the request."}},
    )
    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Generate response for given chat messages.

        Takes OpenAI-style messages as input, sends to SGLang engine,
        and returns the raw model response. The caller is responsible
        for formatting the prompt and parsing the response.

        Args:
            request: GenerateRequest containing messages list, optional
                sampling_params, and an optional route_key selecting which
                genRM instance to use (defaults to the sole instance).

        Returns:
            GenerateResponse containing raw model response text
        """
        try:
            messages = [m if isinstance(m, dict) else m.model_dump() for m in request.messages]
            if self.rollout_backend is not None:
                if request.route_key not in (None, _DEFAULT_INSTANCE_KEY):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Omit route_key or use {_DEFAULT_INSTANCE_KEY!r} with rollout GenRM.",
                    )
                try:
                    payload = self.rollout_backend.generation_payload(messages, request.sampling_params)
                except ValueError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
                output = await self._rollout_chat(payload)
                return GenerateResponse(
                    response=(output["choices"][0]["message"].get("content") or "").strip(),
                    weight_version=output["relax_judge_weight_version"],
                    weight_epoch=output["relax_judge_weight_epoch"],
                )
            text = await self._call_engine(request.route_key, messages, request.sampling_params)
            return GenerateResponse(response=text.strip())

        except HTTPException:
            raise
        except Exception as e:
            self._logger.error(f"GenRM generation failed (route_key={request.route_key}): {e}")
            raise

    async def _rollout_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.rollout_backend is None:
            raise HTTPException(status_code=404, detail="OpenAI Judge forwarding requires the rollout backend")
        try:
            return await self.rollout_backend.chat(payload)
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid rollout Judge request") from error
        except httpx.HTTPStatusError as error:
            raise HTTPException(
                status_code=error.response.status_code, detail="Rollout Judge engine rejected the request"
            ) from error
        except asyncio.TimeoutError as error:
            raise HTTPException(status_code=504, detail="Rollout Judge timed out") from error
        except JudgeGenerationError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.post("/v1/chat/completions")
    async def chat_completions(self, request: Request) -> dict[str, Any]:
        if self.rollout_backend is None:
            raise HTTPException(status_code=404, detail="OpenAI Judge forwarding requires the rollout backend")
        try:
            payload = await request.json()
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid rollout Judge request") from error
        return await self._rollout_chat(payload)

    def _resolve_instance_key(self, route_key: str | None) -> str:
        if route_key is None and len(self.genrm_managers) == 1:
            return next(iter(self.genrm_managers))
        key = route_key or _DEFAULT_INSTANCE_KEY
        if key not in self.genrm_managers:
            raise RuntimeError(
                f"No GenRM instance registered for route_key={key!r}; available={list(self.genrm_managers)}"
            )
        return key

    def _pick_engine(self, route_key: str | None) -> tuple[str, int, str, int]:
        """Round-robin one live engine of the instance selected by
        ``route_key``, refreshing that instance's cache if it was dropped."""
        key = self._resolve_instance_key(route_key)
        cache = self._engine_caches[key]
        if cache.needs_refresh():
            hosts_ports = ray.get(self.genrm_managers[key].get_engine_hosts_ports.remote())
            cache.refresh(hosts_ports)

        hosts_ports = cache.hosts_ports
        if not hosts_ports:
            raise RuntimeError(f"No genRM engines available for instance '{key}'")

        # Thread-safe round-robin via itertools.cycle (next() is atomic in CPython).
        # Re-read the local alias, not cache.*, so a concurrent invalidation
        # can't make the index and the list disagree.
        idx = next(cache.cycle) % len(hosts_ports)
        host, port = hosts_ports[idx]
        return key, idx, host, port

    async def _encode_text_messages(self, key: str, messages: list[dict], chat_template_kwargs: dict) -> list[int]:
        # Keep synchronous template rendering and tokenization off the replica's event loop.
        return await asyncio.to_thread(encode_generation_ids, self.tokenizers[key], messages, **chat_template_kwargs)

    async def _call_engine(
        self, route_key: str | None, messages: list[dict], sampling_params: dict | None = None
    ) -> str:
        """Generate judge text on an engine of the selected instance."""
        if self._elastic:
            key = self._resolve_instance_key(route_key)
        else:
            key, _, host, port = self._pick_engine(route_key)
        sampling_config = self.instance_specs[key]["sampling_config"]
        chat_template_kwargs = sampling_config.get("chat_template_kwargs", {}) or {}
        defaults = {
            "temperature": sampling_config.get("temperature", 0.2),
            "top_p": sampling_config.get("top_p", 1.0),
            "top_k": sampling_config.get("top_k", -1),
            "max_new_tokens": sampling_config.get("max_response_len", 1024),
        }
        sampling = {**defaults, **(sampling_params or {})}
        has_image = any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message["content"]
        )
        if has_image:
            # Only sampling options from the GenRM client contract belong in the flat chat payload.
            unsupported = sampling.keys() - defaults.keys()
            if unsupported:
                raise HTTPException(
                    status_code=422, detail=f"Unsupported image sampling parameters: {sorted(unsupported)}"
                )
            # SGLang's chat handler applies the model's multimodal template and processes the images together.
            path = "/v1/chat/completions"
            sampling["max_tokens"] = sampling.pop("max_new_tokens")
            payload = {"messages": messages, "chat_template_kwargs": chat_template_kwargs, **sampling}
        else:
            path = "/generate"
            input_ids = await self._encode_text_messages(key, messages, chat_template_kwargs)
            payload = {"input_ids": input_ids, "sampling_params": sampling}

        # Retry transient resets (transport-level or 5xx) with short backoff so
        # bursty colocate contention doesn't surface as a 500; 4xx is a client bug
        # (terminal) and a cancellation (caller timeout) is never retried.
        # Serve→engine retry attempts for transient resets (ReadError / 5xx under
        # bursty colocate contention), absorbing them before they surface as a 500
        # to the client. Set 1 to disable.
        retry_attempts = Envs.GENRM_ENGINE_RETRY_ATTEMPTS
        for attempt in range(1, retry_attempts + 1):
            try:
                if self._elastic:
                    async with genrm_request_lease(self.genrm_managers[key]) as lease:
                        lease.dispatched = True
                        try:
                            resp = await self._http_client.post(
                                f"{lease.url}{path}",
                                json={**payload, "rid": lease.request_id},
                                headers={"x-relax-genrm-rid": lease.request_id},
                            )
                            resp.raise_for_status()
                        except httpx.HTTPStatusError as error:
                            if not lease.observe_error(error):
                                raise
                        else:
                            output = resp.json()
                            if lease.observe_response(output) != "abort":
                                break
                    raise HTTPException(
                        status_code=503, detail="GenRM generation was interrupted", headers={"Retry-After": "1"}
                    )
                else:
                    resp = await self._http_client.post(f"http://{host}:{port}{path}", json=payload)
                    resp.raise_for_status()
                    output = resp.json()
                    break
            except GenRMUnavailable as e:
                raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "1"}) from e
            except httpx.HTTPError as e:
                status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else 0
                if 400 <= status < 500:
                    # SGLang validation errors can include the original messages or image data.
                    raise HTTPException(status_code=status, detail="GenRM engine rejected the request") from e
                if (status == 0 or status >= 500) and attempt < retry_attempts:
                    # A transport error means this engine may be gone and its
                    # replacement will come back on a different port, so drop the
                    # cache and re-pick — retrying the same dead host is useless.
                    if not self._elastic:
                        if status == 0:
                            self._engine_caches[key].invalidate()
                        _, _, host, port = self._pick_engine(route_key)
                    await asyncio.sleep(0.3 * attempt)
                    continue
                raise
        else:
            raise RuntimeError("GenRM retry limit must be positive")
        if has_image:
            return output["choices"][0]["message"]["content"] or ""
        return output.get("text", "")

    def _scale_manager(self, model_name: str | None) -> tuple[str, Any]:
        try:
            key = self._resolve_instance_key(model_name)
        except RuntimeError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return key, self.genrm_managers[key]

    def _scale_managers(self, model_name: str | None) -> dict[str, Any]:
        if model_name is None:
            return self.genrm_managers
        key, manager = self._scale_manager(model_name)
        return {key: manager}

    @app.get("/engines")
    async def engines(self, model_name: str | None = None) -> dict:
        managers = self._scale_managers(model_name)
        refs = [manager.describe_genrm.remote() for manager in managers.values()]
        results = await asyncio.gather(*refs, return_exceptions=True)
        models = {}
        issues = []
        for key, capacity in zip(managers, results, strict=True):
            if isinstance(capacity, BaseException):
                issues.append({"scope": key, "reason": "discovery_error"})
                continue
            engine_rows = capacity.pop("engines")
            models[key] = {**capacity, "engine_groups": [{"engines": engine_rows}]}
        return {"role": "genrm", "models": models, "observation": {"complete": not issues, "issues": issues}}

    async def _scale(self, direction: str, request: GenRMScaleRequest) -> Any:
        key, manager = self._scale_manager(request.model_name)
        options = {}
        if isinstance(request, GenRMScaleInRequest):
            options = {"engine_urls": tuple(request.engine_urls), "force": request.force, "dry_run": request.dry_run}
        deadline = time.monotonic() + request.timeout_secs
        request_id = None

        def remaining() -> float:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise asyncio.TimeoutError
            return budget

        try:
            timeout = remaining() if request.wait else None
            receipt = manager.request_scale.remote(direction, request.num_replicas, request.timeout_secs, **options)
            result = await _wait_for_scale_rpc(receipt, timeout)
            request_id = result.get("request_id")
            if request.wait:
                remaining()
            if result["status"] == "INVALID":
                raise HTTPException(status_code=400, detail=result["error_message"])
            if result["status"] == "CONFLICT":
                raise HTTPException(status_code=409, detail=result["error_message"])
            if request.wait and result["status"] != "NOOP":
                interval = min(0.25, request.timeout_secs / 4)
                while not is_scale_request_terminal(f"scale_{direction}", result["status"]):
                    await asyncio.sleep(min(interval, remaining()))
                    timeout = remaining()
                    result = await _wait_for_scale_rpc(manager.get_scale_status.remote(direction, request_id), timeout)
                    remaining()  # A late terminal result must not beat the timeout callback.
                    if result is None:
                        raise HTTPException(status_code=404, detail=f"Unknown GenRM operation {request_id}")
        except asyncio.TimeoutError as exc:
            if not request.wait:
                raise
            raise HTTPException(status_code=504, detail={"request_id": request_id, "model_name": key}) from exc
        result["model_name"] = key
        if result["status"] == "FAILED":
            return JSONResponse(result, status_code=503)
        return result

    @app.post("/scale_out")
    async def scale_out(self, request: GenRMScaleRequest) -> Any:
        return await self._scale("out", request)

    @app.post("/scale_in")
    async def scale_in(self, request: GenRMScaleInRequest) -> Any:
        return await self._scale("in", request)

    @staticmethod
    def _validate_scale_filter(direction: str, status: str | None) -> None:
        statuses = ScaleOutStatus if direction == "out" else ScaleInStatus
        if status is not None and status not in {state.value for state in statuses}:
            raise HTTPException(status_code=400, detail=f"Invalid scale-{direction} status: {status!r}")

    async def _list_scale_requests(self, direction: str, model_name: str | None, status: str | None) -> dict:
        self._validate_scale_filter(direction, status)
        managers = self._scale_managers(model_name)
        replies = await asyncio.gather(
            *(manager.list_genrm_scale_requests.remote(direction, status) for manager in managers.values())
        )
        operations = [{**row, "model_name": key} for key, rows in zip(managers, replies, strict=True) for row in rows]
        operations.sort(key=lambda row: row["created_at"], reverse=True)
        return {
            "requests": operations,
            "total_count": len(operations),
            "model_name": model_name,
            "status_filter": status,
        }

    @app.get("/scale_out")
    async def list_scale_out_requests(self, model_name: str | None = None, status: str | None = None) -> dict:
        return await self._list_scale_requests("out", model_name, status)

    @app.get("/scale_in")
    async def list_scale_in_requests(self, model_name: str | None = None, status: str | None = None) -> dict:
        return await self._list_scale_requests("in", model_name, status)

    async def _scale_status(self, direction: str, request_id: str, model_name: str | None) -> dict:
        for key, manager in self._scale_managers(model_name).items():
            result = await manager.get_scale_status.remote(direction, request_id)
            if result is not None:
                return {**result, "model_name": key}
        raise HTTPException(status_code=404, detail=f"Unknown GenRM operation {request_id}")

    @app.get("/scale_out/{request_id}")
    async def scale_out_status(self, request_id: str, model_name: str | None = None) -> dict:
        return await self._scale_status("out", request_id, model_name)

    @app.get("/scale_in/{request_id}")
    async def scale_in_status(self, request_id: str, model_name: str | None = None) -> dict:
        return await self._scale_status("in", request_id, model_name)

    @app.post("/scale_out/{request_id}/cancel")
    async def cancel_scale_out(self, request_id: str, model_name: str | None = None) -> CancelResponse:
        for manager in self._scale_managers(model_name).values():
            result = await manager.cancel_genrm_scale_out.remote(request_id)
            if result is not None:
                if "error" in result:
                    raise HTTPException(status_code=400, detail=result["error"])
                return CancelResponse(request_id=request_id, status=result["status"], message="Cancellation accepted")
        raise HTTPException(status_code=404, detail=f"Unknown GenRM operation {request_id}")

    @app.post("/scale_out_cancel")
    async def cancel_all_scale_out_requests(
        self, request: CancelAllScaleOutRequestsRequest
    ) -> CancelAllScaleOutRequestsResponse:
        self._validate_scale_filter("out", request.status_filter)
        managers = self._scale_managers(request.model_name)
        replies = await asyncio.gather(
            *(
                manager.cancel_genrm_scale_out_requests.remote(request.status_filter, request.dry_run)
                for manager in managers.values()
            )
        )
        succeeded = [request_id for result in replies for request_id in result["succeeded"]]
        skipped = [row for result in replies for row in result["skipped"]]
        return CancelAllScaleOutRequestsResponse(
            succeeded=succeeded,
            skipped=skipped,
            total_count=len(succeeded) + len(skipped),
            dry_run=request.dry_run,
            filters={"model_name": request.model_name, "status_filter": request.status_filter},
        )

    @app.get("/health")
    async def health(self) -> dict:
        """Health check endpoint; reports per-instance status."""
        if self.rollout_backend is not None:
            state = await self.rollout_backend.state.snapshot.remote()
            return {"status": "healthy", "service": "genrm", "backend": "rollout", **state}
        instances = {}
        for key, manager in self.genrm_managers.items():
            try:
                is_healthy = await manager.health_check.remote()
                instances[key] = {"status": "healthy" if is_healthy else "unhealthy"}
            except Exception as e:
                self._logger.error(f"GenRM health check failed for instance '{key}': {e}")
                instances[key] = {"status": "unhealthy", "error": str(e)}
        overall = "healthy" if all(v["status"] == "healthy" for v in instances.values()) else "unhealthy"
        if list(instances) == [_DEFAULT_INSTANCE_KEY]:
            result = {"status": overall, "service": "genrm"}
            if "error" in instances[_DEFAULT_INSTANCE_KEY]:
                result["error"] = instances[_DEFAULT_INSTANCE_KEY]["error"]
            return result
        return {"status": overall, "service": "genrm", "instances": instances}

    @app.get("/metrics")
    async def metrics(self) -> dict:
        """Metrics endpoint; reports per-instance stats."""
        if self.rollout_backend is not None:
            return {
                "service": "genrm",
                "backend": "rollout",
                "num_gpus": 0,
                "num_engines": 0,
                **await self.rollout_backend.state.snapshot.remote(),
            }
        instances = {
            key: {
                "model_path": spec["model_path"],
                "num_gpus": spec["num_gpus"],
                "num_engines": spec["num_gpus"] // spec["num_gpus_per_engine"],
            }
            for key, spec in self.instance_specs.items()
        }
        if list(instances) == [_DEFAULT_INSTANCE_KEY]:
            return {"service": "genrm", **instances[_DEFAULT_INSTANCE_KEY]}
        return {"service": "genrm", "instances": instances}

    def invalidate_engine_cache(self) -> None:
        """Discard the previous slot ownership even within the failure
        cooldown."""
        self._engine_caches = {key: _EngineCacheState() for key in self.genrm_managers}

    def get_genrm_manager(self, route_key: str | None = None) -> Any:
        """Get one GenRM manager by route key.

        Omitting ``route_key`` remains supported when exactly one instance is
        configured.
        """
        return self.genrm_managers[self._resolve_instance_key(route_key)]

    def onload(self) -> None:
        """Load genRM model weights to GPU, for every instance."""
        self._logger.info("GenRM onload requested")
        ray.get([m.onload.remote() for m in self.genrm_managers.values()])

    def offload(self) -> None:
        """Offload genRM model weights from GPU, for every instance."""
        self._logger.info("GenRM offload requested")
        ray.get([m.offload.remote() for m in self.genrm_managers.values()])

    async def dispose_genrm(self, *, force: bool = False) -> None:
        results = []

        async def dispose(manager):
            # Stay within the controller's 70s limit, including the 60s replica drain.
            try:
                await asyncio.wait_for(manager.stop_genrm_admission.remote(), timeout=5)
            except Exception as exc:
                results.append(exc)
            await asyncio.wait_for(manager.shutdown.remote(force=force), timeout=62)

        try:
            calls = (dispose(manager) for manager in self.genrm_managers.values())
            results.extend(await asyncio.gather(*calls, return_exceptions=True))
        finally:
            try:
                await self._http_client.aclose()
            except Exception as exc:
                results.append(exc)
        for result in results:
            if isinstance(result, BaseException):
                raise result


# ── Compatibility wrapper for old imports ─────────────────────────────────
GENRM_ROLE = "genrm"


def register_genrm(config, algo: dict) -> list[str]:
    """Compatibility wrapper; optional-role wiring lives in ``relax.core``."""
    from relax.core.optional_roles import register_genrm as _register_genrm

    return _register_genrm(config, algo)
