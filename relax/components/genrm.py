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
from typing import Any

import httpx
import ray
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from ray import serve
from ray.serve.schema import LoggingConfig

from relax.backends.sglang.genrm_router import GenRMRoute, prepare_chat_request
from relax.components.base import Base
from relax.components.rollout_judge_backend import JudgeGenerationError, RolloutJudgeBackend
from relax.distributed.ray.placement_group import create_genrm_managers
from relax.utils.chat_template import encode_generation_ids
from relax.utils.data.processing_utils import load_tokenizer
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


app = FastAPI()
logger = get_logger(__name__)

# Max concurrent in-flight requests per GenRM Serve replica. Ray Serve's default
# of 5 throttles judge dispatch and leaves the SGLang engines idle. The replica
# forwards asynchronously, but HTTP connection-pool assignment runs synchronously
# on its event loop. Keep admission bounded instead of queueing inside that pool.
GENRM_SERVE_MAX_ONGOING_REQUESTS = Envs.GENRM_SERVE_MAX_ONGOING_REQUESTS
_GENRM_HTTP_MAX_CONNECTIONS = 2048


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


class _RouteCache:
    """Resolve one manager-owned endpoint per instance without blocking Serve."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._retry_after = 0.0
        self._route: GenRMRoute | None = None

    async def get(self, manager: Any) -> GenRMRoute:
        async with self._lock:
            if self._route is not None:
                return self._route
            if time.monotonic() < self._retry_after:
                raise RuntimeError("GenRM router discovery is cooling down")
            try:
                self._route = await manager.get_genrm_route.remote()
            except Exception:
                self._retry_after = time.monotonic() + Envs.GENRM_ENGINE_CACHE_REFRESH_COOLDOWN_S
                raise
            return self._route

    def invalidate(self, route: GenRMRoute) -> None:
        # An older failed request must not discard a newly resolved endpoint.
        if self._route is route:
            self._route = None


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
        self.healthy = healthy
        self.role = role

        # Large idle pools can stall the Serve loop during HTTP/1.1 connection assignment.
        max_idle = Envs.GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS
        if not 0 <= max_idle <= _GENRM_HTTP_MAX_CONNECTIONS:
            raise ValueError(f"GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS must be in [0, {_GENRM_HTTP_MAX_CONNECTIONS}]")
        self._logger.info("GenRM HTTP max idle connections = %d", max_idle)

        # Shared HTTP client for engine calls (avoids per-request connection overhead).
        # Raise pool limits well above httpx's default 100 so one replica can fan out
        # many concurrent engine requests; keepalive_expiry >> the default 5s so
        # idle-then-reused connections aren't reaped mid-burst (avoids ReadError/500).
        self._http_client = httpx.AsyncClient(
            timeout=1800,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=_GENRM_HTTP_MAX_CONNECTIONS,
                max_keepalive_connections=max_idle,
                keepalive_expiry=600,
            ),
        )

        if getattr(config, "genrm_backend", "model") == "rollout":
            from relax.distributed.ray.judge_weight_state import get_judge_weight_state
            from relax.utils.utils import get_serve_url

            self.genrm_managers, self.instance_specs, self.tokenizers, self._routes = {}, {}, {}, {}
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
        self._routes: dict[str, _RouteCache] = {key: _RouteCache() for key in self.genrm_managers}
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

    @app.post("/generate", response_model_exclude_none=True)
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
        """Forward non-streaming OpenAI chat. For dedicated judges, select the instance
        with route_key and optionally provide X-SMG-Routing-Key for replica affinity.
        """
        try:
            payload = await request.json()
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Judge request") from error
        if self.rollout_backend is not None:
            return await self._rollout_chat(payload)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Expected a chat request")
        route_key = payload.pop("route_key", None)
        if route_key is not None and not isinstance(route_key, str):
            raise HTTPException(status_code=422, detail="Invalid GenRM route_key")
        try:
            key = self._resolve_instance_key(route_key)
        except RuntimeError as error:
            raise HTTPException(status_code=422, detail="Unknown GenRM route_key") from error
        return await self._post_to_router(
            key, "/v1/chat/completions", payload, routing_key=request.headers.get("X-SMG-Routing-Key")
        )

    def _resolve_instance_key(self, route_key: str | None) -> str:
        if route_key is None and len(self.genrm_managers) == 1:
            return next(iter(self.genrm_managers))
        key = route_key or _DEFAULT_INSTANCE_KEY
        if key not in self.genrm_managers:
            raise RuntimeError(
                f"No GenRM instance registered for route_key={key!r}; available={list(self.genrm_managers)}"
            )
        return key

    async def _encode_text_messages(self, key: str, messages: list[dict], chat_template_kwargs: dict) -> list[int]:
        # Keep synchronous template rendering and tokenization off the replica's event loop.
        return await asyncio.to_thread(encode_generation_ids, self.tokenizers[key], messages, **chat_template_kwargs)

    async def _call_engine(
        self, route_key: str | None, messages: list[dict], sampling_params: dict | None = None
    ) -> str:
        """Generate judge text on an engine of the selected instance."""
        key = self._resolve_instance_key(route_key)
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

        output = await self._post_to_router(key, path, payload)
        if has_image:
            return output["choices"][0]["message"]["content"] or ""
        return output.get("text", "")

    async def _post_to_router(
        self, key: str, path: str, payload: dict[str, Any], *, routing_key: str | None = None
    ) -> dict[str, Any]:
        cache = self._routes[key]
        attempts = max(1, Envs.GENRM_ENGINE_RETRY_ATTEMPTS)
        for attempt in range(1, attempts + 1):
            route = await cache.get(self.genrm_managers[key])
            data = payload
            if path == "/v1/chat/completions":
                try:
                    data = prepare_chat_request(payload, route.model)
                except ValueError as error:
                    raise HTTPException(status_code=400, detail=str(error)) from error
            try:
                response = await self._http_client.post(
                    route.url + path, json=data, headers=route.headers(routing_key)
                )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if 400 <= status < 500:
                    # Validation errors can contain the messages or image data.
                    raise HTTPException(status_code=status, detail="GenRM engine rejected the request") from error
                if status < 500 or attempt == attempts:
                    raise
            except httpx.TransportError:
                cache.invalidate(route)
                if attempt == attempts:
                    raise
            # The router has retries disabled. Re-enter its load balancer once per attempt.
            await asyncio.sleep(0.3 * attempt)
        raise RuntimeError("GenRM retry budget exhausted")

    @app.get("/health")
    async def health(self) -> dict:
        """Health check endpoint; reports per-instance status."""
        if self.rollout_backend is not None:
            state = await self.rollout_backend.state.snapshot.remote()
            return {"status": "healthy", "service": "genrm", "backend": "rollout", **state}
        instances = {}
        for key, manager in self.genrm_managers.items():
            try:
                is_healthy = ray.get(manager.health_check.remote())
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


# ── Compatibility wrapper for old imports ─────────────────────────────────
GENRM_ROLE = "genrm"


def register_genrm(config, algo: dict) -> list[str]:
    """Compatibility wrapper; optional-role wiring lives in ``relax.core``."""
    from relax.core.optional_roles import register_genrm as _register_genrm

    return _register_genrm(config, algo)
