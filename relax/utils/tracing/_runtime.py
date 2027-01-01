# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax configuration and rollout ownership adapter for rl_lens.

The standalone SDK owns OTel providers and span state. Relax selects and
propagates the context for inference requests.
"""

from __future__ import annotations

import inspect
import os
import time
import uuid
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rl_lens import RLTracer, Stage, TraceConfig, iteration_context
from rl_lens import current_headers as current_headers
from rl_lens import current_stage as current_stage
from rl_lens import flush as flush
from rl_lens import get_runtime_envs as sdk_get_runtime_envs
from rl_lens import initialize_run as sdk_initialize_run
from rl_lens import iteration_attributes as iteration_attributes
from rl_lens import process_attributes as sdk_process_attributes
from rl_lens import process_group as process_group
from rl_lens import process_role as process_role
from rl_lens import set_process_attribute as set_process_attribute
from rl_lens import set_process_role as set_process_role
from rl_lens import traced as traced

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Callable, Iterator


logger = get_logger(__name__)
stages = RLTracer()

_JOB_CONFIG_FIELDS = (
    "dynamic_sampling_filter_path",
    "partial_rollout",
    "hybrid",
    "fully_async",
    "colocate",
    "agentic_prelaunch",
    "rollout_batch_size",
    "over_sampling_batch_size",
    "n_samples_per_prompt",
    "num_rollout",
)


def enabled() -> bool:
    """Read the process configuration prepared by initialize_run."""
    return TraceConfig.is_enabled() and bool(os.environ.get("RL_LENS_RUN_ID"))


def initialize_run(args: Namespace) -> None:
    """Initialize the shared run identity and optional backend tracing."""
    run_id = os.environ.get("RUN_NAME") or f"{time.strftime('run_%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}"
    if Envs.RELAX_TRACING_ENABLED:
        os.environ["RL_LENS_ENABLED"] = "true"
        _configure_tracing_backends(args, run_id)
    sdk_initialize_run(run_id)
    if enabled():
        logger.info("relax tracing enabled, run:%s exporter:%s", run_id, os.environ["RL_LENS_EXPORTER"])


def _configure_tracing_backends(args: Namespace, run_id: str) -> None:
    if os.environ.get("RL_LENS_EXPORTER", "").strip() == "file":
        return

    endpoint = Envs.RELAX_TRACING_ENDPOINT or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if endpoint:
        os.environ.update(
            OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=endpoint,
            OTEL_EXPORTER_OTLP_TRACES_PROTOCOL="http/protobuf",
        )
    backends = {name.strip().lower() for name in Envs.RELAX_TRACING_BACKENDS.split(",") if name.strip()}
    if endpoint and ("sglang" in backends or getattr(args, "sglang_enable_trace", False)):
        args.sglang_enable_trace = True
        args.sglang_otlp_traces_endpoint = endpoint
    if "megatron" in backends:
        os.environ.update(
            NEMO_LENS_ENABLED="1",
            NEMO_LENS_EXPORTER="otlp",
            NEMO_LENS_METRICS_ENABLED="0",
            NEMO_LENS_LOGS_ENABLED="0",
            NEMO_LENS_RUN_ID=run_id,
        )
        os.environ.setdefault("NEMO_LENS_SPAN_GROUPS", "per_step,microbatch")
        os.environ.setdefault("NEMO_LENS_EXPORT_STRATEGY", "all_ranks")


def get_runtime_envs() -> dict[str, str]:
    """Forward SDK configuration and native Megatron telemetry to workers."""
    return {
        **sdk_get_runtime_envs(),
        **{key: value for key, value in os.environ.items() if key.startswith("NEMO_LENS_")},
    }


def record_job_setup(args: Namespace) -> None:
    """Record selected configuration values after service preparation."""
    with stage("relax.job.setup", level=1) as span:
        for key in _JOB_CONFIG_FIELDS:
            span.set(f"args.{key}", getattr(args, key, None))


def run_id() -> str:
    return os.environ.get("RL_LENS_RUN_ID", "")


def process_attributes() -> dict[str, Any]:
    """Return the run identity and all SDK process defaults for native
    telemetry."""
    return {"rl.run.id": run_id(), **sdk_process_attributes()}


def model_name(args: Namespace, role: str = "actor") -> str | None:
    keys = {
        "reference": ("ref_load", "hf_checkpoint"),
        "teacher": ("teacher_hf_checkpoint", "opd_teacher_load", "teacher_load", "teacher_model_path"),
        "critic": ("critic_load", "hf_checkpoint"),
    }.get(role, ("hf_checkpoint", "model_name"))
    for key in keys:
        value = getattr(args, key, None)
        if value:
            return Path(str(value).rstrip("/")).name
    return None


@contextmanager
def stage(name: str, *, level: int | None = None, **options: Any) -> Iterator[Stage]:
    """Record a stage with an explicit collection level (default: 2)."""
    with Stage(name, level=level, **options) as observation:
        yield observation


def inject_context(
    headers: dict[str, str] | None = None,
    *,
    parent: Stage | None = None,
    provided: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Inject context in place when a span is recording, otherwise return
    headers unchanged."""
    if not enabled():
        return headers
    parent = current_stage() if parent is None else parent
    if parent is None or parent.span is None or not parent.span.is_recording():
        return headers
    try:
        from opentelemetry.context import Context
        from opentelemetry.trace import get_current_span, set_span_in_context
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        propagator = TraceContextTextMapPropagator()
        context = set_span_in_context(parent.span, Context())
        if provided:
            incoming = propagator.extract({key.lower(): value for key, value in provided.items()}, context=Context())
            candidate = get_current_span(incoming).get_span_context()
            if candidate.is_valid:
                context = incoming
        if headers is None:
            headers = {}
        for key in list(headers):
            if key.lower() in ("traceparent", "tracestate"):
                headers.pop(key)
        propagator.inject(headers, context=context)
    except Exception as error:
        logger.warning("Inference trace context unavailable: %s", error)

    return headers


def trace_iteration(function: Callable) -> Callable:
    signature = inspect.signature(function)

    @wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        iteration = signature.bind_partial(*args, **kwargs).arguments.get("rollout_id")
        with iteration_context(iteration):
            return function(*args, **kwargs)

    @wraps(function)
    async def async_call(*args: Any, **kwargs: Any) -> Any:
        iteration = signature.bind_partial(*args, **kwargs).arguments.get("rollout_id")
        with iteration_context(iteration):
            return await function(*args, **kwargs)

    return async_call if inspect.iscoroutinefunction(function) else call
