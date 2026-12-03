# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax configuration and rollout ownership adapter for rl_lens.

All OTel providers, span state and propagation are implemented by the
standalone SDK, which never imports Relax.
"""

from __future__ import annotations

import os
import tempfile
import time
import uuid
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from rl_lens import (
    RLTracer,
    Stage,
    TraceConfig,
    current_headers,
    current_stage,
    flush,
    get_runtime_envs,
    inference_context,
    iteration_attributes,
    iteration_context,
    process_group,
    process_role,
    set_process_attribute,
    set_process_role,
    traced,
)
from rl_lens import initialize_run as sdk_initialize_run
from rl_lens.tracing import inference_headers as sdk_inference_headers

from relax.utils.logging_utils import get_logger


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

# These names remain public aliases to the SDK's single process-local state.
__all__ = [
    "Stage",
    "enabled",
    "initialize_run",
    "record_job_setup",
    "get_runtime_envs",
    "run_id",
    "model_name",
    "stage",
    "stages",
    "traced",
    "current_stage",
    "current_headers",
    "flush",
    "inference_context",
    "inference_headers",
    "iteration_attributes",
    "iteration_context",
    "process_group",
    "process_role",
    "set_process_attribute",
    "set_process_role",
]


def enabled(args: Namespace | None = None) -> bool:
    """Read the process configuration prepared by initialize_run."""
    return TraceConfig.is_enabled() and bool(os.environ.get("RL_LENS_RUN_ID"))


def initialize_run(args: Namespace) -> None:
    """Use the launch name or the Agentic timestamp/random ID format."""
    run_id = os.environ.get("RUN_NAME") or f"{time.strftime('run_%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:12]}"
    file_dir = os.environ.get("OTEL_EXPORTER_FILE_DIR")
    args.rl_trace_dir = str(
        Path(file_dir).expanduser() if file_dir else Path(tempfile.gettempdir()) / "rl-lens-traces"
    )
    sdk_initialize_run(run_id)
    if enabled(args) and getattr(args, "use_agentic_rollout", False):
        if not getattr(args, "dump_agentic_obs", None):
            args.dump_agentic_obs = str(Path(args.rl_trace_dir) / "agentic")
        args.agentic_obs_run_id = run_id
    if enabled(args):
        logger.info("RL tracing run: %s, exporter: %s", run_id, os.environ["RL_LENS_EXPORTER"])


def record_job_setup(args: Namespace) -> None:
    """Record selected configuration values after service preparation."""
    with stage(args, "relax.job.setup", level=1) as span:
        for key in _JOB_CONFIG_FIELDS:
            span.set(f"args.{key}", getattr(args, key, None))


def run_id(args: Namespace | None = None) -> str:
    return os.environ.get("RL_LENS_RUN_ID", "")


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
def stage(args: Namespace | None, name: str, *, level: int | None = None, **options: Any) -> Iterator[Stage]:
    """Record a stage with an explicit collection level (default: 2)."""
    with Stage(name, level=level, **options) as observation:
        yield observation


def inference_headers(headers: dict[str, str] | None = None) -> dict[str, str] | None:
    if not enabled():
        return headers
    return sdk_inference_headers(headers)
