# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax configuration and rollout ownership adapter for rl_lens.

Public imports remain compatible. All OTel providers, span state and
propagation are implemented by the standalone SDK, which never imports Relax.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
import uuid
from argparse import Namespace
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator

from rl_lens import (
    RLTracer,
    Stage,
    TraceConfig,
    current_stage,
    flush,
    get_runtime_envs,
    inference_context,
    iteration_attributes,
    iteration_context,
    process_group,
    process_role,
    set_process_role,
    use_stage,
)
from rl_lens import initialize_run as sdk_initialize_run
from rl_lens.tracing import inference_headers as sdk_inference_headers

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_ROLLOUT_CALL: ContextVar[RolloutCall | None] = ContextVar("rl_rollout_call", default=None)

# These names remain public aliases to the SDK's single process-local state.
__all__ = [
    "Stage",
    "RolloutCall",
    "current_rollout",
    "rollout_call",
    "enabled",
    "initialize_run",
    "get_runtime_envs",
    "run_id",
    "model_name",
    "stage",
    "telemetry",
    "current_stage",
    "flush",
    "inference_context",
    "inference_headers",
    "iteration_attributes",
    "iteration_context",
    "process_group",
    "process_role",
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


def telemetry(args: Namespace | None = None) -> RLTracer:
    """Keep framework helpers while the SDK reads process configuration."""
    return RLTracer()


@contextmanager
def stage(args: Namespace | None, name: str, *, level: int | None = None, **options: Any) -> Iterator[Stage]:
    """Record a stage with an explicit collection level (default: 2)."""
    with Stage(name, level=level, **options) as observation:
        yield observation


def inference_headers(headers: dict[str, str] | None = None) -> dict[str, str] | None:
    if not enabled():
        return headers
    return sdk_inference_headers(headers)


class RolloutCall:
    """Owned by one framework rollout invocation, including top-ups and eval
    datasets."""

    def __init__(self, span: Stage) -> None:
        self.span = span
        self.members: dict[str, str | None] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._pending = 0
        self._error: BaseException | None = None

    def admit(self, identities: list[str]) -> None:
        with self._lock:
            for identity in identities:
                self.members.setdefault(identity, None)

    def version(self, identity: str, value: str | None) -> None:
        with self._lock:
            if identity in self.members:
                self.members[identity] = value

    def exported_versions(self, samples: list[Any]) -> None:
        for sample in samples:
            metadata = getattr(sample, "metadata", None)
            if isinstance(metadata, dict) and "_rl_sample_id" in metadata:
                self.version(metadata["_rl_sample_id"], metadata.get("_rl_session_model_version"))

    def track_admission(self, *outcomes: asyncio.Future) -> None:
        """Hold export until this scheduled fetch/prepare decides which
        Sessions it admitted."""
        with self._lock:
            self._pending += 1
        resolved = False

        def resolve(_outcome: asyncio.Future) -> None:
            nonlocal resolved
            with self._lock:
                if resolved:
                    return
                resolved = True
                self._pending -= 1
                self._export_if_ready()
            for outcome in outcomes:
                outcome.remove_done_callback(resolve)

        for outcome in outcomes:
            outcome.add_done_callback(resolve)

    def close(self, error: BaseException | None) -> None:
        self.span.freeze_end()
        with self._lock:
            self._closed = True
            self._error = error
            self._export_if_ready()

    def _export_if_ready(self) -> None:
        if self._closed and not self._pending:
            self.span.set("rl.batch.size", len(self.members))
            versions = set(self.members.values())
            if len(versions) == 1:
                self.span.set("rl.model.version", versions.pop())
            self.span.end(self._error)
            self._error = None

    def carrier(self) -> dict[str, Any]:
        return {
            "headers": self.span.headers(),
            "context": self.span.context(),
            "attributes": self.span.child_attributes(),
        }


def current_rollout() -> RolloutCall | None:
    return _ROLLOUT_CALL.get()


@contextmanager
def rollout_call(args: Any, rollout_id: int | None, evaluation: bool) -> Iterator[RolloutCall | None]:
    if not enabled(args):
        yield None
        return
    agentic = getattr(args, "use_agentic_rollout", False)
    mode = (
        "agentic"
        if agentic
        else ("multi_turn" if getattr(args, "custom_generate_function_path", None) else "single_turn")
    )
    span = telemetry(args).rollout_generate(
        iteration=rollout_id,
        purpose="evaluation" if evaluation else "training",
        model_name=model_name(args),
        mode=mode,
    )
    call = RolloutCall(span)
    token = _ROLLOUT_CALL.set(call)
    failure = None
    try:
        with use_stage(span):
            yield call
    except BaseException as error:
        failure = error
        raise
    finally:
        call.close(failure)
        _ROLLOUT_CALL.reset(token)
