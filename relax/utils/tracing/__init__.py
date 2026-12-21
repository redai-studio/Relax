# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Public Relax tracing interfaces backed by the private RL Lens provider."""

from importlib import import_module as _import_module

from relax.utils.logging_utils import get_logger as _get_logger


try:
    _import_module("rl_lens")
except ModuleNotFoundError as error:
    if error.name != "rl_lens":
        raise
    _SDK_AVAILABLE = False
    _get_logger(__name__).info(
        "RL Lens is not installed; Relax tracing is disabled. "
        "To enable tracing, run `python -m pip install 'rl-lens[otel]'` in the driver and worker environments, "
        "then set RELAX_TRACING_ENABLED=true."
    )
else:
    _SDK_AVAILABLE = True


if _SDK_AVAILABLE:
    from ._runtime import (
        current_headers,
        enabled,
        flush,
        get_runtime_envs,
        initialize_run,
        inject_context,
        iteration_context,
        process_attributes,
        record_job_setup,
        set_process_attribute,
        set_process_role,
        stage,
        stages,
        trace_iteration,
        traced,
    )
else:
    from .fallback import (
        current_headers,
        enabled,
        flush,
        get_runtime_envs,
        initialize_run,
        inject_context,
        iteration_context,
        process_attributes,
        record_job_setup,
        set_process_attribute,
        set_process_role,
        stage,
        stages,
        trace_iteration,
        traced,
    )


__all__ = [
    # Run initialization and worker configuration.
    "enabled",
    "initialize_run",
    "get_runtime_envs",
    "record_job_setup",
    # Span creation through context managers and decorators.
    "stage",
    "stages",
    "traced",
    # Step context and propagation across RPC and inference requests.
    "iteration_context",
    "trace_iteration",
    "current_headers",
    "inject_context",
    # Process identity and shared span attributes.
    "set_process_role",
    "set_process_attribute",
    "process_attributes",
    # Export completed spans before shutdown.
    "flush",
]
