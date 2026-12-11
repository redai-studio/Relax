# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Process identity and initialization timing for Ray Serve services."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps

from relax.utils.tracing._runtime import enabled, set_process_role, stage


def trace_service_init(function: Callable) -> Callable:
    @wraps(function)
    def call(self, *args, **kwargs):
        role = _service_role()
        if role is None:
            return function(self, *args, **kwargs)
        set_process_role(f"{role}_service", group=role)
        if not enabled():
            return function(self, *args, **kwargs)
        with stage(f"service.init.{role}", level=1, parent=None, inherit_step=False):
            return function(self, *args, **kwargs)

    return call


def _service_role() -> str | None:
    from ray import serve
    from ray.serve.exceptions import RayServeException

    try:
        return serve.get_replica_context().app_name
    except RayServeException:
        return None
