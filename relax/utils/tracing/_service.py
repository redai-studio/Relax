# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Process identity and initialization timing for Ray Serve services."""

from __future__ import annotations

import inspect
from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from typing import TYPE_CHECKING

from relax.utils.tracing._runtime import enabled, set_process_role, stage


if TYPE_CHECKING:
    from collections.abc import Callable


def trace_service_init(function: Callable) -> Callable:
    @wraps(function)
    def call(*args, **kwargs):
        with _init_span():
            return function(*args, **kwargs)

    @wraps(function)
    async def async_call(*args, **kwargs):
        with _init_span():
            return await function(*args, **kwargs)

    return async_call if inspect.iscoroutinefunction(function) else call


def _init_span() -> AbstractContextManager:
    role = _service_role()
    if role is not None:
        set_process_role(f"{role}_service", group=role)
        if enabled():
            return stage(f"service.init.{role}", level=1, parent=None, inherit_step=False)
    return nullcontext()


def _service_role() -> str | None:
    from ray import serve
    from ray.serve.exceptions import RayServeException

    try:
        return serve.get_replica_context().app_name
    except RayServeException:
        return None
