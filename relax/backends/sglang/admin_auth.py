# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Admin credentials for SGLang management endpoints.

Versioned HiCache and Turbo engines read their key from different environment
variables and apply different policies. Only the private-file read, the
Authorization header and the Turbo selection used by generic control-plane
callers live here; each entry keeps its own policy.
"""

from __future__ import annotations

import os
import secrets
import stat
from typing import Any


_TURBO_ADMIN_KEY_FILE_ENV = "FSDPTURBO_ADMIN_KEY_FILE"


def read_private_admin_key(filename: str, *, owner: str) -> str:
    """Read a non-empty admin key from a file private to its owner."""
    with open(filename) as stream:
        if stat.S_IMODE(os.fstat(stream.fileno()).st_mode) & 0o077:
            raise ValueError(f"{owner} admin key file must be private to its owner")
        key = stream.read().strip()
    if not key:
        raise ValueError(f"{owner} admin key file is empty")
    return key


def admin_request_headers(key: str) -> dict[str, str]:
    """Return the SGLang admin Authorization header for one key."""
    return {"Authorization": f"Bearer {key}"}


def load_turbo_admin_key(args: Any) -> str | None:
    """Return the Turbo admin key, or ``None`` outside fsdp_turbo or without
    ``FSDPTURBO_ADMIN_KEY_FILE``."""
    key_file = os.environ.get(_TURBO_ADMIN_KEY_FILE_ENV)
    if getattr(args, "train_backend", None) != "fsdp_turbo" or not key_file:
        return None
    return read_private_admin_key(key_file, owner="Turbo")


def prepare_rollout_admin_key(args: Any, *, share: bool = False) -> None:
    """Share one SGLang v1 control key across a manager and its local
    engines."""
    if (
        getattr(args, "debug_train_only", False)
        or getattr(args, "rollout_engine_class_path", None)
        or getattr(args, "rollout_external", False)
        or getattr(args, "sglang_admin_api_key", None)
        or getattr(args, "sglang_grpc_port", None)
        or getattr(args, "_rollout_admin_key", None)
        or getattr(args, "_sglang_admin_key_ref", None) is not None
    ):
        return

    if load_turbo_admin_key(args):
        return
    configured = os.environ.get("SGLANG_ADMIN_API_KEY")
    key = configured or secrets.token_urlsafe(32)
    if share:
        import ray

        # The driver passes args to tracking and checkpoint services. Only
        # place an object reference there, never the private key itself.
        args._sglang_admin_key_ref = ray.put(key)
    else:
        # Standalone managers can also be launched without the training driver.
        args._rollout_admin_key = key
    args._sglang_admin_key_generated = not configured


def refresh_rollout_admin_key(args: Any) -> None:
    """Recreate a driver-owned key reference after reconnecting to Ray."""
    if getattr(args, "_sglang_admin_key_ref", None) is None:
        return
    del args._sglang_admin_key_ref
    args._sglang_admin_key_generated = False
    prepare_rollout_admin_key(args, share=True)


def get_engine_admin_key(args: Any) -> str | None:
    """Resolve the shared credential at the control endpoint."""
    key = getattr(args, "sglang_admin_api_key", None) or getattr(args, "_rollout_admin_key", None)
    if key:
        return key
    ref = getattr(args, "_sglang_admin_key_ref", None)
    if ref is not None:
        import ray

        return ray.get(ref)
    return load_turbo_admin_key(args) or os.getenv("SGLANG_ADMIN_API_KEY")


def get_engine_admin_headers(args: Any) -> dict[str, str] | None:
    """Return the admin header for direct engine control calls."""
    admin_key = get_engine_admin_key(args)
    return admin_request_headers(admin_key) if admin_key else None
