# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Admin credentials for SGLang management endpoints.

Versioned HiCache and Turbo engines read their key from different environment
variables and apply different policies. Only the private-file read, the
Authorization header and the Turbo selection used by generic control-plane
callers live here; each entry keeps its own policy.
"""

from __future__ import annotations

import os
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


def get_engine_admin_headers(args: Any) -> dict[str, str] | None:
    """Return the admin header for direct engine control calls (for example
    ``/abort_request``), or ``None`` when the run has no admin key."""
    admin_key = load_turbo_admin_key(args)
    return admin_request_headers(admin_key) if admin_key else None
