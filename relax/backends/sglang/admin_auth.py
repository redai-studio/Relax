# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Private admin credentials for SGLang management endpoints.

Versioned HiCache and Turbo engines read their key from different environment
variables and apply different policies. Only the private-file read and the
Authorization header are shared here; each caller keeps its own policy.
"""

from __future__ import annotations

import os
import stat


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
