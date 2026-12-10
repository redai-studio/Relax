# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Admin credentials for SGLang engines started with an admin API key."""

from __future__ import annotations

import os
import stat
from argparse import Namespace


def load_private_admin_key(key_file: str, *, owner: str) -> str:
    """Read an admin key from a file that only its owner may access."""
    with open(key_file) as stream:
        if stat.S_IMODE(os.fstat(stream.fileno()).st_mode) & 0o077:
            raise ValueError(f"{owner} admin key file must be private to its owner")
        admin_key = stream.read().strip()
    if not admin_key:
        raise ValueError(f"{owner} admin key file is empty")
    return admin_key


def admin_bearer_headers(admin_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {admin_key}"}


def get_turbo_admin_key(args: Namespace) -> str | None:
    """Return the fsdp_turbo admin key, or ``None`` when the run does not use
    one.

    The Turbo image keeps SGLang's weight-update and generation-control
    endpoints at ``admin_force``, which rejects requests unless the engine was
    started with an admin key. The key is optional per run and is read from the
    private file named by ``FSDPTURBO_ADMIN_KEY_FILE``. Every node and the
    rollout control process must be given the same key file.
    """
    if args.train_backend != "fsdp_turbo":
        return None
    key_file = os.environ.get("FSDPTURBO_ADMIN_KEY_FILE")
    if not key_file:
        return None
    return load_private_admin_key(key_file, owner="Turbo")


def get_engine_admin_headers(args: Namespace) -> dict[str, str] | None:
    """Return the admin header for Relax code that calls engine admin routes
    such as ``/abort_request`` directly, or ``None`` when no key is used."""
    admin_key = get_turbo_admin_key(args)
    return admin_bearer_headers(admin_key) if admin_key else None
