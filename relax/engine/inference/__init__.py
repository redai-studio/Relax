# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared inference contracts, independent of Ray and GPU backends."""

from relax.engine.inference.discovery import new_manager_epoch
from relax.engine.inference.types import Role, RoleSnapshot


__all__ = [
    "new_manager_epoch",
    "Role",
    "RoleSnapshot",
]
