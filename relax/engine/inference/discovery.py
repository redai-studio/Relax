# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from uuid import uuid4


def new_manager_epoch() -> str:
    """Create an opaque identifier for one Manager/control-plane lifetime."""
    return uuid4().hex
