# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Distributed Checkpoint Service (DCS) - A high-performance checkpoint engine.

This package provides a distributed checkpoint engine with:
- Control plane / Data plane separation
- Dynamic role-aware networking
- Dual communication backends (DeviceDirect + CpuOffload)
- Elastic scaling and resharding support
- Production-grade fault tolerance
"""

from typing import TYPE_CHECKING

from relax._version import get_versions
from relax.distributed.checkpoint_service.config import BackendType, DCSConfig, RoleInfo
from relax.distributed.checkpoint_service.metrics import MetricsCollector


if TYPE_CHECKING:
    from relax.distributed.checkpoint_service.backends.base import CommBackend
    from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend
    from relax.distributed.checkpoint_service.client import CheckpointEngineClient
    from relax.distributed.checkpoint_service.coordinator import DCSCoordinator

__version__ = get_versions()["version"]
del get_versions

__all__ = [
    "DCSConfig",
    "RoleInfo",
    "BackendType",
    "CommBackend",
    "DeviceDirectBackend",
    "DCSCoordinator",
    "CheckpointEngineClient",
    "MetricsCollector",
]


def __getattr__(name: str):
    if name == "CommBackend":
        from relax.distributed.checkpoint_service.backends.base import CommBackend

        globals()[name] = CommBackend
        return CommBackend
    if name == "DeviceDirectBackend":
        from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend

        globals()[name] = DeviceDirectBackend
        return DeviceDirectBackend
    if name == "CheckpointEngineClient":
        from relax.distributed.checkpoint_service.client import CheckpointEngineClient

        globals()[name] = CheckpointEngineClient
        return CheckpointEngineClient
    if name == "DCSCoordinator":
        from relax.distributed.checkpoint_service.coordinator import DCSCoordinator

        globals()[name] = DCSCoordinator
        return DCSCoordinator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
