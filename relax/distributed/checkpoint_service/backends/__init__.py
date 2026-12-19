# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Communication backends package."""

from typing import TYPE_CHECKING

from relax.distributed.checkpoint_service.backends.base import CommBackend


if TYPE_CHECKING:
    from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend

__all__ = [
    "CommBackend",
    "DeviceDirectBackend",
]


def __getattr__(name: str):
    # Keep DeviceDirectBackend lazy so SGLang receiver processes importing
    # `shard_p2p.*` never pull in training-side Megatron / flash_mla extensions
    # before `sgl_kernel.flashmla_ops` loads (avoids STB_GNU_UNIQUE collisions).
    if name == "DeviceDirectBackend":
        from relax.distributed.checkpoint_service.backends.device_direct import DeviceDirectBackend

        globals()[name] = DeviceDirectBackend
        return DeviceDirectBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
