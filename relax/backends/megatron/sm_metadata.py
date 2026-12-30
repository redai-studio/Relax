# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Read DeepEP and QSA scalar metadata without queuing behind activation DMA."""

from __future__ import annotations

import ctypes
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from threading import local
from typing import Any

import torch

from relax.utils.env import Envs


use_sm_metadata = ContextVar("use_sm_metadata", default=False)
_slots = local()


@cache
def _kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["address"])
    def copy_scalar(src, address):
        dst = address.to(tl.uint64).to(tl.pointer_type(tl.int64))
        tl.store(dst, tl.load(src).to(tl.int64))

    return copy_scalar


def _mapped_scalar() -> tuple[torch.Tensor, int]:
    host = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)
    with Path("/proc/self/maps").open() as maps:
        runtime = next(row.split(maxsplit=5)[-1].strip() for row in maps if "/libcudart.so" in row)
    lookup = ctypes.CDLL(runtime).cudaHostGetDevicePointer
    lookup.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    address = ctypes.c_void_p()
    if lookup(ctypes.byref(address), host.data_ptr(), 0) != 0 or not address.value:
        raise OSError("cudaHostGetDevicePointer failed for metadata scalar")
    return host, address.value


def read_int(value: torch.Tensor, site: str) -> int:
    """Synchronously copy one integer on its producer stream."""
    if not value.is_cuda or Envs.RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY:
        return int(value.item())
    if value.numel() != 1 or value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{site} expected a scalar int32/int64 tensor")
    with torch.cuda.device(value.device):
        # Synchronization permits reuse on this thread, but another thread may
        # be reading from an independent stream on the same device.
        if not hasattr(_slots, "devices"):
            _slots.devices = {}
        if value.device not in _slots.devices:
            _slots.devices[value.device] = _mapped_scalar()
        host, address = _slots.devices[value.device]
        _kernel()[(1,)](value, address, num_warps=1)
        torch.cuda.current_stream().synchronize()
        return int(host.item())


def selected_offsets(mask: torch.Tensor, site: str) -> torch.Tensor:
    """Materialize positions once without nonzero's internal count D2H."""
    if Envs.RELAX_ADAPTIVE_OFFLOAD_DMA_ONLY:
        return mask.reshape(-1).nonzero().reshape(-1)
    count = read_int(mask.sum(dtype=torch.int64), site)
    return torch.nonzero_static(mask.reshape(-1), size=count).reshape(-1)
